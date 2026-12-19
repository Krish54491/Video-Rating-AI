"""The job queue, and the steps that turn one video into a review.

Short videos, long videos and YouTube links have separate workers, so a long
video never holds up a short one. Jobs live in memory, so run one process only.
"""
import os
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx

import llm
import mailer
import review as reviews
import scoring

WORKERS = {"fast": int(os.getenv("FAST_WORKERS", "2")), "long": int(os.getenv("LONG_WORKERS", "1")), "youtube": 2}
JOB_TTL = 3600              # seconds - forget finished jobs after 1 hour
EMAIL_THRESHOLD = 30        # seconds - offer an email when the wait is longer than this
MAX_DURATION = int(os.getenv("MAX_VIDEO_MINUTES", "120")) * 60
AGING = 0.5                 # each second spent waiting makes a job look this much shorter
KEEPALIVE_SECONDS = 60
UNFINISHED = ("queued", "processing")


def estimate(info, speed=1.0):
    """Pick a lane and guess the processing time in seconds."""
    reading = 1.5 * info["size"] / 1024 ** 3
    speech = info["duration"] if info["has_audio"] else 0
    fast = (6 + reading + 0.018 * speech) * speed
    if fast <= EMAIL_THRESHOLD:
        return "fast", fast
    return "long", (8 + reading + 0.075 * speech) * speed


def _not_rated(reason):
    return {"score": None, "issues": [], "reason": reason}


def rate_file(path, info, accurate, set_stage=lambda stage: None):
    """Rate one video file. Returns (review, transcript). One failed part doesn't stop the others."""
    frames, transcript, confidence, sound = [], "", 0.0, None
    with ThreadPoolExecutor(1) as pool:
        set_stage("Checking the picture and listening to the audio")
        visual_job = pool.submit(scoring.score_visual, path, info)
        if not info["has_audio"]:
            audio = _not_rated("This video has no sound.")
        else:
            try:
                sound = scoring.load_audio(path)
                transcript, confidence = scoring.transcribe(sound, accurate)
                audio = scoring.score_audio(sound, confidence)
            except Exception as e:
                traceback.print_exc()
                audio = _not_rated(str(e) if isinstance(e, scoring.MediaError) else "The audio couldn't be checked.")
            sound = None    # can be hundreds of MB, so let it go before the AI call
        try:
            visual = visual_job.result()
            frames = visual.pop("frames")
        except Exception as e:
            traceback.print_exc()
            visual = _not_rated(str(e) if isinstance(e, scoring.MediaError) else "The picture couldn't be checked.")

    spoken = len(transcript.split()) >= 5 and audio["score"] is not None
    script = _not_rated("There isn't enough speech to rate.")
    if not spoken and not frames:
        raise scoring.MediaError("Neither the picture nor the audio of this video could be read.")

    set_stage("Getting the AI's opinion")
    comment = model = None
    try:
        rating = llm.rate_upload(transcript if spoken else "(nobody speaks in this video)", frames,
                                 budget=90 if accurate else 25)
        comment, model = rating["comment"], rating["model"]
        if spoken:
            script = {"score": rating["scores"]["script"], "issues": rating["issues"]["script"]}
        if visual["score"] is not None:
            # Measurements lead. The AI adds what they can't see, such as framing.
            visual["score"] = 0.6 * visual["score"] + 0.4 * rating["scores"]["visual"]
            visual["issues"] = (visual["issues"] + rating["issues"]["visual"])[:5]
    except llm.LLMError as e:
        if spoken:
            script = _not_rated(str(e))
    return reviews.build_review(visual, audio, script, comment, model), transcript


def rate_link(video_id):
    rating = llm.rate_youtube(video_id)
    parts = [{"score": rating["scores"][p], "issues": rating["issues"][p]} for p in ("visual", "audio", "script")]
    return reviews.build_review(*parts, rating["comment"], f"{rating['model']} (watched on YouTube)"), ""


class Jobs:
    def __init__(self, release=lambda path: None, start=True):
        self.release = release
        self.jobs = {}
        self.changed = threading.Condition()
        self.speed = 1.0        # how this server compares with the estimates; learned from finished jobs
        if start:
            for lane, count in WORKERS.items():
                for _ in range(count):
                    threading.Thread(target=self._work, args=(lane,), daemon=True).start()
            threading.Thread(target=self._keep_awake, daemon=True).start()

    # ---------- adding and reading jobs ----------

    def add(self, ip, path=None, info=None, video_id=None):
        lane, seconds = ("youtube", 40) if video_id else estimate(info, self.speed)
        job = {"id": uuid.uuid4().hex, "ip": ip, "lane": lane, "estimate": seconds, "path": path, "info": info,
               "video_id": video_id, "status": "queued", "stage": "Waiting in line", "created": time.time(),
               "started": None, "finished": None, "email": None, "review": None, "transcript": "", "error": None}
        with self.changed:
            self.jobs[job["id"]] = job
            self.changed.notify_all()
        return job["id"]

    @staticmethod
    def _rank(job, now):
        """Shortest first, but waiting lowers the number so long jobs still get a turn."""
        return job["estimate"] - AGING * (now - job["created"])

    def _queue(self, lane):
        now = time.time()
        return sorted((j for j in self.jobs.values() if j["lane"] == lane and j["status"] == "queued"),
                      key=lambda j: self._rank(j, now))

    def _wait(self, job):
        """Seconds until this job should be done."""
        now = time.time()
        if job["status"] == "processing":
            return max(job["estimate"] - (now - job["started"]), 1)
        queue = self._queue(job["lane"])
        ahead = sum(j["estimate"] for j in queue[:queue.index(job)])
        running = [j for j in self.jobs.values() if j["lane"] == job["lane"] and j["status"] == "processing"]
        if len(running) + queue.index(job) >= WORKERS[job["lane"]]:
            ahead += sum(max(j["estimate"] - (now - j["started"]), 1) for j in running)
        return ahead / WORKERS[job["lane"]] + job["estimate"]

    def status(self, job_id):
        """What the website is allowed to see, or None if the job doesn't exist."""
        with self.changed:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            data = {"job_id": job_id, "status": job["status"], "stage": job["stage"], "queue_position": 0}
            if job["status"] in UNFINISHED:
                wait = self._wait(job)
                data["estimated_seconds"] = round(wait)
                # Also offered when a job that looked short turns out to be slow.
                slow = max(wait, time.time() - job["created"]) > EMAIL_THRESHOLD
                data["offer_email"] = slow and not job["email"] and mailer.is_set_up()
                data["email_set"] = bool(job["email"])
                if job["status"] == "queued":
                    data["queue_position"] = self._queue(job["lane"]).index(job) + 1
            elif job["status"] == "done":
                data.update(review=job["review"], result=reviews.as_html(job["review"]),
                            has_transcript=bool(job["transcript"]))
            else:
                data["error"] = job["error"]
            return data

    def transcript(self, job_id):
        with self.changed:
            return self.jobs.get(job_id, {}).get("transcript")

    def set_email(self, job_id, address):
        """False if the job is gone or already finished."""
        with self.changed:
            job = self.jobs.get(job_id)
            if job is None or job["status"] not in UNFINISHED:
                return False
            job["email"] = address
            return True

    def unfinished(self, ip):
        with self.changed:
            return sum(1 for j in self.jobs.values() if j["ip"] == ip and j["status"] in UNFINISHED)

    def cleanup(self):
        with self.changed:
            for job_id in [i for i, j in self.jobs.items()
                           if j["finished"] and time.time() - j["finished"] > JOB_TTL]:
                del self.jobs[job_id]

    # ---------- doing the work ----------

    def _work(self, lane):
        while True:
            with self.changed:
                while not (queue := self._queue(lane)):
                    self.changed.wait()
                job = queue[0]
                job.update(status="processing", stage="Starting", started=time.time())
            self.run(job)

    def run(self, job):
        print(f"[{job['id']}] started in the {job['lane']} lane, estimate {job['estimate']:.0f}s")
        result, transcript, error = None, "", None
        try:
            if job["video_id"]:
                job["stage"] = "Watching the video on YouTube"
                result, transcript = rate_link(job["video_id"])
            else:
                result, transcript = rate_file(job["path"], job["info"], job["lane"] == "long",
                                               lambda stage: job.update(stage=stage))
        except (scoring.MediaError, llm.LLMError) as e:
            error = str(e)
        except Exception:
            traceback.print_exc()
            error = "Something went wrong on our side while rating this video. Please try again."
        self.release(job["path"])
        with self.changed:
            job.update(status="error" if error else "done", stage="Finished", review=result, error=error,
                       transcript=transcript, finished=time.time())
            email = job["email"]
            took = job["finished"] - job["started"]
            if job["path"] and not error:
                ratio = min(max(took / job["estimate"], 0.5), 2)
                self.speed = min(max(self.speed * (0.8 + 0.2 * ratio), 0.5), 4)
        print(f"[{job['id']}] {job['status']} in {took:.1f}s")
        if email:
            try:
                if error:
                    mailer.send_failure(email, error)
                else:
                    mailer.send_review(email, result, transcript)
            except Exception as e:
                print(f"[{job['id']}] email failed: {type(e).__name__}")

    def _keep_awake(self):
        """Railway sleeps a service that sends no traffic, even in the middle of a job.
        This sends a small request each minute, but only while there is work to do."""
        while True:
            with self.changed:
                while not any(j["status"] in UNFINISHED for j in self.jobs.values()):
                    self.changed.wait()
            try:
                httpx.head("https://openrouter.ai", timeout=10)
            except httpx.HTTPError:
                pass
            time.sleep(KEEPALIVE_SECONDS)
