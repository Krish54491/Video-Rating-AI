"""AI Video Rater API. Run locally with: flask --app rater.py run --port 8080"""
import os
import threading
import time
from collections import defaultdict, deque

from dotenv import load_dotenv

load_dotenv()   # before the other modules, which read their settings when imported

from flask import Flask, Response, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

import llm
import mailer
import scoring
from jobs import MAX_DURATION, Jobs
from uploads import CHUNK_SIZE, GB, UploadError, Uploads, check_name

VIDEOS_PER_HOUR = int(os.getenv("VIDEOS_PER_HOUR", "10"))
MAX_UNFINISHED = int(os.getenv("MAX_UNFINISHED_PER_USER", "2"))
ORIGINS = os.getenv("ALLOWED_ORIGINS",
                    "https://krish544.com,https://www.krish544.com,http://localhost:5173,http://localhost:8788")

for key, use in (("OPENROUTER_API_KEY", "AI ratings will rely on Gemini alone"),
                 ("GEMINI_API_KEY", "YouTube links and backup AI ratings are off")):
    if not os.getenv(key):
        print(f"[setup] {key} is not set: {use}")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = CHUNK_SIZE + 1024 * 1024
CORS(app, resources={r"/*": {"origins": ORIGINS.split(",")}}, allow_headers=["Content-Type"],
     methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"], max_age=3600)

uploads = Uploads()
jobs = Jobs(release=uploads.release)


# ---------- limits ----------

recent = defaultdict(deque)     # ip -> times of its videos in the last hour
limit_lock = threading.Lock()


def client_ip():
    # Railway's proxy sets X-Real-IP, so the socket address would be the proxy's.
    return request.headers.get("X-Real-IP") or request.remote_addr or "unknown"


def check_limits(ip):
    """Count one new video against this visitor, or raise if they've had enough."""
    with limit_lock:
        times = recent[ip]
        while times and time.time() - times[0] > 3600:
            times.popleft()
        if jobs.unfinished(ip) + uploads.count(ip) >= MAX_UNFINISHED:
            raise UploadError("too_many_jobs", f"You already have {MAX_UNFINISHED} videos in progress. "
                                               "Please wait for one to finish.", 429)
        if len(times) >= VIDEOS_PER_HOUR:
            minutes = int((3600 - (time.time() - times[0])) // 60) + 1
            raise UploadError("rate_limited", f"You've reached the limit of {VIDEOS_PER_HOUR} videos an hour. "
                                              f"Try again in {minutes} minutes.", 429)
        times.append(time.time())


# ---------- errors: always JSON, always a plain message ----------

def failure(code, message, status):
    return jsonify({"success": False, "code": code, "error": message}), status


@app.errorhandler(UploadError)
def on_upload_error(e):
    return failure(e.code, str(e), e.status)


@app.errorhandler(scoring.MediaError)
def on_media_error(e):
    return failure("bad_video", str(e), 400)


@app.errorhandler(llm.LLMError)
def on_llm_error(e):
    return failure("ai_unavailable", str(e), 400)


@app.errorhandler(HTTPException)
def on_http_error(e):
    messages = {404: "That address doesn't exist.", 405: "That isn't allowed here.",
                413: "That's too big to send in one request. Use a chunked upload."}
    return failure(f"http_{e.code}", messages.get(e.code, "The request couldn't be understood."), e.code)


@app.errorhandler(Exception)
def on_unexpected_error(e):
    app.logger.exception("Unexpected error")
    return failure("server_error", "Something went wrong on our side. Please try again.", 500)


# ---------- uploads ----------

def submit(path):
    """Check a finished upload and put it in the queue."""
    try:
        info = scoring.probe(path)
        if info["duration"] > MAX_DURATION:
            raise scoring.MediaError(f"That video is too long. The limit is {MAX_DURATION // 60} minutes.")
    except Exception:
        uploads.release(path)
        raise
    return queued(jobs.add(client_ip(), path=path, info=info))


def queued(job_id):
    status = jobs.status(job_id)
    position = status["queue_position"]
    return jsonify({"success": True, **status,
                    "message": f"Video queued. Position: {position}" if position else "Processing"})


def body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


@app.post("/api/uploads")
def start_upload():
    """{filename, size} -> {upload_id, chunk_size, chunks}"""
    ip = client_ip()
    check_name(body().get("filename"))      # a wrong file type shouldn't use up a turn
    check_limits(ip)
    upload = uploads.start(body().get("filename"), body().get("size"), ip)
    return jsonify({"success": True, "upload_id": upload["id"], "chunk_size": CHUNK_SIZE, "chunks": upload["chunks"]})


@app.put("/api/uploads/<upload_id>/<int:index>")
def upload_chunk(upload_id, index):
    return jsonify({"success": True, "received": uploads.write_chunk(upload_id, index, request.stream)})


@app.post("/api/uploads/<upload_id>/complete")
def complete_upload(upload_id):
    return submit(uploads.finish(upload_id))


@app.delete("/api/uploads/<upload_id>")
def cancel_upload(upload_id):
    uploads.cancel(upload_id)
    return jsonify({"success": True})


@app.post("/api/rate")
def rate_single_request():
    """The original endpoint: the whole video in one form field called "video", up to 1 GB."""
    request.max_content_length = GB
    video = request.files.get("video")
    if video is None or not video.filename:
        raise UploadError("no_file", "Please choose a video file.")
    check_name(video.filename)
    check_limits(client_ip())
    video.stream.seek(0, os.SEEK_END)
    size = video.stream.tell()
    video.stream.seek(0)
    path = uploads.reserve(video.filename, size)
    try:
        video.save(path)
    except Exception:
        uploads.release(path)
        raise
    return submit(path)


@app.post("/api/rate-youtube")
def rate_youtube():
    """{url} -> a job"""
    video_id = llm.youtube_id(body().get("url"))
    if video_id is None:
        raise UploadError("bad_url", "That doesn't look like a YouTube video link.")
    if not os.getenv("GEMINI_API_KEY"):
        raise UploadError("youtube_off", "YouTube ratings aren't set up on this server.", 503)
    llm.check_youtube(video_id)
    check_limits(client_ip())
    return queued(jobs.add(client_ip(), video_id=video_id))


# ---------- jobs ----------

@app.get("/api/status/<job_id>")
def job_status(job_id):
    status = jobs.status(job_id)
    if status is None:
        raise UploadError("job_not_found", "This review is no longer on the server. Please submit the video again.", 404)
    return jsonify(status)


@app.post("/api/jobs/<job_id>/email")
def set_email(job_id):
    """{email}. The review is sent there when the job finishes."""
    address = body().get("email")
    if not mailer.is_set_up():
        raise UploadError("email_off", "Email isn't set up on this server. Keep this page open instead.", 503)
    if not mailer.valid_email(address):
        raise UploadError("bad_email", "That doesn't look like an email address.")
    if not jobs.set_email(job_id, address):
        raise UploadError("job_finished", "This review has already finished.", 409)
    return jsonify({"success": True})


@app.get("/api/transcript/<job_id>")
def transcript(job_id):
    text = jobs.transcript(job_id)
    if not text:
        raise UploadError("no_transcript", "There's no transcript for this video.", 404)
    return Response(text, mimetype="text/plain",
                    headers={"Content-Disposition": "attachment; filename=transcript.txt"})


@app.get("/api/status")
def root():
    return jsonify({"status": "API running"})


@app.get("/")
def home():
    return ('<!doctype html><title>AI Video Rater</title><h1>AI Video Rater</h1>'
            '<p>This is the API. Use the rater at <a href="https://krish544.com">krish544.com</a>.</p>')


def background():
    """Load the fast model so the first video doesn't wait for it, then tidy up every minute."""
    try:
        scoring.get_model(scoring.FAST_MODEL)
    except Exception:
        app.logger.exception("The speech model couldn't be loaded")
    while True:
        time.sleep(60)
        uploads.cleanup()
        jobs.cleanup()
        with limit_lock:
            for ip in [ip for ip, times in recent.items() if not times or time.time() - times[-1] > 3600]:
                del recent[ip]


threading.Thread(target=background, daemon=True).start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
