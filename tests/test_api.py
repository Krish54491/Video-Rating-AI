import io
import os
import sys
import tempfile
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["UPLOAD_FOLDER"] = tempfile.mkdtemp()
import jobs as jobs_module
import llm
import mailer
import rater
import review
import scoring
import uploads as uploads_module
from test_scoring import make_video

REVIEW = review.build_review({"score": 5}, {"score": 5}, {"score": 5}, "Nice")


@pytest.fixture
def client(monkeypatch):
    """The API with no background workers, so each test decides when jobs run."""
    monkeypatch.setattr(rater, "uploads", uploads_module.Uploads())
    monkeypatch.setattr(rater, "jobs", jobs_module.Jobs(release=rater.uploads.release, start=False))
    rater.recent.clear()
    return rater.app.test_client()


def send(client, data, name="a.mp4", order=None, chunk=1024):
    """Upload bytes in chunks and return the reply to the final request."""
    start = client.post("/api/uploads", json={"filename": name, "size": len(data)}).get_json()
    for i in order or range(start["chunks"]):
        assert client.put(f"/api/uploads/{start['upload_id']}/{i}", data=data[i * chunk:(i + 1) * chunk]).status_code == 200
    return client.post(f"/api/uploads/{start['upload_id']}/complete")


@pytest.fixture
def video(tmp_path):
    with open(make_video(tmp_path / "v.mp4"), "rb") as f:
        return f.read()


def test_chunks_can_arrive_out_of_order_and_twice(client, monkeypatch, video):
    monkeypatch.setattr(uploads_module, "CHUNK_SIZE", 50_000)
    count = -(-len(video) // 50_000)
    reply = send(client, video, order=[*reversed(range(count)), 0], chunk=50_000)
    assert reply.status_code == 200
    job = rater.jobs.jobs[reply.get_json()["job_id"]]
    with open(job["path"], "rb") as f:
        assert f.read() == video


def test_cut_off_chunk_is_not_accepted(client):
    start = client.post("/api/uploads", json={"filename": "a.mp4", "size": 1000}).get_json()
    reply = client.put(f"/api/uploads/{start['upload_id']}/0", data=b"x" * 400)
    assert (reply.status_code, reply.get_json()["code"]) == (400, "chunk_incomplete")
    assert client.post(f"/api/uploads/{start['upload_id']}/complete").status_code == 409


def test_broken_video_gives_a_clear_error_and_is_deleted(client):
    reply = send(client, b"not a video" * 10)
    assert (reply.status_code, reply.get_json()["code"]) == (400, "bad_video")
    assert not rater.uploads.files and not os.listdir(uploads_module.UPLOAD_FOLDER)


@pytest.mark.parametrize("data,code", [
    ({"filename": "a.exe", "size": 10}, "bad_type"), ({"filename": "a.mp4", "size": 0}, "bad_size"),
    ({"filename": "a.mp4", "size": "10"}, "bad_size"), ({"filename": "a.mp4", "size": 11 * 1024 ** 3}, "too_large"),
    ({}, "bad_type"), ([1], "bad_type"),
])
def test_bad_uploads_are_refused(client, data, code):
    reply = client.post("/api/uploads", json=data)
    assert reply.status_code >= 400 and reply.get_json()["code"] == code


def test_full_disk_is_refused(client, monkeypatch):
    monkeypatch.setattr(uploads_module, "DISK_LIMIT", 100)
    assert client.post("/api/uploads", json={"filename": "a.mp4", "size": 101}).get_json()["code"] == "busy"


def test_two_unfinished_videos_per_person(client):
    start = lambda ip: client.post("/api/uploads", json={"filename": "a.mp4", "size": 5}, headers={"X-Real-IP": ip})
    assert [start("1.1.1.1").status_code for _ in range(3)] == [200, 200, 429]
    assert start("2.2.2.2").status_code == 200


def test_hourly_limit(client):
    codes = []
    for _ in range(11):
        reply = client.post("/api/uploads", json={"filename": "a.mp4", "size": 5})
        codes.append(reply.status_code)
        if reply.status_code == 200:
            client.delete(f"/api/uploads/{reply.get_json()['upload_id']}")
    assert codes == [200] * 10 + [429]


def test_original_endpoint_still_works(client, video, monkeypatch):
    reply = client.post("/api/rate", data={"video": (io.BytesIO(video), "../../evil.mp4")})
    data = reply.get_json()
    assert data["success"] and data["queue_position"] == 1
    assert "evil" not in rater.jobs.jobs[data["job_id"]]["path"]
    monkeypatch.setattr(jobs_module, "rate_file", lambda *a: (REVIEW, "hello there"))
    rater.jobs.run(rater.jobs.jobs[data["job_id"]] | {"started": time.time()})


def finish(job_id):
    job = rater.jobs.jobs[job_id]
    job["started"] = time.time()
    rater.jobs.run(job)


def test_finished_job_has_review_and_its_own_transcript(client, video, monkeypatch):
    job_id = send(client, video).get_json()["job_id"] if len(video) <= 1024 else \
        client.post("/api/rate", data={"video": (io.BytesIO(video), "a.mp4")}).get_json()["job_id"]
    monkeypatch.setattr(jobs_module, "rate_file", lambda *a: (REVIEW, "hello there"))
    finish(job_id)
    status = client.get(f"/api/status/{job_id}").get_json()
    assert status["status"] == "done" and status["review"]["final_score"] == 5
    assert "Final Score: 5.00" in status["result"]
    assert client.get(f"/api/transcript/{job_id}").data == b"hello there"
    assert not os.listdir(uploads_module.UPLOAD_FOLDER)


def test_crash_in_a_job_is_explained_without_details(client, video, monkeypatch):
    job_id = client.post("/api/rate", data={"video": (io.BytesIO(video), "a.mp4")}).get_json()["job_id"]

    def crash(*a):
        raise RuntimeError("secret path C:/x")
    monkeypatch.setattr(jobs_module, "rate_file", crash)
    finish(job_id)
    status = client.get(f"/api/status/{job_id}").get_json()
    assert status["status"] == "error" and "secret" not in status["error"]


def test_ai_failure_still_gives_the_other_scores(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4")
    monkeypatch.setattr(scoring, "transcribe", lambda *a: ("one two three four five six", 0.9))
    monkeypatch.setattr(scoring, "score_audio", lambda *a: {"score": 8.0, "issues": []})

    def fail(*a, **k):
        raise llm.LLMError("The free AI models have reached their limit.")
    monkeypatch.setattr(llm, "rate_upload", fail)
    result, _ = jobs_module.rate_file(path, scoring.probe(path), False)
    assert result["parts"]["script"]["score"] is None
    assert result["parts"]["audio"]["score"] == 8 and result["final_score"] > 0


def test_email_is_sent_once_when_the_job_finishes(client, monkeypatch):
    sent = []
    monkeypatch.setenv("RESEND_API_KEY", "x")
    monkeypatch.setenv("EMAIL_FROM", "x@krish544.com")
    monkeypatch.setattr(mailer, "_send", sent.append)
    monkeypatch.setattr(jobs_module, "rate_link", lambda v: (REVIEW, "words"))
    job_id = rater.jobs.add("1.1.1.1", video_id="dQw4w9WgXcQ")
    url = f"/api/jobs/{job_id}/email"
    assert client.get(f"/api/status/{job_id}").get_json()["offer_email"] is True
    assert client.post(url, json={"email": "a@b.com\nbcc: c@d.com"}).get_json()["code"] == "bad_email"
    assert client.post(url, json={"email": "me@example.com"}).status_code == 200
    finish(job_id)
    assert len(sent) == 1 and sent[0]["to"] == ["me@example.com"] and sent[0]["attachments"]
    assert client.post(url, json={"email": "me@example.com"}).get_json()["code"] == "job_finished"


def test_email_is_offered_when_a_short_job_turns_out_slow(monkeypatch):
    monkeypatch.setattr(mailer, "is_set_up", lambda: True)
    queue = jobs_module.Jobs(start=False)
    job_id = queue.add("a", info=info(20))
    assert queue.status(job_id)["offer_email"] is False
    started = time.time() - 31
    queue.jobs[job_id].update(status="processing", created=started, started=started)
    assert queue.status(job_id)["offer_email"] is True


def test_errors_are_json_and_site_is_allowed(client):
    for url in ("/nope", "/api/status/nope", "/api/transcript/nope"):
        reply = client.get(url, headers={"Origin": "https://krish544.com"})
        assert reply.status_code == 404 and reply.get_json()["error"]
        assert reply.headers["Access-Control-Allow-Origin"] == "https://krish544.com"
    check = client.options("/api/uploads/x/0", headers={"Origin": "https://krish544.com",
                                                        "Access-Control-Request-Method": "PUT"})
    assert "PUT" in check.headers["Access-Control-Allow-Methods"]
    assert "Access-Control-Allow-Origin" not in client.get("/api/status", headers={"Origin": "https://evil.com"}).headers


def info(seconds, gigabytes=0.1):
    return {"duration": seconds, "size": int(gigabytes * 1024 ** 3), "has_audio": True}


def test_lanes():
    assert jobs_module.estimate(info(120))[0] == "fast"
    assert jobs_module.estimate(info(1300, 9.1))[0] == "long"


def test_shortest_first_but_waiting_counts():
    queue = jobs_module.Jobs(start=False)
    long, short = queue.add("a", info=info(6000)), queue.add("b", info=info(2000))
    assert [j["id"] for j in queue._queue("long")] == [short, long]
    queue.jobs[long]["created"] -= 3600
    assert [j["id"] for j in queue._queue("long")] == [long, short]


def test_short_video_is_not_stuck_behind_a_long_one(monkeypatch):
    monkeypatch.setattr(jobs_module, "KEEPALIVE_SECONDS", 3600)
    monkeypatch.setattr(jobs_module.httpx, "head", lambda *a, **k: None)
    monkeypatch.setattr(jobs_module, "rate_file",
                        lambda path, info, accurate, stage: (time.sleep(3 if accurate else 0.1), (REVIEW, ""))[1])
    queue = jobs_module.Jobs()
    long = queue.add("a", info=info(6000))
    short = queue.add("b", info=info(60))
    time.sleep(1)
    assert queue.status(short)["status"] == "done"
    assert queue.status(long)["status"] == "processing"
