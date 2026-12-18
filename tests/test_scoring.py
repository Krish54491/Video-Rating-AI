import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scoring


def make_video(path, *filters, source="testsrc2=size=1280x720:rate=30:duration=4", audio=True):
    args = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", source]
    if audio:
        args += ["-f", "lavfi", "-i", "sine=frequency=300:duration=4", "-shortest"]
    if filters:
        args += ["-vf", ",".join(filters)]
    subprocess.run(args + ["-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)
    return str(path)


def visual(path):
    return scoring.score_visual(path, scoring.probe(path))


def test_probe_reads_video(tmp_path):
    info = scoring.probe(make_video(tmp_path / "a.mp4"))
    assert info["duration"] == pytest.approx(4, abs=0.2)
    assert (info["width"], info["height"], info["has_audio"]) == (1280, 720, True)


def test_probe_rejects_files_that_are_not_videos(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(scoring.MediaError):
        scoring.probe(str(bad))


def test_blur_lowers_visual_score(tmp_path):
    good = visual(make_video(tmp_path / "good.mp4"))
    blurred = visual(make_video(tmp_path / "blur.mp4", "gblur=sigma=12"))
    assert blurred["score"] < good["score"]
    assert "The picture is blurry or out of focus" in blurred["issues"]


def test_dark_video_is_reported(tmp_path):
    dark = visual(make_video(tmp_path / "dark.mp4", "eq=brightness=-0.8"))
    assert "The picture is too dark" in dark["issues"]


def test_portrait_frames_keep_their_shape(tmp_path):
    path = make_video(tmp_path / "tall.mp4", source="testsrc2=size=720x1280:rate=30:duration=2")
    assert scoring.grab_frame(path, 1).shape[:2] == (1280, 720)


def fake_speech(monkeypatch, seconds=10, noise=0.0005, gain=0.1):
    """Alternate one second of 'voice' with one second of background."""
    rng = np.random.default_rng(1)
    audio = rng.normal(0, noise, seconds * scoring.SAMPLE_RATE).astype(np.float32)
    parts = []
    for second in range(0, seconds, 2):
        start = second * scoring.SAMPLE_RATE
        end = start + scoring.SAMPLE_RATE
        audio[start:end] += rng.normal(0, gain, scoring.SAMPLE_RATE).astype(np.float32)
        parts.append({"start": start, "end": end})
    monkeypatch.setattr(scoring, "get_speech_timestamps", lambda *a, **k: parts)
    return np.clip(audio, -1, 1)


def test_background_noise_caps_audio_score_even_when_words_are_clear(monkeypatch):
    clean = scoring.score_audio(fake_speech(monkeypatch), 0.95)
    noisy = scoring.score_audio(fake_speech(monkeypatch, noise=0.04), 0.95)
    assert clean["score"] > 9
    assert noisy["score"] < 4
    assert noisy["issues"]


def test_distortion_lowers_audio_score(monkeypatch):
    distorted = scoring.score_audio(fake_speech(monkeypatch, gain=2.0), 0.95)
    assert distorted["score"] <= 4
    assert "The audio is distorted (too loud for the mic)" in distorted["issues"]


def test_silence_is_not_rated():
    result = scoring.score_audio(np.zeros(5 * scoring.SAMPLE_RATE, np.float32), 0)
    assert result["score"] is None
    assert result["reason"]
