"""Measures a video file: transcript, audio score and visual score.

Everything is read from disk through ffmpeg. The video itself is never loaded
into memory, so a 10 GB file costs about the same RAM as a small one.
"""
import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

SAMPLE_RATE = 16000
FAST_MODEL = "tiny.en"
ACCURATE_MODEL = "small"
CPU_THREADS = int(os.getenv("WHISPER_THREADS", "4"))

FRAME_COUNT = 12
FRAME_HEIGHT = 720      # frames are scaled to this short side so blur is comparable
BURST_COUNT = 3
BURST_FPS = 10
BURST_SECONDS = 1.5
BURST_SIZE = (320, 180)


class MediaError(Exception):
    """The video can't be rated. The message is safe to show to the user."""


# ---------- ffmpeg helpers ----------

def _run(args, timeout):
    try:
        return subprocess.run(args, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise MediaError("The video took too long to read. Try a shorter or smaller video.")


def probe(path):
    """Return duration, size and stream info, or raise MediaError."""
    out = _run(["ffprobe", "-v", "error", "-show_entries",
                "format=duration:stream=codec_type,width,height,duration:stream_disposition=attached_pic",
                "-of", "json", path], 60)
    try:
        data = json.loads(out.stdout)
        streams = data.get("streams", [])
        durations = [data.get("format", {}).get("duration")] + [s.get("duration") for s in streams]
        duration = next(float(d) for d in durations if d not in (None, "N/A"))
    except (ValueError, StopIteration):
        raise MediaError("This file couldn't be read as a video. It may be damaged or incomplete.")

    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise MediaError("This file has no video in it.")
    if duration <= 0:
        raise MediaError("This video is empty.")
    return {
        "duration": duration,
        "width": video.get("width", 0),
        "height": video.get("height", 0),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
        "size": os.path.getsize(path),
    }


def load_audio(path):
    out = _run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1",
                "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"], 1800)
    if not out.stdout:
        raise MediaError("The audio couldn't be read.")
    return np.frombuffer(out.stdout, np.int16).astype(np.float32) / 32768.0


def grab_frame(path, at):
    """One colour frame with its short side scaled to FRAME_HEIGHT, or None."""
    scale = f"scale='if(gt(iw,ih),-2,{FRAME_HEIGHT})':'if(gt(iw,ih),{FRAME_HEIGHT},-2)'"
    out = _run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-ss", f"{at:.3f}", "-i", path,
                "-frames:v", "1", "-vf", scale, "-f", "image2pipe", "-c:v", "bmp", "-"], 120)
    if not out.stdout:
        return None
    return cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)


def grab_burst(path, at):
    """A short run of small grey frames, used to measure shake."""
    w, h = BURST_SIZE
    out = _run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-ss", f"{at:.3f}", "-i", path,
                "-t", str(BURST_SECONDS), "-vf", f"fps={BURST_FPS},scale={w}:{h}",
                "-pix_fmt", "gray", "-f", "rawvideo", "-"], 120)
    count = len(out.stdout) // (w * h)
    return np.frombuffer(out.stdout[:count * w * h], np.uint8).reshape(count, h, w)


# ---------- transcription ----------

_models = {}
_model_lock = threading.Lock()


def get_model(name):
    with _model_lock:
        if name not in _models:
            model = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=CPU_THREADS)
            _models[name] = BatchedInferencePipeline(model)
        return _models[name]


def transcribe(audio, accurate=False):
    """Return the transcript and Whisper's average confidence (0-1)."""
    model = get_model(ACCURATE_MODEL if accurate else FAST_MODEL)
    segments, _ = model.transcribe(audio, language="en", beam_size=1, batch_size=8)
    lines, logprobs, lengths = [], [], []
    for segment in segments:
        text = segment.text.strip()
        if text:
            lines.append(text)
            logprobs.append(segment.avg_logprob)
            lengths.append(max(segment.end - segment.start, 0.1))
    confidence = float(np.exp(np.average(logprobs, weights=lengths))) if lines else 0.0
    return "\n".join(lines), confidence


# ---------- scoring ----------

def ramp(value, bad, good):
    """Map value to 0-1, where `bad` is 0 and `good` is 1 (either may be larger)."""
    return float(np.clip((value - bad) / (good - bad), 0, 1))


def _db(power):
    return 10 * np.log10(max(float(power), 1e-10))


def score_audio(audio, confidence):
    """Score 0-10 from noise, clipping, loudness and clarity. None if nobody speaks."""
    speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=200, speech_pad_ms=50))
    mask = np.zeros(len(audio), bool)
    for part in speech:
        mask[part["start"]:part["end"]] = True
    if mask.sum() < SAMPLE_RATE:
        return {"score": None, "reason": "No speech was found in this video.", "issues": []}

    # Energy in 50 ms blocks, split into speech and the gaps around it.
    size = SAMPLE_RATE // 20
    count = len(audio) // size
    power = (audio[:count * size].reshape(count, size) ** 2).mean(axis=1)
    speaking = mask[:count * size].reshape(count, size).mean(axis=1)
    voice = power[speaking > 0.9]
    gaps = power[speaking < 0.1]
    if len(voice) == 0:
        voice = power
    # Without enough pauses, the quietest moments during speech stand in for the background.
    noise = np.median(gaps) if len(gaps) >= 10 else np.percentile(voice, 5)
    snr = _db(np.mean(voice)) - _db(noise)
    loudness = _db(np.mean(voice))
    clipped = float(np.mean(np.abs(audio[mask]) > 0.985))

    noise_score = ramp(snr, 5, 30)
    clean_score = ramp(clipped, 0.01, 0.0005)
    score = (0.5 * noise_score
             + 0.25 * ramp(confidence, 0.35, 0.8)
             + 0.15 * clean_score
             + 0.10 * min(ramp(loudness, -45, -30), ramp(loudness, -5, -10)))
    # Understandable words don't make up for a noisy or distorted recording.
    score = min(score, 0.2 + 0.8 * noise_score, 0.4 + 0.6 * clean_score)

    issues = []
    if snr < 12:
        issues.append("Loud background noise or music behind the voice")
    elif snr < 20:
        issues.append("Noticeable background noise")
    if clipped > 0.003:
        issues.append("The audio is distorted (too loud for the mic)")
    if loudness < -38:
        issues.append("The voice is very quiet")
    if confidence < 0.5:
        issues.append("Some speech is hard to make out")
    return {"score": round(score * 10, 2), "issues": issues,
            "metrics": {"snr_db": round(float(snr), 1), "loudness_db": round(float(loudness), 1),
                        "clipped": round(clipped, 5), "confidence": round(confidence, 3)}}


def _sharpness(frame):
    """Sharpness of the sharpest areas, so a blurred background isn't punished."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)    # stops grain counting as detail
    lap = cv2.Laplacian(grey, cv2.CV_64F)
    h, w = (d // 8 * 8 for d in lap.shape)
    tiles = lap[:h, :w].reshape(8, h // 8, 8, w // 8).var(axis=(1, 3))
    return float(np.percentile(tiles, 90))


def _shake(burst):
    """Jitter between frames, as a percentage of the frame width."""
    if len(burst) < 4:
        return None
    window = cv2.createHanningWindow(BURST_SIZE, cv2.CV_32F)
    moves = []
    for a, b in zip(burst, burst[1:]):
        (dx, dy), response = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), window)
        # A weak match means a cut or a subject moving, not the camera.
        moves.append((dx, dy) if response > 0.15 else (0.0, 0.0))
    # A smooth pan has steady movement; shake keeps changing direction.
    change = np.diff(np.array(moves), axis=0)
    return float(np.median(np.hypot(change[:, 0], change[:, 1])) / BURST_SIZE[0] * 100)


def score_visual(path, info):
    """Score 0-10 from sharpness, exposure, shake and resolution, plus sample frames."""
    duration = info["duration"]
    times = [duration * (i + 0.5) / FRAME_COUNT for i in range(FRAME_COUNT)]
    starts = [max(0.0, duration * (i + 0.5) / BURST_COUNT - BURST_SECONDS / 2) for i in range(BURST_COUNT)]
    with ThreadPoolExecutor(4) as pool:
        frame_jobs = [pool.submit(grab_frame, path, t) for t in times]
        burst_jobs = [pool.submit(grab_burst, path, t) for t in starts]
        frames = [f for f in (job.result() for job in frame_jobs) if f is not None]
        shakes = [s for s in (_shake(job.result()) for job in burst_jobs) if s is not None]
    if not frames:
        raise MediaError("No pictures could be read from this video.")

    sharpness = float(np.median([_sharpness(f) for f in frames]))
    greys = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    # Judge the brightest and darkest areas, not the average: a dark-themed screen
    # recording or a white slide is fine as long as it has contrast.
    highlights = float(np.median([np.percentile(g, 95) for g in greys]))
    shadows = float(np.median([np.percentile(g, 2) for g in greys]))
    shake = float(np.median(shakes)) if shakes else 0.0
    short_side = min(info["width"], info["height"])

    sharp_score = ramp(np.log10(max(sharpness, 1)), 0.8, 2.3)
    light_score = min(ramp(highlights, 40, 130), ramp(shadows, 210, 130))
    steady_score = ramp(shake, 2.0, 0.3)
    size_score = ramp(short_side, 240, 1080)
    score = 0.45 * sharp_score + 0.2 * light_score + 0.2 * steady_score + 0.15 * size_score
    # One serious fault should show in the score even if everything else is fine.
    score = min(score, 0.3 + 0.7 * min(sharp_score, light_score, steady_score))

    issues = []
    if sharp_score < 0.45:
        issues.append("The picture is blurry or out of focus")
    if highlights < 90:
        issues.append("The picture is too dark")
    elif shadows > 165:
        issues.append("The picture is overexposed")
    if steady_score < 0.6:
        issues.append("The camera is shaky")
    if short_side < 480:
        issues.append("The resolution is low")
    picks = np.linspace(0, len(frames) - 1, min(4, len(frames))).round().astype(int)
    return {"score": round(score * 10, 2), "issues": issues,
            "frames": [frames[i] for i in picks],
            "metrics": {"sharpness": round(sharpness, 1), "highlights": round(highlights, 1),
                        "shadows": round(shadows, 1), "shake": round(shake, 2), "short_side": short_side}}
