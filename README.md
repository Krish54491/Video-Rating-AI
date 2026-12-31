# AI Video Rater
Upload a video (or paste a YouTube link) and get a score out of 10 for its visuals, audio and script, plus feedback. This is the API behind the Video Rater on [krish544.com](https://krish544.com).

## How it rates
| Part | Weight | How |
| --- | --- | --- |
| Visual | 30% | Samples frames for blur, lighting, shake and resolution, then an AI checks a few screenshots |
| Audio | 30% | Voice compared with background noise, distortion, loudness and how clear the speech is |
| Script | 40% | Whisper transcribes the speech on the server, then an AI rates the transcript |

A part that can't be rated is skipped, not counted as 0. Public YouTube videos are watched and rated by Gemini instead of being downloaded.

## Run it locally
You need Python 3.13 and [ffmpeg](https://ffmpeg.org/) on your PATH.
```
pip install -r requirements.txt
python rater.py
```
It runs on http://localhost:8080. The speech models download the first time they're used.

Run the tests with `pip install pytest` and then `pytest`.

## Settings
Put these in a `.env` file locally, or in the service's variables on Railway.

| Name | Needed for | Default |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | AI ratings | |
| `GEMINI_API_KEY` | YouTube links, and backup AI ratings | |
| `RESEND_API_KEY`, `EMAIL_FROM` | Emailed reviews. The sender's domain must be verified in Resend, e.g. `AI Video Rater <rater@krish544.com>` | |
| `ALLOWED_ORIGINS` | Sites that may call the API, separated by commas | krish544.com and local dev |
| `VIDEOS_PER_HOUR`, `MAX_UNFINISHED_PER_USER` | Limits per visitor | 10, 2 |
| `MAX_UPLOAD_GB`, `MAX_VIDEO_MINUTES`, `DISK_LIMIT_GB` | Size limits | 10, 120, 80 |
| `FAST_WORKERS`, `LONG_WORKERS`, `WHISPER_THREADS` | Processing | 2, 1, 8 |
| `OPENROUTER_MODELS`, `GEMINI_MODELS` | Which AI models rate uploads, in order | see `llm.py` |
| `YOUTUBE_MODELS` | Which Gemini models rate YouTube links. All are asked at once, except lite models, which are the backup | see `llm.py` |

## Deploy on Railway
`railway.json` and the `Dockerfile` set everything up, including Serverless, so it sleeps when nobody is using it. Keep it at **one replica**: the queue lives in memory. That also means a redeploy loses unfinished videos.

The first request after sleeping can be slow or return a 502, so callers should retry.

## API
Errors always look like `{"success": false, "code": "...", "error": "a message you can show"}`.

| Request | What it does |
| --- | --- |
| `POST /api/uploads` `{filename, size}` | Starts an upload. Returns `upload_id`, `chunk_size` and `chunks` |
| `PUT /api/uploads/<upload_id>/<n>` | Sends chunk `n` (from 0) as the raw body. Any order, safe to repeat |
| `POST /api/uploads/<upload_id>/complete` | Puts the video in the queue. Returns `job_id` |
| `DELETE /api/uploads/<upload_id>` | Cancels an upload |
| `POST /api/rate` form field `video` | Sends a whole video in one request, up to 1 GB |
| `POST /api/rate-youtube` `{url}` | Rates a public YouTube video |
| `GET /api/status/<job_id>` | `status` (`queued`, `processing`, `done`, `error`), `stage`, `queue_position`, `estimated_seconds`, `offer_email`, then `review` |
| `POST /api/jobs/<job_id>/email` `{email}` | Emails the review when it's done |
| `GET /api/transcript/<job_id>` | Downloads that video's transcript |

Videos are deleted as soon as they're rated. Reviews and transcripts are kept for an hour.

## Files
- `rater.py`: the API routes and limits
- `uploads.py`: chunked uploads and disk space
- `jobs.py`: the queue and the steps for rating a video
- `scoring.py`: transcription, and measuring the picture and sound
- `llm.py`: AI ratings and YouTube
- `review.py`, `mailer.py`: building and emailing the review
