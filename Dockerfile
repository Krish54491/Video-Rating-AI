FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Keep both speech models in the image, so waking from sleep downloads nothing.
ENV HF_HOME=/models
RUN python -c "from faster_whisper import download_model; download_model('tiny.en'); download_model('small')"
ENV HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

COPY *.py ./

# One process only: the queue lives in memory. Threads handle many visitors at once.
CMD ["sh", "-c", "exec gunicorn rater:app --workers 1 --threads 32 --timeout 300 --bind 0.0.0.0:${PORT:-8080}"]
