import uuid
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import os
import re
from openai import OpenAI
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
from faster_whisper import WhisperModel

app = Flask(__name__)
CORS(app,
     resources={r"/*": {"origins": [
        "https://krish544.com",
        "http://localhost:5173",
        "http://localhost:8788",
     ]}},
     allow_headers=["Content-Type", "*"],
     methods=["GET", "POST", "OPTIONS"],
     supports_credentials=True)
openrouter_key=os.getenv("OPENROUTER_API_KEY")

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

MAX_CONCURRENT = 2
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")


def extract_frames(video_path, frame_interval=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            frames.append(frame)
        count += 1

    cap.release()
    return frames

def blurriness_score(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def average_blurriness(video_path):
    frames = extract_frames(video_path)
    scores = [blurriness_score(f) for f in frames]
    return np.mean(scores)

def extract_audio(video_path):
    segments, info = whisper_model.transcribe(
        video_path,
        language="en",
        beam_size=5,
        vad_filter=True,
    )

    transcript = ""
    clear_audio = 0
    unclear_audio = 0
    transcribedCount = 0

    for segment in segments:
        text = segment.text.strip()
        transcribedCount += 1
        if len(text) > 10:
            clear_audio += 1
        else:
            unclear_audio += 1
        transcript += text + "\n "

    video_stem = os.path.splitext(os.path.basename(video_path))[0]
    transcript_path = os.path.join(UPLOAD_FOLDER, f"transcription_{video_stem}.txt")
    with open(transcript_path, "w") as f:
        f.write(transcript)

    return transcript, clear_audio, unclear_audio, transcribedCount


job_queue = deque()
job_status = {}
queue_lock = threading.Lock()
JOB_TTL = 3600  # seconds – remove completed/errored jobs after 1 hour
TRANSCRIPT_TTL = 300  # seconds – remove transcript files after 5 minutes

def _delete_file(path, retries=5, delay=0.5):
    """Delete a file with retries to handle Windows file locking."""
    for i in range(retries):
        try:
            if path and os.path.exists(path):
                os.remove(path)
            return True
        except PermissionError:
            if i < retries - 1:
                time.sleep(delay)
        except OSError:
            return False
    return False

def process_job(job_id, video_path):
    try:
        print(f"[{job_id}] Processing started for {video_path}")
        job_status[job_id]["status"] = "processing"
        job_status[job_id]["queue_position"] = 0
        result = rate_video(video_path)
        job_status[job_id]["result"] = result
        job_status[job_id]["status"] = "done"
        print(f"[{job_id}] Processing completed successfully")
    except Exception as e:
        print(f"[{job_id}] Processing failed: {e}")
        import traceback
        traceback.print_exc()
        job_status[job_id]["status"] = "error"
        job_status[job_id]["result"] = str(e)
    finally:
        if _delete_file(video_path):
            print(f"[{job_id}] Cleaned up video file: {video_path}")
        else:
            print(f"[{job_id}] Failed to clean up video file: {video_path}")

def queue_manager():
    while True:
        with queue_lock:
            # Cleanup abandoned jobs (done/error older than JOB_TTL)
            now = time.time()
            stale = [jid for jid, j in job_status.items()
                     if j["status"] in ("done", "error")
                     and now - j.get("created_at", now) > JOB_TTL]
            for jid in stale:
                video_path = job_status[jid].get("video_path")
                _delete_file(video_path)
                del job_status[jid]

            # Cleanup old transcript files
            for f in os.listdir(UPLOAD_FOLDER):
                if f.startswith("transcription_") and f.endswith(".txt"):
                    fpath = os.path.join(UPLOAD_FOLDER, f)
                    if now - os.path.getmtime(fpath) > TRANSCRIPT_TTL:
                        _delete_file(fpath)

            processing_count = sum(1 for j in job_status.values() if j["status"] == "processing")
            pending = [jid for jid in job_status if job_status[jid]["status"] == "queued"]
            for idx, jid in enumerate(pending, 1):
                job_status[jid]["queue_position"] = idx
            while processing_count < MAX_CONCURRENT and job_queue:
                job_id = job_queue.popleft()
                video_path = job_status[job_id].get("video_path")
                executor.submit(process_job, job_id, video_path)
                processing_count += 1
        time.sleep(0.5)

executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT)
queue_thread = threading.Thread(target=queue_manager, daemon=True)
queue_thread.start()


def rate_script(transcript = ""):
    if(not transcript):
       return -1, "No transcript found"
    
    if not openrouter_key:
        print("ERROR: OPENROUTER_API_KEY not set!")
        return -1, "No API Key"
    
    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_key,
        )
        completion = client.chat.completions.create(
            model="openrouter/free",
            timeout=30.0,
            messages=
            [
              {
                "role": "user",
                "content": ("Rate how good this video is out of ten based on the transcript of it, before giving your rating say exactly as follows \\\"My final rating for the video is\\\" You must say that before giving your number rating! Under no circumstances should you add asterisks! Transcript:" + transcript)
                }
            ]
        )

        try:
            aiComment = completion.choices[0].message.content
            print(completion.choices[0].message.content)
            script_score = float((re.search(r'My final rating for the video is\s+(\d+(?:\.\d+)?)', completion.choices[0].message.content, re.IGNORECASE)).group(1)) *.1

        except Exception as e:
            print("Error parsing response:", e)
            script_score = -1.0

        
        # print(f"Transcript Script Score: {script_score:.2f}")
        return script_score, aiComment
    except Exception as e:
        print(f"Error calling OpenRouter API: {str(e)}")
        return -1, "Error calling OpenRouter API"

@app.route('/download-transcript')
def download_transcript():
    # Return the most recent transcription file from uploads/
    transcripts = sorted(
        [f for f in os.listdir(UPLOAD_FOLDER) if f.startswith("transcription_") and f.endswith(".txt")],
        key=lambda f: os.path.getmtime(os.path.join(UPLOAD_FOLDER, f)),
        reverse=True,
    )
    if transcripts:
        return send_file(os.path.join(UPLOAD_FOLDER, transcripts[0]), as_attachment=True)
    else:
        return "Transcript not found.", 404

@app.route("/rate")
def rate_video(video_path):
    try:
        visual_score = average_blurriness(video_path)
        norm_visual = min(max(visual_score / 1000, 0), 1.0)

        transcript, clear_audio, unclear_audio, transcribedCount = extract_audio(video_path)

        if transcribedCount > 0:
            audio_score = (clear_audio - unclear_audio) / transcribedCount
        else:
            audio_score = 0
        norm_audio = min(max(audio_score, 0), 1.0)
        script_raw, aiComment = rate_script(transcript)
        norm_script = min(max(script_raw, 0), 1.0)
        
        final_score = 0.2 * norm_visual + 0.4 * norm_audio + .4 * norm_script

        return f'''
        <p>Visual Score: {(norm_visual*10):.2f}</p>
        <p>Audio Score: {(norm_audio*10):.2f}</p>
        <p>Script Score: {(norm_script*10):.2f}</p>
        <p>AI Comment: {aiComment}</p>
        <p>Final Score: {(final_score*10):.2f}</p>
        '''
    
    except Exception as e:
        print(f"Error in rate_video: {str(e)}")
        import traceback
        traceback.print_exc()
        return f'''
        <p>Error: {str(e)}</p>
        <p>Final Score: -1</p>
        '''
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET", "POST"])
def upload_video():
    if request.method == "POST":
        if 'video' not in request.files:
            return "No file part"
        file = request.files['video']
        if file.filename == '':
            return "No selected file"
        if file and allowed_file(file.filename):
            video_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(video_path)

            job_id = str(uuid.uuid4())
            with queue_lock:
                job_status[job_id] = {
                    "status": "queued",
                    "result": None,
                    "queue_position": len(job_queue) + 1,
                    "video_path": video_path,
                    "created_at": time.time(),
                }
                job_queue.append(job_id)

            return '''
            <!doctype html>
            <html>
            <head>
            <title>AI Video Rater</title>
            <script>
              let position = ''' + str(job_status[job_id]["queue_position"]) + ''';
              function updateProgress() {
                document.getElementById('progress').style.display = 'block';
                document.getElementById('progress').innerText = 'Video queued. Position: ' + position + '...';
              }
              function pollStatus() {
                fetch("/api/status/''' + job_id + '''")
                  .then(r => r.json())
                  .then(data => {
                    if (data.status === "done") {
                      document.getElementById('result').innerHTML = data.result;
                      document.getElementById('progress').style.display = 'none';
                    } else if (data.status === "error") {
                      document.getElementById('result').innerHTML = '<p>Error: ' + data.error + '</p>';
                      document.getElementById('progress').style.display = 'none';
                    } else {
                      position = data.queue_position;
                      updateProgress();
                      setTimeout(pollStatus, 2000);
                    }
                  })
                  .catch(() => setTimeout(pollStatus, 3000));
              }
              updateProgress();
              pollStatus();
            </script>
            </head>
            <body>
            <h1>AI Video Rater</h1>
            <p>If the script score is -1 it means the AI errored out and could not give a rating. Also only works for english videos and videos shorter than 30 minutes</p>
            <form method=post enctype=multipart/form-data>
              <input type=file name=video accept="video/*" required>
              <input type=submit value=Upload>
            </form>
            <div id="progress" style="color:blue; font-weight:bold;">
              Video queued...
            </div>
            <div id="result"></div>
            <p><a href="/download-transcript" download>
               <button type="button">Download Transcript</button>
            </a></p>
            </body>
            </html>
            '''
        else:
            return "Invalid file type. Please upload a video file."
    return '''
    <!doctype html>
    <html>
    <head>
    <title>AI Video Rater</title>
    <script>
      function showProgress() {
        document.getElementById('progress').style.display = 'block';
      }
    </script>
    </head>
    <body>
    <h1>AI Video Rater</h1>
    <p>If the script score is -1 it means the AI errored out and could not give a rating. Also only works for english videos and videos shorter than 30 minutes</p>
    <form method=post enctype=multipart/form-data onsubmit="showProgress()">
      <input type=file name=video accept="video/*" required>
      <input type=submit value=Upload>
    </form>
    <div id="progress" style="color:blue; font-weight:bold; display:none;">
      Video Rating in Progress...
    </div>
    </body>
    </html>
    '''

@app.route("/api/rate", methods=["POST", "OPTIONS"])
def api_rate():
    """
    POST /api/rate
    FormData:
      video: file
    Returns:
      {
        "success": bool,
        "job_id": string,
        "queue_position": int,
        "message": string
      }
    """
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200
    
    try:
        if "video" not in request.files:
            return jsonify({"success": False, "error": "No video file uploaded"}), 400

        video = request.files["video"]
        
        if video.filename == '':
            return jsonify({"success": False, "error": "No file selected"}), 400
        
        if not allowed_file(video.filename):
            return jsonify({"success": False, "error": "Invalid file type. Please upload a video file."}), 400

        filename = os.path.join(UPLOAD_FOLDER, video.filename)
        video.save(filename)

        job_id = str(uuid.uuid4())
        with queue_lock:
            job_status[job_id] = {
                "status": "queued",
                "result": None,
                "queue_position": len(job_queue) + 1,
                "video_path": filename,
                "created_at": time.time(),
            }
            job_queue.append(job_id)

        return jsonify({
            "success": True,
            "job_id": job_id,
            "queue_position": job_status[job_id]["queue_position"],
            "message": f"Video queued. Position: {job_status[job_id]['queue_position']}"
        })
    
    except Exception as e:
        print(f"Error in /api/rate: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/status/<job_id>", methods=["GET"])
def job_status_endpoint(job_id):
    with queue_lock:
        if job_id not in job_status:
            print(f"[API] Status poll for {job_id}: not found")
            return jsonify({"error": "Job not found"}), 404

        job = job_status[job_id]
        response = {
            "job_id": job_id,
            "status": job["status"],
            "queue_position": job["queue_position"],
        }

        if job["status"] == "done":
            response["result"] = job["result"]
        elif job["status"] == "error":
            response["error"] = job["result"]

        print(f"[API] Status poll for {job_id}: {job['status']}")

    return jsonify(response)
@app.route('/api_transcript', methods=['GET', 'OPTIONS'])
def api_transcript():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200
    
    transcripts = sorted(
        [f for f in os.listdir(UPLOAD_FOLDER) if f.startswith("transcription_") and f.endswith(".txt")],
        key=lambda f: os.path.getmtime(os.path.join(UPLOAD_FOLDER, f)),
        reverse=True,
    )
    if transcripts:
        return send_file(os.path.join(UPLOAD_FOLDER, transcripts[0]), as_attachment=True)
    else:
        return jsonify({"error": "File not found"}), 404

@app.route("/api/status")
def root():
    return jsonify({"status": "API running"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)