"""Chunked uploads. Each chunk is written straight to its place in the file,
so chunks can arrive in any order and be sent again if one fails."""
import math
import os
import shutil
import threading
import time
import uuid

UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "uploads")
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
GB = 1024 ** 3
MAX_UPLOAD = int(float(os.getenv("MAX_UPLOAD_GB", "10")) * GB)
DISK_LIMIT = int(float(os.getenv("DISK_LIMIT_GB", "80")) * GB)
CHUNK_SIZE = 16 * 1024 * 1024
STALE_AFTER = 30 * 60  # seconds without a new chunk
PREFIX = "video_"


class UploadError(Exception):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status


def delete_file(path, retries=5, delay=0.5):
    """Delete a file with retries to handle Windows file locking."""
    for attempt in range(retries):
        try:
            if path and os.path.exists(path):
                os.remove(path)
            return True
        except PermissionError:
            if attempt < retries - 1:
                time.sleep(delay)
        except OSError:
            return False
    return False


def check_name(name):
    extension = name.rsplit(".", 1)[-1].lower() if isinstance(name, str) and "." in name else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise UploadError("bad_type", "That file type isn't supported. Use MP4, MOV, MKV, AVI or WebM.")
    return extension


class Uploads:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = {}        # uploads still receiving chunks
        self.files = {}         # path -> bytes reserved, until the video is deleted
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        for name in os.listdir(UPLOAD_FOLDER):      # left over from a crash or restart
            if name.startswith(PREFIX):
                delete_file(os.path.join(UPLOAD_FOLDER, name))

    def reserve(self, name, size):
        """Claim disk space for a video and return the path to save it to."""
        extension = check_name(name)
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise UploadError("bad_size", "That file is empty.")
        if size > MAX_UPLOAD:
            raise UploadError("too_large", f"That video is too big. The limit is {MAX_UPLOAD / GB:g} GB.", 413)
        path = os.path.join(UPLOAD_FOLDER, f"{PREFIX}{uuid.uuid4().hex}.{extension}")
        with self.lock:
            written = sum(os.path.getsize(p) for p in self.files if os.path.exists(p))
            reserved = sum(self.files.values())
            still_coming = max(reserved - written, 0)
            if reserved + size > DISK_LIMIT or still_coming + size > shutil.disk_usage(UPLOAD_FOLDER).free - GB:
                raise UploadError("busy", "The server is full right now. Please try again in a few minutes.", 503)
            self.files[path] = size
        return path

    def release(self, path):
        if path:
            delete_file(path)
            with self.lock:
                self.files.pop(path, None)

    def start(self, name, size, ip):
        path = self.reserve(name, size)
        open(path, "wb").close()
        upload = {"id": uuid.uuid4().hex, "path": path, "size": size, "ip": ip, "received": set(),
                  "chunks": math.ceil(size / CHUNK_SIZE), "touched": time.time()}
        with self.lock:
            self.active[upload["id"]] = upload
        return upload

    def get(self, upload_id):
        with self.lock:
            upload = self.active.get(upload_id)
            if upload is None:
                raise UploadError("upload_not_found", "This upload has expired. Please start again.", 404)
            upload["touched"] = time.time()
            return upload

    def write_chunk(self, upload_id, index, stream):
        upload = self.get(upload_id)
        if not 0 <= index < upload["chunks"]:
            raise UploadError("bad_chunk", "The upload got mixed up. Please start again.")
        start = index * CHUNK_SIZE
        left = min(CHUNK_SIZE, upload["size"] - start)
        with open(upload["path"], "r+b") as file:
            file.seek(start)
            while left > 0:
                block = stream.read(min(1024 * 1024, left))
                if not block:
                    raise UploadError("chunk_incomplete", "Part of the upload was cut off. Please retry it.")
                file.write(block)
                left -= len(block)
        with self.lock:
            upload["received"].add(index)
            upload["touched"] = time.time()
            return len(upload["received"])

    def finish(self, upload_id):
        """Hand the finished file over and forget the upload."""
        upload = self.get(upload_id)
        with self.lock:
            missing = sorted(set(range(upload["chunks"])) - upload["received"])
            if missing:
                raise UploadError("upload_incomplete", f"{len(missing)} parts of the upload are missing.", 409)
            if self.active.pop(upload_id, None) is None:
                raise UploadError("upload_not_found", "This upload was already submitted.", 404)
        return upload["path"]

    def cancel(self, upload_id):
        with self.lock:
            upload = self.active.pop(upload_id, None)
        if upload:
            self.release(upload["path"])

    def count(self, ip):
        with self.lock:
            return sum(1 for u in self.active.values() if u["ip"] == ip)

    def cleanup(self):
        with self.lock:
            stale = [i for i, u in self.active.items() if time.time() - u["touched"] > STALE_AFTER]
        for upload_id in stale:
            self.cancel(upload_id)
