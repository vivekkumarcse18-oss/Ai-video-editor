import os
import sys
import json
import uuid
import time
import glob
import re
import queue
import shutil
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version, PackageNotFoundError
from flask import Flask, request, jsonify, Response, send_file, g
from edit_config import (
    load_edit_config, save_edit_config, apply_chat_command, DEFAULT_EDIT_CONFIG,
    PRO_PRESETS, apply_pro_preset, generate_topic_script
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACES_ROOT = os.path.join(BASE_DIR, "workspaces")
os.makedirs(WORKSPACES_ROOT, exist_ok=True)

# Ensure base folders exist for local fallback
for f in ["Raw video", "References", "Refrences", "audio", "Export", "videos"]:
    os.makedirs(os.path.join(BASE_DIR, f), exist_ok=True)

app = Flask(__name__, static_folder=None)

# --- Multi-Session Workspace Resolver (Zero Shared Default Fallback) ---
def _ensure_isolated_workspace(clean_id):
    ws_dir = os.path.join(WORKSPACES_ROOT, clean_id)
    for sub in ["Raw video", "References", "Refrences", "audio", "Export", "videos"]:
        os.makedirs(os.path.join(ws_dir, sub), exist_ok=True)
    meta_path = os.path.join(ws_dir, "metadata.json")
    if not os.path.exists(meta_path):
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump({
                "title": "",
                "description": "",
                "tags": [],
                "categoryId": "22",
                "privacyStatus": "public",
                "script": "",
                "prompts": []
            }, mf, indent=2)
    try:
        os.utime(ws_dir, None)
    except Exception:
        pass
    return ws_dir


def get_session_info(force_new=False):
    """
    Strictly resolves an isolated per-user workspace from Header 'X-Session-ID',
    Query 'session_id', Cookie 'studio_sid', or JSON body.
    NEVER falls back to shared BASE_DIR: anonymous or missing-token requests
    receive a freshly minted cryptographic workspace (`u_<16hex>`) inside workspaces/.
    """
    if not force_new:
        cached = getattr(g, "_resolved_session", None)
        if cached:
            return cached

    session_id = ""
    if not force_new:
        session_id = (
            request.headers.get("X-Session-ID")
            or request.args.get("session_id")
            or request.cookies.get("studio_sid")
            or ""
        )
        if not session_id and request.is_json:
            session_id = (request.get_json(silent=True) or {}).get("session_id") or ""

    clean_id = re.sub(r'[^a-zA-Z0-9_\-]', '', str(session_id or ""))[:64]
    if not clean_id or clean_id in ("default", "null", "undefined"):
        clean_id = f"u_{uuid.uuid4().hex[:16]}"
        g._minted_sid = clean_id

    ws_dir = _ensure_isolated_workspace(clean_id)
    g._resolved_session = (clean_id, ws_dir)
    return clean_id, ws_dir


@app.before_request
def _handle_cors_preflight():
    if request.method == "OPTIONS":
        resp = Response("", status=204)
        return resp


@app.after_request
def _apply_security_cors_and_session_cookie(resp):
    origin = request.headers.get("Origin")
    if origin:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Access-Control-Allow-Credentials"] = "true"
        resp.headers["Vary"] = "Origin"
    else:
        resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Session-ID"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

    minted = getattr(g, "_minted_sid", None)
    if minted and "/api/session/" not in request.path:
        is_https = request.is_secure or request.headers.get("X-Forwarded-Proto", "") == "https"
        resp.set_cookie("studio_sid", minted, max_age=86400 * 30, samesite="Lax", secure=is_https, path="/")
    return resp

def get_workspace_paths(ws_dir):
    return {
        "raw": os.path.join(ws_dir, "Raw video"),
        "ref": os.path.join(ws_dir, "References"),
        "alt_ref": os.path.join(ws_dir, "Refrences"),
        "audio": os.path.join(ws_dir, "audio"),
        "export": os.path.join(ws_dir, "Export"),
        "videos": os.path.join(ws_dir, "videos"),
        "meta": os.path.join(ws_dir, "metadata.json")
    }

# --- Multi-Session Concurrent Job Queue Manager ---
class MultiSessionQueueManager:
    def __init__(self, max_workers=3):
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="StudioWorker")
        self.max_workers = max_workers
        self.sessions = {}  # session_id -> dict state
        self.waiting_queue = []  # list of session_ids waiting for worker execution
        self.active_workers_count = 0

    def _ensure_session(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "status": "idle",       # idle | queued | running | done | error
                "engine": None,
                "script": None,
                "process": None,
                "logs": [],
                "subscribers": [],
                "start_time": 0,
                "quality": "auto",
                "error_message": ""
            }
        return self.sessions[session_id]

    def is_session_active(self, session_id):
        with self.lock:
            state = self.sessions.get(session_id)
            if not state:
                return False
            return state["status"] in ["queued", "running"]

    def subscribe(self, session_id):
        q = queue.Queue(maxsize=1000)
        with self.lock:
            state = self._ensure_session(session_id)
            for item in state["logs"][-200:]:
                q.put_nowait(item)
            state["subscribers"].append(q)
        return q

    def unsubscribe(self, session_id, q):
        with self.lock:
            state = self.sessions.get(session_id)
            if state and q in state["subscribers"]:
                state["subscribers"].remove(q)

    def broadcast(self, session_id, data):
        with self.lock:
            state = self._ensure_session(session_id)
            state["logs"].append(data)
            if len(state["logs"]) > 2000:
                state["logs"].pop(0)

            dead_subs = []
            for q in state["subscribers"]:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    dead_subs.append(q)
            for q in dead_subs:
                state["subscribers"].remove(q)

    def get_queue_position(self, session_id):
        with self.lock:
            if session_id in self.waiting_queue:
                return self.waiting_queue.index(session_id) + 1
            state = self.sessions.get(session_id)
            if state and state["status"] == "running":
                return 0
            return -1

    def submit_job(self, session_id, ws_dir, engine_name, script_name, quality="auto"):
        with self.lock:
            state = self._ensure_session(session_id)
            if state["status"] in ["queued", "running"]:
                return False, f"Job already {state['status']} for this session. Please wait or stop."

            state["status"] = "queued"
            state["engine"] = engine_name
            state["script"] = script_name
            state["quality"] = quality
            state["start_time"] = time.time()
            state["error_message"] = ""
            state["logs"].clear()
            self.waiting_queue.append(session_id)
            queue_pos = len(self.waiting_queue)

        self.broadcast(session_id, {
            "type": "queued",
            "engine": engine_name,
            "position": queue_pos,
            "message": f"⏳ Job queued at position #{queue_pos} (Cloud render worker pool: {self.max_workers} concurrent)...",
            "timestamp": time.strftime("%H:%M:%S")
        })

        def run_task():
            with self.lock:
                if session_id in self.waiting_queue:
                    self.waiting_queue.remove(session_id)
                state["status"] = "running"
                self.active_workers_count += 1

            self.broadcast(session_id, {
                "type": "start",
                "engine": engine_name,
                "message": f"🚀 Starting Engine: {engine_name} ({script_name}) [Quality: {quality.upper()}]...",
                "timestamp": time.strftime("%H:%M:%S")
            })

            script_path = os.path.join(BASE_DIR, script_name)
            cmd = [sys.executable, "-u", script_path]

            proc_env = os.environ.copy()
            proc_env["WORKSPACE_DIR"] = ws_dir
            proc_env["EXPORT_QUALITY"] = quality

            rc = 0
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    universal_newlines=True,
                    cwd=BASE_DIR,
                    encoding="utf-8",
                    errors="replace",
                    env=proc_env
                )
                with self.lock:
                    state["process"] = proc

                last_err_line = ""
                for line in iter(proc.stdout.readline, ''):
                    if not line:
                        break
                    clean_line = line.rstrip()
                    if clean_line:
                        if any(tok in clean_line.lower() for tok in ["error", "exception", "filenotfound", "valueerror", "runtimeerror", "traceback"]):
                            last_err_line = clean_line
                        self.broadcast(session_id, {
                            "type": "log",
                            "engine": engine_name,
                            "line": clean_line,
                            "timestamp": time.strftime("%H:%M:%S")
                        })

                proc.stdout.close()
                rc = proc.wait()
                if rc != 0 and last_err_line:
                    with self.lock:
                        state["error_message"] = last_err_line
            except Exception as e:
                rc = -1
                with self.lock:
                    state["error_message"] = str(e)
                self.broadcast(session_id, {
                    "type": "error",
                    "engine": engine_name,
                    "line": f"Execution error: {str(e)}",
                    "timestamp": time.strftime("%H:%M:%S")
                })
            finally:
                with self.lock:
                    state["process"] = None
                    state["status"] = "done" if rc == 0 else "error"
                    err_msg = state.get("error_message", "")
                    self.active_workers_count = max(0, self.active_workers_count - 1)

                status_msg = "✅ Completed successfully!" if rc == 0 else (err_msg or f"❌ Process terminated with exit code {rc}")
                self.broadcast(session_id, {
                    "type": "complete",
                    "success": (rc == 0),
                    "code": rc,
                    "engine": engine_name,
                    "message": status_msg,
                    "timestamp": time.strftime("%H:%M:%S")
                })
                self.broadcast(session_id, {
                    "type": "end",
                    "engine": engine_name,
                    "code": rc,
                    "message": status_msg,
                    "timestamp": time.strftime("%H:%M:%S")
                })

        self.executor.submit(run_task)
        return True, f"Queued at position #{queue_pos}"

    def stop_job(self, session_id):
        with self.lock:
            state = self.sessions.get(session_id)
            if not state or state["status"] not in ["queued", "running"]:
                return False, "No active job running for this session."

            if state["status"] == "queued" and session_id in self.waiting_queue:
                self.waiting_queue.remove(session_id)
                state["status"] = "idle"
                self.broadcast(session_id, {
                    "type": "end",
                    "engine": state["engine"],
                    "code": -999,
                    "message": "⏹️ Job removed from queue by user.",
                    "timestamp": time.strftime("%H:%M:%S")
                })
                return True, "Job removed from queue."

            proc = state.get("process")
            if proc:
                try:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                    else:
                        proc.terminate()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                state["status"] = "idle"
                state["process"] = None
                self.broadcast(session_id, {
                    "type": "end",
                    "engine": state["engine"],
                    "code": -999,
                    "message": "⏹️ Process stopped by user.",
                    "timestamp": time.strftime("%H:%M:%S")
                })
                return True, "Process stopped."

            return False, "Process could not be stopped."

    def get_status(self, session_id):
        with self.lock:
            state = self.sessions.get(session_id)
            if not state:
                return {
                    "status": "idle",
                    "is_running": False,
                    "current_engine": None,
                    "queue_position": -1,
                    "uptime": 0,
                    "active_workers": self.active_workers_count,
                    "max_workers": self.max_workers,
                    "error_message": ""
                }
            is_running = state["status"] in ["queued", "running"]
            q_pos = self.waiting_queue.index(session_id) + 1 if session_id in self.waiting_queue else (0 if state["status"] == "running" else -1)
            uptime = round(time.time() - state["start_time"], 1) if is_running else 0
            return {
                "status": state["status"],
                "is_running": is_running,
                "current_engine": state["engine"],
                "queue_position": q_pos,
                "uptime": uptime,
                "active_workers": self.active_workers_count,
                "max_workers": self.max_workers,
                "error_message": state.get("error_message", "")
            }

queue_manager = MultiSessionQueueManager(max_workers=int(os.environ.get("RENDER_WORKERS", 4)))

# --- Background Cleanup Thread (Workspaces older than 2 hours) ---
def cleanup_workspaces_worker():
    while True:
        try:
            time.sleep(600)  # Every 10 minutes
            if os.path.exists(WORKSPACES_ROOT):
                now = time.time()
                for entry in os.listdir(WORKSPACES_ROOT):
                    entry_path = os.path.join(WORKSPACES_ROOT, entry)
                    if os.path.isdir(entry_path):
                        if queue_manager.is_session_active(entry):
                            continue
                        try:
                            mtime = os.path.getmtime(entry_path)
                            if (now - mtime) > 7200:  # 2 hours
                                shutil.rmtree(entry_path, ignore_errors=True)
                                with queue_manager.lock:
                                    queue_manager.sessions.pop(entry, None)
                                print(f"[Cleanup] Deleted expired workspace: {entry}")
                        except Exception as e:
                            print(f"[Cleanup] Error processing {entry}: {e}")
        except Exception as e:
            print(f"[Cleanup] Thread exception: {e}")

cleanup_thread = threading.Thread(target=cleanup_workspaces_worker, daemon=True)
cleanup_thread.start()

# --- HTTP Range Streaming Helper for Videos ---
def send_file_partial(file_path):
    if not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404

    size = os.path.getsize(file_path)
    if size <= 0:
        return jsonify({"error": "Video file is empty"}), 404

    range_header = request.headers.get('Range', None)

    if not range_header:
        resp = send_file(file_path, mimetype='video/mp4', as_attachment=False)
        resp.headers['Accept-Ranges'] = 'bytes'
        resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return resp

    byte_range = re.search(r'bytes=(\d+)-(\d*)', range_header)
    if not byte_range:
        resp = send_file(file_path, mimetype='video/mp4', as_attachment=False)
        resp.headers['Accept-Ranges'] = 'bytes'
        resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return resp

    start = int(byte_range.group(1))
    end = int(byte_range.group(2)) if byte_range.group(2) else size - 1
    end = min(end, size - 1)

    if start >= size or end < start:
        return Response("Requested range not satisfiable", status=416, headers={'Content-Range': f'bytes */{size}'})

    length = end - start + 1

    def generate_chunks():
        with open(file_path, 'rb') as f:
            f.seek(start)
            remaining = length
            chunk_size = 1024 * 512
            while remaining > 0:
                read_bytes = min(remaining, chunk_size)
                data = f.read(read_bytes)
                if not data:
                    break
                remaining -= len(data)
                yield data

    response = Response(generate_chunks(), status=206, mimetype='video/mp4')
    response.headers['Content-Range'] = f'bytes {start}-{end}/{size}'
    response.headers['Accept-Ranges'] = 'bytes'
    response.headers['Content-Length'] = str(length)
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response

# --- API Endpoints ---

@app.route("/")
def serve_index():
    index_file = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read(), 200, {
                "Content-Type": "text/html; charset=utf-8",
                "Cache-Control": "no-cache, no-store, must-revalidate"
            }
    return "<h1>Local Video Studio</h1><p>index.html not found</p>", 404


@app.route("/manifest.json")
def serve_manifest():
    p = os.path.join(BASE_DIR, "manifest.json")
    if os.path.exists(p):
        return send_file(p, mimetype="application/manifest+json")
    return jsonify({"error": "manifest missing"}), 404


@app.route("/sw.js")
def serve_sw():
    p = os.path.join(BASE_DIR, "sw.js")
    if os.path.exists(p):
        resp = send_file(p, mimetype="application/javascript")
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return resp
    return "// sw missing", 404


@app.route("/icon-192.png")
@app.route("/icon-512.png")
def serve_pwa_icon():
    name = "icon-512.png" if "512" in request.path else "icon-192.png"
    p = os.path.join(BASE_DIR, name)
    if os.path.exists(p):
        return send_file(p, mimetype="image/png")
    return "", 404


@app.route("/.well-known/assetlinks.json")
def serve_android_assetlinks():
    pkg = os.environ.get("ANDROID_PACKAGE_NAME", "com.editsstudio.aivideoeditor")
    fp = os.environ.get("ANDROID_SHA256_FINGERPRINT", "")
    fps = [x.strip() for x in fp.split(",") if x.strip()] if fp else []
    payload = [{
        "relation": ["delegate_permission/common.handle_all_urls"],
        "target": {
            "namespace": "android_app",
            "package_name": pkg,
            "sha256_cert_fingerprints": fps
        }
    }]
    return jsonify(payload)


@app.route("/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "active_workers": queue_manager.active_workers_count,
        "max_workers": queue_manager.max_workers
    })


@app.route("/api/session/init", methods=["GET"])
def session_init():
    force_new = request.args.get("new") == "1"
    session_id, ws_dir = get_session_info(force_new=force_new)
    resp = jsonify({
        "status": "success",
        "session_id": session_id,
        "workspace": ws_dir,
        "is_isolated": True
    })
    is_https = request.is_secure or request.headers.get("X-Forwarded-Proto", "") == "https"
    resp.set_cookie("studio_sid", session_id, max_age=86400 * 30, samesite="Lax", secure=is_https, path="/")
    return resp


@app.route("/api/session/reset", methods=["POST"])
def session_reset():
    session_id, ws_dir = get_session_info(force_new=True)
    resp = jsonify({
        "status": "success",
        "session_id": session_id,
        "workspace": ws_dir,
        "is_isolated": True
    })
    is_https = request.is_secure or request.headers.get("X-Forwarded-Proto", "") == "https"
    resp.set_cookie("studio_sid", session_id, max_age=86400 * 30, samesite="Lax", secure=is_https, path="/")
    return resp

@app.route("/api/setup", methods=["GET"])
def check_setup():
    required_pkgs = [
        "flask", "fastapi", "uvicorn", "yt-dlp", "edge-tts",
        "faster-whisper", "moviepy", "opencv-python", "pillow",
        "google-api-python-client", "google-auth-oauthlib", "pywebview", "pyinstaller"
    ]
    pkg_status = {}
    for pkg in required_pkgs:
        norm_name = pkg.replace("-", "_")
        installed = False
        ver = None
        for test_name in [pkg, norm_name, pkg.lower(), norm_name.lower()]:
            try:
                ver = version(test_name)
                installed = True
                break
            except PackageNotFoundError:
                continue
        pkg_status[pkg] = {
            "installed": installed,
            "version": ver if installed else "Not installed"
        }

    # Check FFmpeg
    ffmpeg_installed = False
    ffmpeg_path = ""
    try:
        check_cmd = ["where", "ffmpeg"] if os.name == "nt" else ["which", "ffmpeg"]
        res = subprocess.run(check_cmd, capture_output=True, text=True)
        if res.returncode == 0:
            ffmpeg_installed = True
            ffmpeg_path = res.stdout.strip().splitlines()[0]
    except Exception:
        pass

    return jsonify({
        "status": "ok",
        "packages": pkg_status,
        "ffmpeg": {
            "installed": ffmpeg_installed,
            "path": ffmpeg_path or "FFmpeg not detected in PATH"
        }
    })

@app.route("/api/setup/install", methods=["POST"])
def install_package():
    data = request.get_json(silent=True) or {}
    pkg_name = data.get("package")
    if not pkg_name:
        return jsonify({"error": "No package specified"}), 400

    try:
        res = subprocess.run([sys.executable, "-m", "pip", "install", pkg_name], capture_output=True, text=True)
        return jsonify({
            "status": "success" if res.returncode == 0 else "error",
            "code": res.returncode,
            "output": res.stdout + res.stderr
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/links", methods=["GET", "POST"])
def manage_links():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)

    raw_links_path = os.path.join(paths["raw"], "links.txt")
    insta_links_path = os.path.join(paths["audio"], "insta_link.txt")
    ref_links_path = os.path.join(paths["ref"], "style_link.txt")
    alt_ref_links_path = os.path.join(paths["alt_ref"], "style_link.txt")

    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if "yt_links" in data:
            with open(raw_links_path, "w", encoding="utf-8") as f:
                f.write(data["yt_links"].strip() + "\n")
        if "insta_link" in data:
            new_insta = data["insta_link"].strip()
            if not new_insta or new_insta.startswith("http"):
                from build_video import _normalize_social_url
                old_insta = open(insta_links_path, "r", encoding="utf-8").read().strip() if os.path.exists(insta_links_path) else ""
                marker_p = os.path.join(paths["ref"], ".last_url")
                last_fetched = open(marker_p, "r", encoding="utf-8").read().strip() if os.path.exists(marker_p) else ""
                with open(insta_links_path, "w", encoding="utf-8") as f:
                    f.write((new_insta + "\n") if new_insta else "")
                norm_new = _normalize_social_url(new_insta) if new_insta else ""
                if new_insta != old_insta and norm_new != last_fetched:
                    for stale in [os.path.join(paths["audio"], "insta_bgm.mp3")]:
                        if os.path.exists(stale):
                            try: os.remove(stale)
                            except Exception: pass
        if "ref_link" in data:
            new_ref = data["ref_link"].strip()
            if not new_ref or new_ref.startswith("http"):
                from build_video import _normalize_social_url
                old_ref = open(ref_links_path, "r", encoding="utf-8").read().strip() if os.path.exists(ref_links_path) else ""
                marker_p = os.path.join(paths["ref"], ".last_url")
                last_fetched = open(marker_p, "r", encoding="utf-8").read().strip() if os.path.exists(marker_p) else ""
                val = (new_ref + "\n") if new_ref else ""
                with open(ref_links_path, "w", encoding="utf-8") as f:
                    f.write(val)
                try:
                    with open(alt_ref_links_path, "w", encoding="utf-8") as f:
                        f.write(val)
                except Exception:
                    pass
                norm_new = _normalize_social_url(new_ref) if new_ref else ""
                if new_ref != old_ref and norm_new != last_fetched:
                    for stale in [
                        os.path.join(paths["ref"], "ref_sample.mp4"),
                        os.path.join(paths["alt_ref"], "ref_sample.mp4"),
                        os.path.join(paths["ref"], ".last_url"),
                        os.path.join(paths["audio"], "insta_bgm.mp3")
                    ]:
                        if os.path.exists(stale):
                            try: os.remove(stale)
                            except Exception: pass

        return jsonify({"status": "success", "message": "Links saved successfully", "session_id": session_id})

    # GET
    def read_safe(p):
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return f.read().strip()
        return ""

    ref_val = read_safe(ref_links_path) or read_safe(alt_ref_links_path)

    return jsonify({
        "yt_links": read_safe(raw_links_path),
        "insta_link": read_safe(insta_links_path),
        "ref_link": ref_val,
        "session_id": session_id
    })

@app.route("/api/links/clear", methods=["POST"])
def clear_links():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    data = request.get_json(silent=True) or {}
    clear_type = data.get("type", "all")

    targets = []
    if clear_type in ["yt", "all"]:
        targets.append(os.path.join(paths["raw"], "links.txt"))
    if clear_type in ["insta", "all"]:
        targets.extend([
            os.path.join(paths["audio"], "insta_link.txt"),
            os.path.join(paths["ref"], "style_link.txt"),
            os.path.join(paths["alt_ref"], "style_link.txt")
        ])
    if clear_type in ["ref", "all"]:
        targets.extend([
            os.path.join(paths["ref"], "style_link.txt"),
            os.path.join(paths["alt_ref"], "style_link.txt")
        ])

    for p in targets:
        if os.path.exists(p):
            with open(p, "w", encoding="utf-8") as f:
                f.write("")

    if clear_type in ["insta", "ref", "all"]:
        for stale in [
            os.path.join(paths["audio"], "insta_bgm.mp3"),
            os.path.join(paths["ref"], "ref_sample.mp4"),
            os.path.join(paths["alt_ref"], "ref_sample.mp4"),
            os.path.join(paths["ref"], ".last_url")
        ]:
            if os.path.exists(stale):
                try:
                    os.remove(stale)
                except Exception:
                    pass
    return jsonify({"status": "success", "message": f"Cleared links ({clear_type}).", "session_id": session_id})

@app.route("/api/upload/<category>", methods=["POST"])
def upload_file(category):
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded in form data 'file'"}), 400

    uploaded = request.files['file']
    filename = uploaded.filename
    if not filename:
        return jsonify({"error": "Empty filename"}), 400

    clean_filename = os.path.basename(filename)

    if category == "raw":
        dest = os.path.join(paths["raw"], clean_filename)
        uploaded.save(dest)
        return jsonify({"status": "success", "filename": clean_filename, "path": "Raw video/" + clean_filename, "session_id": session_id})

    elif category == "voice":
        for old_v in glob.glob(os.path.join(paths["audio"], "my_voice.*")):
            try:
                os.remove(old_v)
            except Exception:
                pass
        for stale in ["voiceover.mp3", "subs.json"]:
            sp = os.path.join(paths["audio"], stale)
            if os.path.exists(sp):
                try:
                    os.remove(sp)
                except Exception:
                    pass

        ext = os.path.splitext(clean_filename)[1].lower() or ".webm"
        raw_dest = os.path.join(paths["audio"], "my_voice_raw" + ext)
        mp3_dest = os.path.join(paths["audio"], "my_voice.mp3")
        uploaded.save(raw_dest)

        final_name = "my_voice.mp3"
        conv = subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", raw_dest, "-vn", "-ac", "2", "-ar", "44100",
            "-c:a", "libmp3lame", "-b:a", "192k", mp3_dest
        ], capture_output=True, timeout=30)
        if conv.returncode == 0 and os.path.exists(mp3_dest) and os.path.getsize(mp3_dest) > 200:
            try:
                os.remove(raw_dest)
            except Exception:
                pass
        else:
            fallback_dest = os.path.join(paths["audio"], "my_voice" + ext)
            shutil.move(raw_dest, fallback_dest)
            final_name = os.path.basename(fallback_dest)

        return jsonify({"status": "success", "filename": final_name, "path": "audio/" + final_name, "session_id": session_id})

    elif category == "bgm":
        dest = os.path.join(paths["audio"], "bgm.mp3")
        uploaded.save(dest)
        # Clear stale social/IG link & extracted cache so uploaded MP3 takes precedence cleanly
        for stale in [
            os.path.join(paths["audio"], "insta_link.txt"),
            os.path.join(paths["audio"], "insta_bgm.mp3"),
            os.path.join(paths["ref"], ".last_url"),
        ]:
            if os.path.exists(stale):
                try:
                    if stale.endswith(".txt"):
                        with open(stale, "w", encoding="utf-8") as sf: sf.write("")
                    else:
                        os.remove(stale)
                except Exception: pass
        return jsonify({"status": "success", "filename": "bgm.mp3", "path": "audio/bgm.mp3", "session_id": session_id})

    elif category == "reference":
        dest = os.path.join(paths["ref"], "ref_sample.mp4")
        uploaded.save(dest)
        try:
            shutil.copy2(dest, os.path.join(paths["alt_ref"], "ref_sample.mp4"))
        except Exception:
            pass
        insta_mp3 = os.path.join(paths["audio"], "insta_bgm.mp3")
        aud_ok = False
        try:
            r = subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", dest, "-vn", "-ac", "2", "-ar", "44100",
                "-c:a", "libmp3lame", "-b:a", "192k", insta_mp3
            ], capture_output=True, timeout=30)
            aud_ok = r.returncode == 0 and os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500
        except Exception:
            pass
        style_info = {}
        try:
            from build_video import analyze_reference_reel_style, apply_reference_text_style
            style_info = analyze_reference_reel_style(dest, max_cuts=8)
            txt_style = style_info.get("text_style") or {}
            if txt_style.get("has_text"):
                cfg = apply_reference_text_style(load_edit_config(ws_dir), txt_style)
                save_edit_config(ws_dir, cfg)
        except Exception:
            pass
        return jsonify({
            "status": "success",
            "filename": "ref_sample.mp4",
            "path": "References/ref_sample.mp4",
            "song_extracted": aud_ok,
            "audio_file": "insta_bgm.mp3" if aud_ok else "",
            "style": style_info,
            "session_id": session_id
        })

    return jsonify({"error": "Invalid upload category"}), 400


@app.route("/api/fetch-insta", methods=["POST"])
def fetch_insta_link():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    query = (data.get("query") or "").strip()

    insta_links_path = os.path.join(paths["audio"], "insta_link.txt")
    ref_links_path = os.path.join(paths["ref"], "style_link.txt")
    alt_ref_links_path = os.path.join(paths["alt_ref"], "style_link.txt")

    if not url and not query and os.path.exists(insta_links_path):
        url = open(insta_links_path, "r", encoding="utf-8", errors="ignore").read().strip()

    target = f"ytsearch1:{query} audio" if query else url
    if not target or (not query and not target.startswith("http") and not target.startswith("ytsearch")):
        return jsonify({"status": "error", "error": "Please paste a valid HTTP/HTTPS link or enter a song name."}), 400

    if url and url.startswith("http"):
        for p in [insta_links_path, ref_links_path, alt_ref_links_path]:
            try:
                with open(p, "w", encoding="utf-8") as f:
                    f.write(url + "\n")
            except Exception:
                pass
    elif query:
        # Clear stale social links so extracted song search track isn't overwritten by old failed URL
        for p in [insta_links_path, ref_links_path, alt_ref_links_path]:
            if os.path.exists(p):
                try:
                    with open(p, "w", encoding="utf-8") as f:
                        f.write("")
                except Exception:
                    pass

    ref_vid = os.path.join(paths["ref"], "ref_sample.mp4")
    insta_mp3 = os.path.join(paths["audio"], "insta_bgm.mp3")

    try:
        from build_video import download_instagram_reel, analyze_reference_reel_style, apply_reference_text_style
        vid_ok, aud_ok, err = download_instagram_reel(target, ref_vid, out_audio_path=insta_mp3, base_dir=ws_dir)
        style_info = {}
        if vid_ok and os.path.exists(ref_vid):
            try:
                shutil.copy2(ref_vid, os.path.join(paths["alt_ref"], "ref_sample.mp4"))
            except Exception:
                pass
            style_info = analyze_reference_reel_style(ref_vid, max_cuts=8)
            txt_style = style_info.get("text_style") or {}
            if txt_style.get("has_text"):
                cfg = apply_reference_text_style(load_edit_config(ws_dir), txt_style)
                save_edit_config(ws_dir, cfg)

        if not vid_ok and not aud_ok:
            return jsonify({
                "status": "error",
                "vid_ok": False,
                "aud_ok": False,
                "error": f"Song ya link abhi fetch nahi ho paya ({err or 'private/blocked'}). Kripya apni Music file upload karein ya Built-in Music chunein.",
                "session_id": session_id
            }), 422

        return jsonify({
            "status": "success",
            "vid_ok": vid_ok,
            "aud_ok": aud_ok,
            "audio_file": "insta_bgm.mp3" if aud_ok else "",
            "style": style_info,
            "session_id": session_id
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e), "session_id": session_id}), 500

@app.route("/api/files", methods=["GET"])
def list_files():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)

    def get_dir_files(folder, relative_name, allowed_exts=None, ignore_names=None):
        res = []
        ignore_set = {n.lower() for n in (ignore_names or [])}
        if os.path.exists(folder):
            for f in os.listdir(folder):
                full_path = os.path.join(folder, f)
                if not os.path.isfile(full_path):
                    continue
                low = f.lower()
                if low in ignore_set:
                    continue
                if allowed_exts and not low.endswith(allowed_exts):
                    continue
                st = os.stat(full_path)
                res.append({
                    "name": f,
                    "relative": f"{relative_name}/{f}",
                    "size": st.st_size,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
                })
        return res

    video_exts = (".mp4", ".mov", ".mkv", ".webm", ".avi")
    audio_exts = (".mp3", ".wav", ".m4a", ".aac", ".ogg")
    internal_audio = {"raw_ai.mp3", "voiceover.mp3", "rhythm_beat.mp3"}

    return jsonify({
        "session_id": session_id,
        "raw_video": get_dir_files(paths["raw"], "Raw video", allowed_exts=video_exts),
        "audio": get_dir_files(paths["audio"], "audio", allowed_exts=audio_exts, ignore_names=internal_audio),
        "references": get_dir_files(paths["ref"], "References", allowed_exts=video_exts),
        "export": get_dir_files(paths["export"], "Export", allowed_exts=video_exts),
        "videos": get_dir_files(paths["videos"], "videos", allowed_exts=video_exts)
    })

@app.route("/api/files/<folder_key>/<filename>", methods=["DELETE"])
def delete_file(folder_key, filename):
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)

    folder_map = {
        "raw": paths["raw"],
        "raw video": paths["raw"],
        "raw_video": paths["raw"],
        "audio": paths["audio"],
        "references": paths["ref"],
        "refrences": paths["alt_ref"],
        "videos": paths["videos"],
        "export": paths["export"]
    }
    target_folder = folder_map.get(folder_key.lower())
    if not target_folder:
        return jsonify({"error": "Invalid folder"}), 400

    safe_name = os.path.basename(filename)
    target_path = os.path.join(target_folder, safe_name)

    if os.path.exists(target_path):
        os.remove(target_path)
        return jsonify({"status": "success", "message": f"Deleted {safe_name}", "session_id": session_id})
    return jsonify({"error": "File not found"}), 404

@app.route("/api/metadata", methods=["GET", "POST"])
def handle_metadata():
    session_id, ws_dir = get_session_info()
    meta_path = os.path.join(ws_dir, "metadata.json")

    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        existing = {
            "title": "",
            "description": "",
            "tags": [],
            "categoryId": "22",
            "privacyStatus": "public",
            "script": "",
            "prompts": []
        }
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    existing.update(loaded)
            except Exception:
                pass
        existing.update(data)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
        return jsonify({"status": "success", "message": "metadata.json updated", "session_id": session_id})

    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return jsonify(json.load(f))
        except Exception as e:
            return jsonify({"error": f"Error reading metadata.json: {str(e)}"}), 500
    return jsonify({
        "title": "",
        "description": "",
        "tags": [],
        "categoryId": "22",
        "privacyStatus": "public",
        "script": "",
        "prompts": []
    })

@app.route("/api/execute/<engine>", methods=["POST"])
def execute_engine(engine):
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)

    engine_map = {
        "auto_pilot": ("YT Shorts Auto-Pilot", "auto_pilot.py"),
        "vlog_pro": ("Pro Self-Vlog Editor", "vlog_pro.py"),
        "insta_reel": ("Insta Reel Style Matcher", "insta_reel.py"),
        "build_video": ("Video Builder", "build_video.py"),
        "upload_youtube": ("YouTube Uploader", "upload_youtube.py")
    }

    if engine not in engine_map:
        return jsonify({"error": f"Unknown engine: {engine}"}), 400

    payload = request.get_json(silent=True) or {}
    cfg_quality = load_edit_config(ws_dir).get("quality", "auto")
    quality = (payload.get("quality") or cfg_quality).strip().lower()
    if quality not in ["auto", "720p", "1080p", "4k"]:
        quality = "auto"

    # If uploading to YouTube, prepare selected video in session export directory
    if engine == "upload_youtube":
        selected_vid = payload.get("video")
        if selected_vid:
            src_vid = os.path.join(paths["export"], os.path.basename(selected_vid))
            dest_vid = os.path.join(paths["export"], "final_video.mp4")
            if os.path.exists(src_vid) and src_vid != dest_vid:
                shutil.copy2(src_vid, dest_vid)

        # Update metadata if fields provided
        if any(k in payload for k in ["title", "description", "tags", "privacyStatus", "categoryId"]):
            current_meta = {}
            if os.path.exists(paths["meta"]):
                try:
                    with open(paths["meta"], "r", encoding="utf-8") as f:
                        current_meta = json.load(f)
                except Exception:
                    pass
            for k in ["title", "description", "tags", "privacyStatus", "categoryId"]:
                if k in payload:
                    current_meta[k] = payload[k]
            with open(paths["meta"], "w", encoding="utf-8") as f:
                json.dump(current_meta, f, ensure_ascii=False, indent=2)

    name, script = engine_map[engine]
    success, msg = queue_manager.submit_job(
        session_id=session_id,
        ws_dir=ws_dir,
        engine_name=name,
        script_name=script,
        quality=quality
    )

    if not success:
        return jsonify({"error": msg, "session_id": session_id}), 409

    return jsonify({
        "status": "queued",
        "engine": name,
        "script": script,
        "message": msg,
        "session_id": session_id
    })

@app.route("/api/stop", methods=["POST"])
def stop_engine():
    session_id, _ = get_session_info()
    success, msg = queue_manager.stop_job(session_id)
    return jsonify({"status": "stopped" if success else "error", "message": msg, "session_id": session_id})

@app.route("/api/status", methods=["GET"])
def engine_status():
    session_id, _ = get_session_info()
    info = queue_manager.get_status(session_id)
    info["session_id"] = session_id
    return jsonify(info)

@app.route("/api/stream-logs", methods=["GET"])
def stream_logs():
    session_id, _ = get_session_info()
    q = queue_manager.subscribe(session_id)

    def generate_events():
        try:
            status_data = queue_manager.get_status(session_id)
            init_payload = json.dumps({
                "type": "status",
                "session_id": session_id,
                "status": status_data["status"],
                "is_running": status_data["is_running"],
                "current_engine": status_data["current_engine"],
                "queue_position": status_data["queue_position"],
                "active_workers": status_data["active_workers"]
            })
            yield f"data: {init_payload}\n\n"

            while True:
                try:
                    data = q.get(timeout=3.0)
                    yield f"data: {json.dumps(data)}\n\n"
                except queue.Empty:
                    yield f": ping {time.time()}\n\n"
        except GeneratorExit:
            queue_manager.unsubscribe(session_id, q)

    return Response(generate_events(), mimetype="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no"
    })

@app.route("/api/exports", methods=["GET"])
def list_exports():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    export_dir = paths["export"]

    expected_files = ["final_video.mp4", "pro_self_video.mp4", "insta_reel.mp4", "final_reel.mp4"]
    all_exports = []
    seen = set()

    for name in expected_files:
        full_path = os.path.join(export_dir, name)
        if os.path.exists(full_path):
            st = os.stat(full_path)
            seen.add(name)
            all_exports.append({
                "name": name,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                "exists": True
            })
        else:
            all_exports.append({
                "name": name,
                "size_mb": 0,
                "mtime": "-",
                "exists": False
            })

    if os.path.exists(export_dir):
        for f in os.listdir(export_dir):
            if f.lower().endswith(".mp4") and f not in seen:
                full_path = os.path.join(export_dir, f)
                st = os.stat(full_path)
                all_exports.append({
                    "name": f,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                    "exists": True
                })

    return jsonify({"exports": all_exports, "session_id": session_id})

@app.route("/api/video/<filename>", methods=["GET"])
def stream_video(filename):
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    clean_name = os.path.basename(filename)
    file_path = os.path.join(paths["export"], clean_name)
    return send_file_partial(file_path)

@app.route("/api/audio/<filename>", methods=["GET"])
def stream_audio(filename):
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    clean_name = os.path.basename(filename)
    file_path = os.path.join(paths["audio"], clean_name)
    if os.path.exists(file_path) and os.path.isfile(file_path):
        ext = os.path.splitext(clean_name)[1].lower()
        mime_map = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".webm": "audio/webm", ".aac": "audio/aac"}
        resp = send_file(file_path, mimetype=mime_map.get(ext, "audio/mpeg"))
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return resp
    return jsonify({"error": "Audio file not found"}), 404

@app.route("/api/download/<filename>", methods=["GET"])
def download_export(filename):
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    clean_name = os.path.basename(filename)
    file_path = os.path.join(paths["export"], clean_name)

    if not os.path.exists(file_path) and clean_name == "final_video.mp4":
        for fallback_name in ["pro_self_video.mp4", "insta_reel.mp4", "final_reel.mp4"]:
            cand = os.path.join(paths["export"], fallback_name)
            if os.path.exists(cand) and os.path.getsize(cand) > 0:
                file_path = cand
                clean_name = fallback_name
                break

    if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
        resp = send_file(file_path, mimetype="video/mp4", as_attachment=True, download_name=clean_name)
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return resp
    return jsonify({"error": "Rendered video file not found. Please generate a video first."}), 404

# --- NLE Timeline & Reference Video Streaming Endpoints ---
@app.route("/api/reference/video", methods=["GET"])
def stream_reference_video():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    ref_vid = os.path.join(paths["ref"], "ref_sample.mp4")
    if not os.path.exists(ref_vid):
        alt_vid = os.path.join(paths["alt_ref"], "ref_sample.mp4")
        if os.path.exists(alt_vid):
            ref_vid = alt_vid
    if os.path.exists(ref_vid):
        return send_file_partial(ref_vid)
    return jsonify({"error": "No reference video uploaded"}), 404

@app.route("/api/timeline", methods=["GET"])
def get_timeline():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    
    # Check clips in Raw video / videos
    video_clips = []
    raw_files = [f for f in os.listdir(paths["raw"]) if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))] if os.path.exists(paths["raw"]) else []
    if not raw_files and os.path.exists(paths["videos"]):
        raw_files = [f for f in os.listdir(paths["videos"]) if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))]
    
    start_cur = 0.0
    for idx, f in enumerate(raw_files):
        dur = 3.5
        video_clips.append({
            "name": f,
            "start": round(start_cur, 2),
            "end": round(start_cur + dur, 2),
            "duration": dur,
            "type": "video"
        })
        start_cur += dur

    # Check Voice audio
    voice_track = []
    audio_files = os.listdir(paths["audio"]) if os.path.exists(paths["audio"]) else []
    my_voice = next((f for f in audio_files if f.startswith("my_voice.") or f == "voiceover.mp3" or f == "raw_ai.mp3"), None)
    total_timeline_dur = max(start_cur, 20.0)
    if my_voice:
        voice_track.append({
            "name": my_voice,
            "start": 0.0,
            "end": total_timeline_dur,
            "duration": total_timeline_dur,
            "type": "voice"
        })

    # Check BGM
    bgm_track = []
    bgm_file = next((f for f in audio_files if f.startswith("bgm.") or f.startswith("insta_bgm.")), None)
    if bgm_file:
        bgm_track.append({
            "name": bgm_file,
            "start": 0.0,
            "end": total_timeline_dur,
            "duration": total_timeline_dur,
            "type": "bgm"
        })
    else:
        bgm_track.append({
            "name": "Auto Tension Bed",
            "start": 0.0,
            "end": total_timeline_dur,
            "duration": total_timeline_dur,
            "type": "bgm"
        })

    # Check Captions (from subs.json)
    captions_track = []
    subs_path = os.path.join(paths["audio"], "subs.json")
    if os.path.exists(subs_path):
        try:
            with open(subs_path, "r", encoding="utf-8") as f:
                subs = json.load(f)
                for s in subs:
                    captions_track.append({
                        "text": s.get("text", ""),
                        "start": round(s.get("start", 0), 2),
                        "end": round(s.get("end", 0), 2),
                        "type": "caption"
                    })
        except Exception:
            pass

    # Hook banner
    meta_path = paths["meta"]
    title_text = "HOOK BANNER"
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                title_text = meta.get("title", "HOOK BANNER")
        except Exception:
            pass

    return jsonify({
        "status": "success",
        "session_id": session_id,
        "total_duration": total_timeline_dur,
        "tracks": {
            "v2_captions": {
                "label": "V2: Captions & Hook",
                "color": "#f59e0b",
                "hook": { "text": title_text, "start": 0.0, "end": min(total_timeline_dur, 4.0) },
                "items": captions_track
            },
            "v1_video": {
                "label": "V1: Video Clips",
                "color": "#38bdf8",
                "items": video_clips
            },
            "a1_voice": {
                "label": "A1: Master Voice",
                "color": "#10b981",
                "items": voice_track
            },
            "a2_bgm": {
                "label": "A2: Ducked BGM + SFX",
                "color": "#a855f7",
                "items": bgm_track
            }
        }
    })

# --- Video Feedback & AI Director Chat ---
FEEDBACK_LOG_PATH = os.path.join(BASE_DIR, "user_feedback.json")

@app.route("/api/edit-config", methods=["GET", "POST"])
def handle_edit_config():
    session_id, ws_dir = get_session_info()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        cfg = load_edit_config(ws_dir)
        for k in DEFAULT_EDIT_CONFIG:
            if k in data:
                cfg[k] = data[k]
        save_edit_config(ws_dir, cfg)
        return jsonify({"status": "success", "edit_config": cfg, "session_id": session_id})
    return jsonify({"status": "success", "edit_config": load_edit_config(ws_dir), "session_id": session_id})

@app.route("/api/edit-config/reset", methods=["POST"])
def reset_edit_config():
    session_id, ws_dir = get_session_info()
    cfg = save_edit_config(ws_dir, dict(DEFAULT_EDIT_CONFIG))
    return jsonify({"status": "success", "edit_config": cfg, "session_id": session_id})

@app.route("/api/chat/message", methods=["POST"])
def post_chat_message():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    data = request.get_json(silent=True) or {}
    user_text = (data.get("message") or "").strip()
    active_vid = (data.get("video") or "").strip()
    category = data.get("category", "command")

    if not user_text:
        return jsonify({"error": "Message is empty"}), 400

    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    bot_reply, changes, updated_cfg, meta_updated, trigger_render = apply_chat_command(
        user_text, ws_dir, paths["meta"]
    )

    new_entry = {
        "id": f"msg_{int(time.time()*1000)}",
        "session_id": session_id,
        "video": active_vid,
        "category": category,
        "user_message": user_text,
        "assistant_reply": bot_reply,
        "applied_changes": changes,
        "timestamp": now_str
    }

    # Save to session feedback
    sess_fb_path = os.path.join(ws_dir, "feedback.json")
    sess_history = []
    if os.path.exists(sess_fb_path):
        try:
            with open(sess_fb_path, "r", encoding="utf-8") as f:
                sess_history = json.load(f)
        except Exception:
            sess_history = []
    sess_history.append(new_entry)
    with open(sess_fb_path, "w", encoding="utf-8") as f:
        json.dump(sess_history, f, ensure_ascii=False, indent=2)

    # Append to global feedback store
    try:
        global_history = []
        if os.path.exists(FEEDBACK_LOG_PATH):
            with open(FEEDBACK_LOG_PATH, "r", encoding="utf-8") as f:
                global_history = json.load(f)
        global_history.append(new_entry)
        with open(FEEDBACK_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(global_history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error logging global feedback: {e}")

    return jsonify({
        "status": "success",
        "entry": new_entry,
        "applied_changes": changes,
        "edit_config": updated_cfg,
        "meta_updated": meta_updated,
        "trigger_render": trigger_render,
        "session_id": session_id
    })

@app.route("/api/chat/messages", methods=["GET"])
def get_chat_messages():
    session_id, ws_dir = get_session_info()
    sess_fb_path = os.path.join(ws_dir, "feedback.json")
    if os.path.exists(sess_fb_path):
        try:
            with open(sess_fb_path, "r", encoding="utf-8") as f:
                return jsonify({"messages": json.load(f), "session_id": session_id})
        except Exception:
            pass
    return jsonify({"messages": [], "session_id": session_id})


# --- Pro Studio Endpoints: Captions Editor, Timeline Trim/Order, Presets, BGM Library, AI Script, Thumbnail ---
@app.route("/api/captions", methods=["GET", "POST"])
def manage_captions():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    subs_path = os.path.join(paths["audio"], "subs.json")
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        subs = data.get("captions")
        if not isinstance(subs, list):
            return jsonify({"error": "Invalid captions array"}), 400
        cleaned = []
        for s in subs:
            txt = str(s.get("text") or "").strip()
            if not txt:
                continue
            st = max(0.0, float(s.get("start", 0.0)))
            en = max(st + 0.15, float(s.get("end", st + 0.8)))
            cleaned.append({"text": txt, "start": round(st, 3), "end": round(en, 3)})
        with open(subs_path, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, ensure_ascii=False, indent=2)
        return jsonify({"status": "success", "captions": cleaned, "count": len(cleaned), "session_id": session_id})

    subs = []
    if os.path.exists(subs_path):
        try:
            subs = json.load(open(subs_path, "r", encoding="utf-8"))
        except Exception:
            subs = []
    return jsonify({"status": "success", "captions": subs, "session_id": session_id})


@app.route("/api/timeline/config", methods=["GET", "POST"])
def manage_timeline_config():
    session_id, ws_dir = get_session_info()
    ov_path = os.path.join(ws_dir, "timeline_overrides.json")
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        payload = {
            "order": list(data.get("order") or []),
            "trims": dict(data.get("trims") or {}),
            "disabled": list(data.get("disabled") or []),
        }
        with open(ov_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return jsonify({"status": "success", "timeline_config": payload, "session_id": session_id})

    if os.path.exists(ov_path):
        try:
            return jsonify({"status": "success", "timeline_config": json.load(open(ov_path, "r", encoding="utf-8")), "session_id": session_id})
        except Exception:
            pass
    return jsonify({"status": "success", "timeline_config": {"order": [], "trims": {}, "disabled": []}, "session_id": session_id})


@app.route("/api/presets", methods=["GET"])
def list_pro_presets():
    items = [{"id": k, "label": v["label"], "desc": v["desc"], "config": v["config"]} for k, v in PRO_PRESETS.items()]
    return jsonify({"status": "success", "presets": items})


@app.route("/api/presets/apply", methods=["POST"])
def apply_preset_endpoint():
    session_id, ws_dir = get_session_info()
    data = request.get_json(silent=True) or {}
    pid = (data.get("preset") or "").strip().lower()
    cfg = apply_pro_preset(ws_dir, pid)
    if not cfg:
        return jsonify({"error": f"Unknown preset: {pid}"}), 400
    return jsonify({"status": "success", "preset": pid, "edit_config": cfg, "session_id": session_id})


@app.route("/api/bgm-library", methods=["GET"])
def get_bgm_library():
    from audio_master import BUILTIN_BGM_LIBRARY
    return jsonify({"status": "success", "tracks": BUILTIN_BGM_LIBRARY})


@app.route("/api/bgm-library/apply", methods=["POST"])
def apply_builtin_bgm():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    data = request.get_json(silent=True) or {}
    track_id = (data.get("track_id") or "cinematic_tension").strip().lower()
    dur = min(40.0, max(10.0, float(data.get("duration", 24.0) or 24.0)))
    try:
        from audio_master import generate_builtin_bgm, BUILTIN_BGM_LIBRARY
        valid_ids = {t["id"] for t in BUILTIN_BGM_LIBRARY}
        if track_id not in valid_ids:
            return jsonify({"error": f"Unknown track: {track_id}"}), 400
        out_bgm = os.path.join(paths["audio"], "bgm.mp3")
        generate_builtin_bgm(track_id, out_bgm, dur=dur)
        # Clear stale IG link cache so chosen built-in track isn't blocked or overwritten on export
        for stale in [
            os.path.join(paths["audio"], "insta_link.txt"),
            os.path.join(paths["audio"], "insta_bgm.mp3"),
            os.path.join(paths["ref"], ".last_url"),
        ]:
            if os.path.exists(stale):
                try:
                    if stale.endswith(".txt"):
                        with open(stale, "w", encoding="utf-8") as sf: sf.write("")
                    else:
                        os.remove(stale)
                except Exception: pass
        return jsonify({"status": "success", "filename": "bgm.mp3", "track_id": track_id, "session_id": session_id})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/ai/generate-script", methods=["POST"])
def ai_generate_script():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    data = request.get_json(silent=True) or {}
    topic = (data.get("topic") or "").strip()
    lang = (data.get("lang") or "hinglish").strip().lower()
    fetch_broll = bool(data.get("fetch_broll", False))
    if not topic:
        return jsonify({"error": "Please enter a video topic first!"}), 400

    gen = generate_topic_script(topic, lang=lang)
    meta = {}
    if os.path.exists(paths["meta"]):
        try:
            meta = json.load(open(paths["meta"], "r", encoding="utf-8"))
        except Exception:
            meta = {}
    meta["title"] = gen["title"]
    meta["script"] = gen["script"]
    meta["tags"] = gen["tags"]
    meta["prompts"] = gen["prompts"]
    with open(paths["meta"], "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    broll_count = 0
    if fetch_broll:
        try:
            from auto_pilot import fetch_wikimedia_video
            for idx, q in enumerate(gen["prompts"][:2], 1):
                vb = fetch_wikimedia_video(q)
                if vb:
                    out_p = os.path.join(paths["raw"], f"stock_{idx:02d}_{int(time.time())}.mp4")
                    with open(out_p, "wb") as bf:
                        bf.write(vb)
                    broll_count += 1
        except Exception:
            pass

    return jsonify({
        "status": "success",
        "title": gen["title"],
        "script": gen["script"],
        "tags": gen["tags"],
        "prompts": gen["prompts"],
        "broll_fetched": broll_count,
        "session_id": session_id
    })


@app.route("/api/ai/auto-analyze", methods=["POST"])
def ai_auto_analyze_clips():
    """
    Pro Editor AI Director endpoint: inspects uploaded clips' motion, face ratio,
    lighting & orientation and recommends + optionally applies the optimal Pro Edit Plan.
    """
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    data = request.get_json(silent=True) or {}
    apply_cfg = bool(data.get("apply", True))

    vids = sorted([
        f for f in glob.glob(os.path.join(paths["raw"], "*.*"))
        if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".avi"))
    ])
    if not vids:
        vids = sorted(glob.glob(os.path.join(paths["videos"], "*.mp4")))
    if not vids:
        return jsonify({"status": "error", "error": "Pehle kam se kam ek video clip upload karein."}), 400

    meta = {}
    if os.path.exists(paths["meta"]):
        try:
            meta = json.load(open(paths["meta"], "r", encoding="utf-8"))
        except Exception:
            meta = {}
    has_voice = bool(glob.glob(os.path.join(paths["audio"], "my_voice.*")))

    try:
        from build_video import analyze_video_type_and_plan
        plan = analyze_video_type_and_plan(vids, has_voice=has_voice, meta=meta)
        cfg = load_edit_config(ws_dir)
        auto_bgm_applied = ""
        if apply_cfg:
            for k, v in (plan.get("recommended") or {}).items():
                if k in cfg:
                    cfg[k] = v
            cfg["preset"] = "custom"
            save_edit_config(ws_dir, cfg)
            has_any_bgm = (
                os.path.exists(os.path.join(paths["audio"], "insta_bgm.mp3"))
                or os.path.exists(os.path.join(paths["audio"], "bgm.mp3"))
            )
            mood_id = (plan.get("recommended") or {}).get("bgm_preset")
            if not has_any_bgm and mood_id:
                from audio_master import generate_builtin_bgm
                generate_builtin_bgm(mood_id, os.path.join(paths["audio"], "bgm.mp3"), dur=24.0)
                auto_bgm_applied = mood_id
        return jsonify({
            "status": "success",
            "plan": plan,
            "edit_config": cfg,
            "auto_bgm_applied": auto_bgm_applied,
            "session_id": session_id
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/thumbnail/extract", methods=["POST"])
def extract_video_thumbnail():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    data = request.get_json(silent=True) or {}
    vid_name = os.path.basename(data.get("video") or "final_video.mp4")
    vid_path = os.path.join(paths["export"], vid_name)
    if not os.path.exists(vid_path):
        for cand in ["final_video.mp4", "pro_self_video.mp4", "insta_reel.mp4"]:
            p = os.path.join(paths["export"], cand)
            if os.path.exists(p):
                vid_path = p
                break
    if not os.path.exists(vid_path):
        return jsonify({"error": "No rendered video found. Generate a video first!"}), 404

    thumb_path = os.path.join(paths["export"], "thumbnail.png")
    try:
        from build_video import extract_best_thumbnail
        info = extract_best_thumbnail(vid_path, thumb_path)
        return jsonify({
            "status": "success",
            "timestamp": info["timestamp"],
            "score": info["score"],
            "url": f"/api/thumbnail/image?session_id={session_id}&t={int(time.time())}",
            "session_id": session_id
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/thumbnail/image", methods=["GET"])
def get_video_thumbnail():
    session_id, ws_dir = get_session_info()
    paths = get_workspace_paths(ws_dir)
    thumb_path = os.path.join(paths["export"], "thumbnail.png")
    if os.path.exists(thumb_path):
        as_dl = request.args.get("download") == "1"
        resp = send_file(thumb_path, mimetype="image/png", as_attachment=as_dl, download_name="cover_thumbnail.png")
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return resp
    return jsonify({"error": "Thumbnail not generated yet."}), 404

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    host = "0.0.0.0"
    print(f"🎬 Video Studio Backend Multi-User Cloud SaaS ready on http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
