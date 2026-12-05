import os
import sys
import json
import time
import shutil

# Import Flask app and queue manager directly for unit testing
from server import app, queue_manager, WORKSPACES_ROOT

client = app.test_client()

def test_session_isolation():
    print("--- 1. Testing Session Isolation ---")
    session_alice = "sess_alice_test"
    session_bob = "sess_bob_test"

    # Alice saves links
    res_a = client.post("/api/links", 
        headers={"X-Session-ID": session_alice},
        json={"yt_links": "https://youtube.com/watch?v=alice_clip"}
    )
    assert res_a.status_code == 200, f"Alice links save failed: {res_a.data}"

    # Bob saves links
    res_b = client.post("/api/links", 
        headers={"X-Session-ID": session_bob},
        json={"yt_links": "https://youtube.com/watch?v=bob_clip"}
    )
    assert res_b.status_code == 200, f"Bob links save failed: {res_b.data}"

    # Alice reads links
    get_a = client.get("/api/links", headers={"X-Session-ID": session_alice})
    data_a = json.loads(get_a.data)
    print(f"Alice Links: {data_a.get('yt_links')}")
    assert "alice_clip" in data_a.get("yt_links", ""), "Alice links missing alice_clip!"
    assert "bob_clip" not in data_a.get("yt_links", ""), "Isolation leak: Bob's clip found in Alice's session!"

    # Bob reads links
    get_b = client.get("/api/links", headers={"X-Session-ID": session_bob})
    data_b = json.loads(get_b.data)
    print(f"Bob Links: {data_b.get('yt_links')}")
    assert "bob_clip" in data_b.get("yt_links", ""), "Bob links missing bob_clip!"
    assert "alice_clip" not in data_b.get("yt_links", ""), "Isolation leak: Alice's clip found in Bob's session!"

    print("✅ Session links isolation verified!")

def test_metadata_isolation():
    print("\n--- 2. Testing Metadata Isolation ---")
    session_alice = "sess_alice_test"
    session_bob = "sess_bob_test"

    client.post("/api/metadata", 
        headers={"X-Session-ID": session_alice},
        json={"title": "Alice Video Title", "script": "Script by Alice"}
    )

    client.post("/api/metadata", 
        headers={"X-Session-ID": session_bob},
        json={"title": "Bob Video Title", "script": "Script by Bob"}
    )

    meta_a = json.loads(client.get("/api/metadata", headers={"X-Session-ID": session_alice}).data)
    meta_b = json.loads(client.get("/api/metadata", headers={"X-Session-ID": session_bob}).data)

    print(f"Alice Title: {meta_a.get('title')}")
    print(f"Bob Title: {meta_b.get('title')}")

    assert meta_a.get("title") == "Alice Video Title"
    assert meta_b.get("title") == "Bob Video Title"
    print("✅ Metadata isolation verified!")

def test_anonymous_auto_session_isolation():
    print("\n--- 2b. Testing Anonymous Auto-Minted Session Isolation ---")
    c1 = app.test_client()
    c2 = app.test_client()
    r1 = json.loads(c1.get("/api/session/init?session_id=").data)
    r2 = json.loads(c2.get("/api/session/init?session_id=default").data)
    sid1 = r1.get("session_id", "")
    sid2 = r2.get("session_id", "")
    assert sid1.startswith("u_") and sid2.startswith("u_"), f"Expected u_ isolated IDs, got {sid1}, {sid2}"
    assert sid1 != sid2, f"Two anonymous users collided onto same session_id: {sid1}"
    # Verify default/blank request inside c1 uses cookie workspace cleanly without leaking to c2
    c1.post("/api/metadata", json={"title": "CookieUser1"})
    c2.post("/api/metadata", json={"title": "CookieUser2"})
    m1 = json.loads(c1.get("/api/metadata").data)
    m2 = json.loads(c2.get("/api/metadata").data)
    assert m1.get("title") == "CookieUser1" and m2.get("title") == "CookieUser2", f"Cookie isolation leaked: {m1} vs {m2}"
    for s in (sid1, sid2):
        p = os.path.join(WORKSPACES_ROOT, s)
        if os.path.exists(p):
            shutil.rmtree(p, ignore_errors=True)
    print(f"✅ Anonymous multi-user cookie isolation verified ({sid1} vs {sid2})!")

def test_workspace_disk_structure():
    print("\n--- 3. Testing Workspace Folders on Disk ---")
    alice_dir = os.path.join(WORKSPACES_ROOT, "sess_alice_test")
    bob_dir = os.path.join(WORKSPACES_ROOT, "sess_bob_test")

    assert os.path.exists(alice_dir), "Alice workspace folder was not created!"
    assert os.path.exists(bob_dir), "Bob workspace folder was not created!"

    for sub in ["Raw video", "References", "audio", "Export"]:
        assert os.path.exists(os.path.join(alice_dir, sub)), f"Subfolder {sub} missing in Alice workspace"
        assert os.path.exists(os.path.join(bob_dir, sub)), f"Subfolder {sub} missing in Bob workspace"

    print("✅ Workspace directories and subfolders verified on disk!")

def test_queue_and_status():
    print("\n--- 4. Testing Multi-Session Queue Status ---")
    session_alice = "sess_alice_test"
    st = json.loads(client.get("/api/status", headers={"X-Session-ID": session_alice}).data)
    print(f"Alice status: {st}")
    assert st["status"] in ["idle", "queued", "running", "done"]
    assert st["active_workers"] >= 0
    assert st["max_workers"] >= 3
    print("✅ Queue status verified!")

def test_index_serving():
    print("\n--- 5. Testing index.html Rendering ---")
    res = client.get("/")
    assert res.status_code == 200
    html = res.data.decode("utf-8")
    assert "Edits" in html or "VIDEO AUTOMATION" in html
    assert "Start a new video" in html or "Choose Platform & Automation Mode" in html
    assert "CURRENT_SESSION" in html
    assert "switchMediaTab" in html
    print("✅ index.html serves cleanly with modern studio UI!")


def test_playstore_pwa_cors_and_security():
    print("\n--- 6. Testing Play Store PWA/TWA, CORS & Security Lockdown ---")
    for path in ["/manifest.json", "/sw.js", "/icon-192.png", "/icon-512.png", "/.well-known/assetlinks.json", "/health"]:
        r = client.get(path)
        assert r.status_code == 200, f"Play Store asset {path} returned {r.status_code}"
    man = json.loads(client.get("/manifest.json").data)
    assert any(ic.get("sizes") == "512x512" and ic.get("type") == "image/png" for ic in man.get("icons", []))

    # CORS preflight for Capacitor / TWA / Mobile clients
    opt = client.open("/api/metadata", method="OPTIONS", headers={"Origin": "https://localhost"})
    assert opt.status_code == 204
    assert opt.headers.get("Access-Control-Allow-Origin") == "https://localhost"
    assert "X-Session-ID" in opt.headers.get("Access-Control-Allow-Headers", "")

    # Secret / cross-workspace static leak prevention
    for blocked in [
        "/client_secrets.json", "/pexels_key.txt", "/user_feedback.json",
        "/server.py", "/metadata.json", "/workspaces/sess_alice_test/metadata.json",
        "/api/video/../../server.py"
    ]:
        rb = client.get(blocked)
        assert rb.status_code == 404, f"SECURITY LEAK: {blocked} returned {rb.status_code}!"

    # Direct request without any session token MUST auto-mint isolated workspace, NEVER BASE_DIR
    c_no_tok = app.test_client()
    r_m = c_no_tok.post("/api/metadata", json={"title": "ZeroLeakCheck"})
    assert r_m.status_code == 200
    minted_sid = json.loads(r_m.data).get("session_id", "")
    assert minted_sid.startswith("u_") and minted_sid != "default", f"Expected auto-minted u_ sid, got {minted_sid}"
    p = os.path.join(WORKSPACES_ROOT, minted_sid)
    if os.path.exists(p):
        shutil.rmtree(p, ignore_errors=True)
    print("✅ Play Store PWA/TWA, CORS & Secret Security Lockdown verified!")


def test_concurrent_two_user_renders_zero_mix():
    print("\n--- 7. Testing Concurrent Real Multi-User Video Renders (Zero Mix) ---")
    import subprocess, tempfile
    from io import BytesIO
    ca = app.test_client()
    cb = app.test_client()

    sa = json.loads(ca.get("/api/session/init").data)["session_id"]
    sb = json.loads(cb.get("/api/session/init").data)["session_id"]
    assert sa != sb and sa.startswith("u_") and sb.startswith("u_")

    tmp = tempfile.mkdtemp(prefix="concur_test_")
    try:
        va = os.path.join(tmp, "user_a_red.mp4")
        vb = os.path.join(tmp, "user_b_blue.mp4")
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=360x640:r=15:d=3", "-c:v", "libx264", "-preset", "ultrafast", va], check=True)
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=blue:s=360x640:r=15:d=3", "-c:v", "libx264", "-preset", "ultrafast", vb], check=True)

        with open(va, "rb") as f:
            assert ca.post("/api/upload/raw", data={"file": (BytesIO(f.read()), "clip_user_a.mp4")}, content_type="multipart/form-data").status_code == 200
        with open(vb, "rb") as f:
            assert cb.post("/api/upload/raw", data={"file": (BytesIO(f.read()), "clip_user_b.mp4")}, content_type="multipart/form-data").status_code == 200

        ca.post("/api/bgm-library/apply", json={"track_id": "phonk_drift"})
        cb.post("/api/bgm-library/apply", json={"track_id": "lofi_chill"})
        ca.post("/api/metadata", json={"title": "USER_A_ONLY_HOOK"})
        cb.post("/api/metadata", json={"title": "USER_B_ONLY_HOOK"})

        ra = ca.post("/api/execute/auto_pilot", json={"quality": "720p"})
        rb = cb.post("/api/execute/auto_pilot", json={"quality": "720p"})
        assert ra.status_code == 200 and rb.status_code == 200, f"Concurrent submit failed: {ra.data} / {rb.data}"

        deadline = time.time() + 120
        sta = stb = {}
        while time.time() < deadline:
            sta = json.loads(ca.get("/api/status").data)
            stb = json.loads(cb.get("/api/status").data)
            if not sta["is_running"] and not stb["is_running"]:
                break
            time.sleep(0.6)
        assert sta.get("status") == "done", f"User A render failed: {sta}"
        assert stb.get("status") == "done", f"User B render failed: {stb}"

        # Assert complete isolation of files, metadata, exports, and rendered MP4 bytes
        fa = [x["name"] for x in json.loads(ca.get("/api/files").data)["raw_video"]]
        fb = [x["name"] for x in json.loads(cb.get("/api/files").data)["raw_video"]]
        assert fa == ["clip_user_a.mp4"] and fb == ["clip_user_b.mp4"], f"File leak: {fa} vs {fb}"

        ma = json.loads(ca.get("/api/metadata").data)
        mb = json.loads(cb.get("/api/metadata").data)
        assert ma["title"] == "USER_A_ONLY_HOOK" and mb["title"] == "USER_B_ONLY_HOOK"

        vid_a = ca.get("/api/video/final_video.mp4")
        vid_b = cb.get("/api/video/final_video.mp4")
        assert vid_a.status_code == 200 and vid_b.status_code == 200
        bytes_a = vid_a.data
        bytes_b = vid_b.data
        assert len(bytes_a) > 5000 and len(bytes_b) > 5000
        assert bytes_a != bytes_b, "User A and User B got identical video bytes!"

        # Test /api/session/reset gives brand new clean session even with existing cookie
        sa_new = json.loads(ca.post("/api/session/reset").data)["session_id"]
        assert sa_new != sa and sa_new.startswith("u_")
        fa_new = json.loads(ca.get("/api/files").data)["raw_video"]
        assert fa_new == [], f"Reset session was not clean: {fa_new}"
        shutil.rmtree(os.path.join(WORKSPACES_ROOT, sa_new), ignore_errors=True)
        print(f"✅ Concurrent renders 100% isolated ({sa}: {len(bytes_a)}B vs {sb}: {len(bytes_b)}B)!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        for s in (sa, sb):
            shutil.rmtree(os.path.join(WORKSPACES_ROOT, s), ignore_errors=True)


if __name__ == "__main__":
    try:
        test_session_isolation()
        test_metadata_isolation()
        test_anonymous_auto_session_isolation()
        test_workspace_disk_structure()
        test_queue_and_status()
        test_index_serving()
        test_playstore_pwa_cors_and_security()
        test_concurrent_two_user_renders_zero_mix()
        print("\n🎉 ALL MULTI-USER, CONCURRENCY & PLAY STORE CHECKS PASSED! 100% ISOLATION CONFIRMED!")
    finally:
        # Clean up test workspaces
        for tid in ["sess_alice_test", "sess_bob_test"]:
            p = os.path.join(WORKSPACES_ROOT, tid)
            if os.path.exists(p):
                shutil.rmtree(p, ignore_errors=True)
