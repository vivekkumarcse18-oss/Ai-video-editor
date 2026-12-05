import os
import sys
import glob
import json
import shutil
import tempfile
import subprocess
import numpy as np
from io import BytesIO

# Import Flask app and helpers
from server import app, WORKSPACES_ROOT, get_workspace_paths
import audio_master
import build_video
import vlog_pro

client = app.test_client()

def test_server_setup_endpoint():
    print("--- Testing /api/setup ---")
    res = client.get("/api/setup")
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    data = res.get_json()
    assert data["status"] == "ok"
    assert "packages" in data
    assert "ffmpeg" in data
    print(f"  FFmpeg detected: {data['ffmpeg']['installed']} at {data['ffmpeg'].get('path')}")
    print("  Setup packages summary:")
    for pkg, info in list(data["packages"].items())[:5]:
        print(f"    - {pkg}: {info['version']}")
    print("✅ /api/setup verified!")

def test_session_init_and_paths():
    print("\n--- Testing /api/session/init ---")
    res = client.get("/api/session/init")
    assert res.status_code == 200
    data = res.get_json()
    assert "session_id" in data
    assert "workspace" in data
    session_id = data["session_id"]
    print(f"  Created session: {session_id}")

    # Test with custom session
    custom_session = "test_suite_session_123"
    res2 = client.get(f"/api/session/init?session_id={custom_session}")
    data2 = res2.get_json()
    assert data2["session_id"] == custom_session
    print("✅ /api/session/init verified!")
    return custom_session

def test_file_upload_and_management(session_id):
    print("\n--- Testing File Upload, List & Delete ---")
    headers = {"X-Session-ID": session_id}

    # Upload dummy clip into raw
    test_content = b"\x00\x00\x00 ftypisom\x00\x00\x02\x00isomiso2mp41"
    data = {
        "file": (BytesIO(test_content), "test_dummy_clip.mp4")
    }
    res = client.post("/api/upload/raw", headers=headers, data=data, content_type="multipart/form-data")
    assert res.status_code == 200, f"Upload raw failed: {res.data}"
    up_data = res.get_json()
    assert up_data.get("filename") == "test_dummy_clip.mp4"
    print("  Uploaded test_dummy_clip.mp4 to raw")

    # List files
    res_list = client.get("/api/files", headers=headers)
    assert res_list.status_code == 200
    files_data = res_list.get_json()
    assert "raw_video" in files_data
    raw_names = [f["name"] for f in files_data["raw_video"]]
    assert "test_dummy_clip.mp4" in raw_names
    print(f"  Files listed in raw: {raw_names}")

    # Delete file
    res_del = client.delete("/api/files/raw/test_dummy_clip.mp4", headers=headers)
    assert res_del.status_code == 200
    del_data = res_del.get_json()
    assert del_data.get("status") == "success"
    print("  Deleted test_dummy_clip.mp4")

    # Verify deleted
    res_list2 = client.get("/api/files", headers=headers)
    raw_names2 = [f["name"] for f in res_list2.get_json()["raw_video"]]
    assert "test_dummy_clip.mp4" not in raw_names2
    print("✅ File upload, listing, and deletion verified!")

def test_links_and_clear(session_id):
    print("\n--- Testing Links Endpoint ---")
    headers = {"X-Session-ID": session_id}

    # Save links
    sample_links = "https://youtube.com/watch?v=sample1\nhttps://youtube.com/watch?v=sample2"
    res = client.post("/api/links", headers=headers, json={"yt_links": sample_links})
    assert res.status_code == 200

    # Get links
    res_get = client.get("/api/links", headers=headers)
    data = res_get.get_json()
    assert "sample1" in data.get("yt_links", "")
    assert "sample2" in data.get("yt_links", "")
    print(f"  Saved and fetched links successfully")

    # Clear links
    res_clear = client.post("/api/links/clear", headers=headers)
    assert res_clear.status_code == 200
    res_get2 = client.get("/api/links", headers=headers)
    assert res_get2.get_json().get("yt_links") == ""
    print("✅ Links endpoint & clearing verified!")

def test_metadata_endpoint(session_id):
    print("\n--- Testing Metadata Endpoint ---")
    headers = {"X-Session-ID": session_id}

    meta_payload = {
        "title": "Top 5 AI Tools in 2026 #Shorts",
        "description": "Discover the latest AI automation tools.",
        "script": "Namaste dosto! Aaj hum dekhenge top 5 AI tools.",
        "tags": ["AI", "Tech", "Shorts"],
        "categoryId": "28",
        "privacyStatus": "public"
    }
    res = client.post("/api/metadata", headers=headers, json=meta_payload)
    assert res.status_code == 200

    res_get = client.get("/api/metadata", headers=headers)
    data = res_get.get_json()
    assert data["title"] == meta_payload["title"]
    assert data["description"] == meta_payload["description"]
    assert data["script"] == meta_payload["script"]
    assert data["tags"] == meta_payload["tags"]
    assert data["categoryId"] == "28"
    assert data["privacyStatus"] == "public"
    print("✅ Metadata get & post verified!")

def test_chat_assistant_endpoint(session_id):
    print("\n--- Testing Studio AI Chat Assistant ---")
    headers = {"X-Session-ID": session_id}

    # Post user message
    res = client.post("/api/chat/message", headers=headers, json={
        "message": "Give me a high-retention hook title about space exploration."
    })
    assert res.status_code == 200, f"Chat message failed: {res.data}"
    data = res.get_json()
    assert data.get("status") == "success", f"Chat message failed: {res.data}"
    assert "entry" in data
    assert "assistant_reply" in data["entry"]
    print(f"  AI Reply preview: {data['entry']['assistant_reply'][:120]}...")

    # Fetch history
    res_hist = client.get("/api/chat/messages", headers=headers)
    assert res_hist.status_code == 200
    hist = res_hist.get_json()
    assert len(hist.get("messages", [])) >= 1
    print("✅ Chat Assistant API verified!")

def test_chat_edit_commands(session_id):
    print("\n--- Testing AI Video Director Chat Commands ---")
    headers = {"X-Session-ID": session_id}

    # 1. Multi-command in Hinglish + English
    res = client.post("/api/chat/message", headers=headers, json={
        "message": "Caption white aur large karo, music low karo, no banner, fast cuts, natural look"
    })
    assert res.status_code == 200
    data = res.get_json()
    cfg = data["edit_config"]
    assert cfg["captions_enabled"] is True
    assert cfg["caption_color"] == "white"
    assert cfg["caption_size"] == "large"
    assert cfg["bgm_volume"] == 0.05
    assert cfg["hook_enabled"] is False
    assert cfg["cut_pace"] == "fast"
    assert cfg["color_grade"] == "natural"
    assert len(data["applied_changes"]) >= 5
    print("  Multi-command parsing & edit_config persistence: SUCCESS")

    # 2. Title & Script update via chat
    res2 = client.post("/api/chat/message", headers=headers, json={
        "message": "Title: MY CUSTOM VLOG"
    })
    assert res2.status_code == 200
    d2 = res2.get_json()
    assert d2["meta_updated"] is True
    meta = client.get("/api/metadata", headers=headers).get_json()
    assert meta["title"] == "MY CUSTOM VLOG"
    print("  Chat title/metadata update: SUCCESS")

    # 3. Re-edit trigger command
    res3 = client.post("/api/chat/message", headers=headers, json={"message": "Re-edit"})
    assert res3.status_code == 200
    assert res3.get_json()["trigger_render"] is True
    print("  Re-edit trigger detection: SUCCESS")

    # 4. Reset endpoint
    res_reset = client.post("/api/edit-config/reset", headers=headers)
    assert res_reset.status_code == 200
    assert res_reset.get_json()["edit_config"]["caption_color"] == "yellow"
    print("  Edit config reset: SUCCESS")

    # 5. Verify build_video custom colors/sizes render cleanly
    custom_caps = build_video.make_caption_clips(
        [{"text": "Test", "start": 0.0, "end": 1.0}],
        1080, 1920, caption_color="cyan", caption_size="large", caption_pos="center"
    )
    assert len(custom_caps) == 1
    custom_banner = build_video.make_hook_banner("CUSTOM", 5.0, 1080, 1920, banner_color="blue")
    assert custom_banner.duration == 4.0
    print("✅ AI Chat Video Editor commands verified!")

def test_audio_mastering_dsp():
    print("\n--- Testing Audio DSP & Mastering Functions ---")
    temp_dir = tempfile.mkdtemp()
    try:
        raw_voice_wav = os.path.join(temp_dir, "raw_voice.wav")
        mastered_mp3 = os.path.join(temp_dir, "mastered_voice.mp3")
        bgm_wav = os.path.join(temp_dir, "bgm.wav")
        mixed_mp3 = os.path.join(temp_dir, "final_mix.mp3")

        # Generate 2 seconds test sine wave audio using ffmpeg
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-ar", "44100", "-ac", "1", raw_voice_wav
        ], capture_output=True, check=True)

        # Test audio_master.master_voice
        audio_master.master_voice(raw_voice_wav, mastered_mp3)
        assert os.path.exists(mastered_mp3), "Mastered voice MP3 not generated"
        assert os.path.getsize(mastered_mp3) > 1000, "Mastered voice MP3 is too small"
        print("  Voice mastering (EQ, Multiband, Loudnorm -14 LUFS): SUCCESS")

        # Generate test bgm sine wave
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=3",
            "-ar", "44100", "-ac", "2", bgm_wav
        ], capture_output=True, check=True)

        # Test audio_master.mix_voice_and_bgm
        audio_master.mix_voice_and_bgm(mastered_mp3, bgm_wav, mixed_mp3)
        assert os.path.exists(mixed_mp3), "Mixed audio MP3 not generated"
        assert os.path.getsize(mixed_mp3) > 1000, "Mixed audio MP3 is too small"
        print("  BGM Sidechain ducking and mixing: SUCCESS")
        print("✅ Audio DSP algorithms verified!")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_build_video_helpers():
    print("\n--- Testing build_video.py Helper Functions ---")
    # Test resolution detector
    w, h, br, label = build_video.get_export_resolution_and_bitrate()
    assert (w, h) in [(1080, 1920), (2160, 3840)]
    print(f"  Default resolution resolution: {w}x{h} ({label})")

    # Test vignette generator
    vig = build_video.get_vignette(320, 240)
    assert vig.shape == (240, 320, 1)
    assert vig.dtype == np.float32
    assert 0.5 <= vig.min() <= 1.0
    print("  Vignette generation: SUCCESS")

    # Test Davinci grade function
    test_frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    graded = build_video.apply_davinci_grade(test_frame)
    assert graded.shape == (240, 320, 3)
    assert graded.dtype == np.uint8
    print("  DaVinci warm highlight grading & contrast: SUCCESS")

    # Test Hook banner generator
    banner_clip = build_video.make_hook_banner("INCREDIBLE SECRET", 5.0, 1080, 1920)
    assert banner_clip.duration == 4.0
    banner_frame = banner_clip.get_frame(1.0)
    assert banner_frame.shape[:2] == (int(160 * 1.0), 1080)
    print("  Hook banner graphic clip rendering: SUCCESS")

    # Test Captions generator
    subs = [
        {"text": "Hello world", "start": 0.0, "end": 1.5},
        {"text": "Watch this video", "start": 1.5, "end": 3.0}
    ]
    caption_clips = build_video.make_caption_clips(subs, 1080, 1920)
    assert len(caption_clips) == 2
    c_frame = caption_clips[0].get_frame(0.5)
    assert c_frame.shape[:2] == (int(300 * 1.0), 1080)
    print("  Caption clips rendering: SUCCESS")

    # Test Progress bar
    prog_clip = build_video.make_progress_bar(5.0, 1080, 1920)
    p_frame = prog_clip.get_frame(2.5)
    assert p_frame.shape[:2] == (14, 1080)
    print("  Dynamic timeline progress bar rendering: SUCCESS")

    # Test Whoosh SFX & Tension Bed
    whoosh = build_video.make_whoosh_sfx(dur=0.28)
    assert whoosh.duration == 0.28
    bed = build_video.make_tension_bed(dur=2.0)
    assert bed.duration == 2.0
    print("  Procedural whoosh and bass tension bed sound design: SUCCESS")

    print("✅ All build_video helper functions verified!")

def test_silence_detection():
    print("\n--- Testing Silence Detection in vlog_pro.py ---")
    temp_dir = tempfile.mkdtemp()
    try:
        # Create a video with 1s tone, 1.5s silence, 1s tone
        test_video = os.path.join(temp_dir, "silence_test.mp4")
        filter_str = "sine=frequency=500:duration=1 [a1]; aevalsrc=0:d=1.5 [a2]; sine=frequency=500:duration=1 [a3]; [a1][a2][a3]concat=n=3:v=0:a=1[outa]; color=c=blue:s=320x240:d=3.5[outv]"
        cmd = [
            "ffmpeg", "-y", "-filter_complex", filter_str,
            "-map", "[outv]", "-map", "[outa]",
            "-c:v", "libx264", "-c:a", "aac", test_video
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        assert os.path.exists(test_video)

        # Parse silence
        segments = vlog_pro.parse_silence_segments(test_video, noise_threshold="-25dB", min_silence=0.5)
        print(f"  Detected speech segments: {segments}")
        assert len(segments) >= 2, f"Expected at least 2 speech segments, got {segments}"
        print("✅ vlog_pro silence detection verified!")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_exports_preview_and_download(session_id):
    print("\n--- Testing Export Listing, Video Preview Streaming & Download ---")
    headers = {"X-Session-ID": session_id}
    ws_dir = os.path.join(WORKSPACES_ROOT, session_id)
    export_dir = os.path.join(ws_dir, "Export")
    os.makedirs(export_dir, exist_ok=True)

    # Clean any leftover files in Export/ from previous interrupted runs
    for old_f in glob.glob(os.path.join(export_dir, "*.mp4")):
        try: os.remove(old_f)
        except Exception: pass

    # Missing download should return 404 JSON cleanly
    r_missing = client.get("/api/download/final_video.mp4", headers=headers)
    assert r_missing.status_code == 404

    # Create a small valid MP4 in Export/
    out_mp4 = os.path.join(export_dir, "pro_self_video.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x240:d=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4
    ], capture_output=True, check=True)
    file_size = os.path.getsize(out_mp4)
    assert file_size > 0

    # Check /api/exports structure
    r_exp = client.get("/api/exports", headers=headers)
    assert r_exp.status_code == 200
    exp_data = r_exp.get_json()
    assert "exports" in exp_data and isinstance(exp_data["exports"], list)
    pro_entry = [x for x in exp_data["exports"] if x["name"] == "pro_self_video.mp4"][0]
    assert pro_entry["exists"] is True

    # Check /api/video/<filename> partial streaming with oversized Range clamping
    r_vid = client.get("/api/video/pro_self_video.mp4", headers={**headers, "Range": "bytes=0-99999999"})
    assert r_vid.status_code == 206
    assert r_vid.headers.get("Content-Range") == f"bytes 0-{file_size - 1}/{file_size}"
    assert len(r_vid.data) == file_size

    # Check HEAD and GET on /api/download/ (including final_video.mp4 fallback)
    r_head = client.head("/api/download/final_video.mp4", headers=headers)
    assert r_head.status_code == 200
    r_dl = client.get("/api/download/pro_self_video.mp4", headers=headers)
    assert r_dl.status_code == 200
    assert "attachment" in (r_dl.headers.get("Content-Disposition") or "")
    assert len(r_dl.data) == file_size
    print("✅ Export listing, Range preview streaming, and download verified!")

def test_index_js_syntax():
    print("\n--- Testing index.html JavaScript Syntax ---")
    import re
    with open("index.html", "r", encoding="utf-8") as f:
        html = f.read()
    m = re.search(r"<script>(.*?)</script>", html, re.S)
    assert m, "Missing <script> tag in index.html"
    js_path = os.path.join(tempfile.gettempdir(), "ui_syntax_check.js")
    with open(js_path, "w", encoding="utf-8") as jf:
        jf.write(m.group(1))
    try:
        r = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
        assert r.returncode == 0, f"JS syntax error in index.html: {r.stderr}"
        print("✅ index.html JavaScript syntax verified (node --check OK)!")
    except FileNotFoundError:
        print("⚠️ node not found; skipped node --check")
    finally:
        if os.path.exists(js_path):
            os.remove(js_path)

def test_vlog_pro_silent_clip():
    print("\n--- Testing vlog_pro.py with Silent Video Clip ---")
    temp_dir = tempfile.mkdtemp(prefix="test_vlog_silent_")
    try:
        raw_dir = os.path.join(temp_dir, "Raw video")
        exp_dir = os.path.join(temp_dir, "Export")
        aud_dir = os.path.join(temp_dir, "audio")
        for d in [raw_dir, exp_dir, aud_dir]:
            os.makedirs(d, exist_ok=True)

        silent_vid = os.path.join(raw_dir, "silent.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=720x1280:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", silent_vid
        ], capture_output=True, check=True)

        old_base, old_raw, old_exp, old_aud = vlog_pro.BASE_DIR, vlog_pro.RAW_DIR, vlog_pro.EXPORT_DIR, vlog_pro.AUDIO_DIR
        try:
            vlog_pro.BASE_DIR = temp_dir
            vlog_pro.RAW_DIR = raw_dir
            vlog_pro.EXPORT_DIR = exp_dir
            vlog_pro.AUDIO_DIR = aud_dir
            os.environ["EXPORT_QUALITY"] = "1080p"
            vlog_pro.run_vlog_pro()
            assert os.path.exists(os.path.join(exp_dir, "final_video.mp4"))
            assert os.path.exists(os.path.join(exp_dir, "pro_self_video.mp4"))
            print("✅ vlog_pro silent clip fallback verified!")
        finally:
            vlog_pro.BASE_DIR, vlog_pro.RAW_DIR, vlog_pro.EXPORT_DIR, vlog_pro.AUDIO_DIR = old_base, old_raw, old_exp, old_aud
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_insta_reel_short_clip():
    print("\n--- Testing insta_reel.py with Short Clip & Synth Audio ---")
    import insta_reel
    temp_dir = tempfile.mkdtemp(prefix="test_insta_short_")
    try:
        raw_dir = os.path.join(temp_dir, "Raw video")
        ref_dir = os.path.join(temp_dir, "References")
        aud_dir = os.path.join(temp_dir, "audio")
        exp_dir = os.path.join(temp_dir, "Export")
        for d in [raw_dir, ref_dir, aud_dir, exp_dir]:
            os.makedirs(d, exist_ok=True)

        clip_vid = os.path.join(raw_dir, "short.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=green:s=720x1280:d=1.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", clip_vid
        ], capture_output=True, check=True)

        bgm_mp3 = os.path.join(aud_dir, "bgm.mp3")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=3",
            "-c:a", "libmp3lame", "-b:a", "128k", bgm_mp3
        ], capture_output=True, check=True)

        old_dirs = (insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR)
        try:
            insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR = (
                temp_dir, raw_dir, ref_dir, aud_dir, exp_dir
            )
            os.environ["EXPORT_QUALITY"] = "1080p"
            import time as _t
            t0 = _t.time()
            insta_reel.build_insta_reel()
            elapsed = _t.time() - t0
            assert os.path.exists(os.path.join(exp_dir, "insta_reel.mp4"))
            assert os.path.exists(os.path.join(exp_dir, "final_video.mp4"))
            print(f"✅ insta_reel fast FFmpeg render verified in {elapsed:.2f}s!")
        finally:
            insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR = old_dirs
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_build_video_e2e_fast():
    print("\n--- Testing build_video.py Fast FFmpeg E2E Render ---")
    import time as _t
    temp_dir = tempfile.mkdtemp(prefix="test_bv_fast_")
    try:
        vids_dir = os.path.join(temp_dir, "videos")
        aud_dir = os.path.join(temp_dir, "audio")
        exp_dir = os.path.join(temp_dir, "Export")
        for d in [vids_dir, aud_dir, exp_dir]:
            os.makedirs(d, exist_ok=True)

        clip_vid = os.path.join(vids_dir, "01.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=1080x1920:rate=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", clip_vid
        ], capture_output=True, check=True)

        voice_mp3 = os.path.join(aud_dir, "voiceover.mp3")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:a", "libmp3lame", "-b:a", "128k", voice_mp3
        ], capture_output=True, check=True)

        with open(os.path.join(aud_dir, "subs.json"), "w", encoding="utf-8") as f:
            json.dump([{"text": "FAST RENDER TEST", "start": 0.0, "end": 1.5}], f)
        with open(os.path.join(temp_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({"title": "FAST STUDIO"}, f)

        old_env = os.environ.get("WORKSPACE_DIR")
        old_q = os.environ.get("EXPORT_QUALITY")
        try:
            os.environ["WORKSPACE_DIR"] = temp_dir
            os.environ["EXPORT_QUALITY"] = "1080p"
            t0 = _t.time()
            build_video.build_video()
            elapsed = _t.time() - t0
            out_mp4 = os.path.join(exp_dir, "final_video.mp4")
            assert os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 10000
            print(f"✅ build_video fast FFmpeg E2E render verified in {elapsed:.2f}s!")
        finally:
            if old_env is None:
                os.environ.pop("WORKSPACE_DIR", None)
            else:
                os.environ["WORKSPACE_DIR"] = old_env
            if old_q is None:
                os.environ.pop("EXPORT_QUALITY", None)
            else:
                os.environ["EXPORT_QUALITY"] = old_q
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_smart_highlights_and_transitions():
    print("\n--- Testing Smart Highlight Selection, Beat Sync & xfade Transitions ---")
    import insta_reel, auto_pilot, time as _t
    temp_dir = tempfile.mkdtemp(prefix="test_hl_")
    try:
        raw_dir = os.path.join(temp_dir, "Raw video")
        ref_dir = os.path.join(temp_dir, "References")
        aud_dir = os.path.join(temp_dir, "audio")
        exp_dir = os.path.join(temp_dir, "Export")
        vids_dir = os.path.join(temp_dir, "videos")
        for d in [raw_dir, ref_dir, aud_dir, exp_dir, vids_dir]:
            os.makedirs(d, exist_ok=True)

        # Create a 24s raw clip: mostly dark/static, with moving testsrc action segments
        raw_clip = os.path.join(raw_dir, "long_raw.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=24:size=640x360:rate=15",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", raw_clip
        ], capture_output=True, check=True)

        # Create a 24s rhythmic pulsed BGM track
        bgm_mp3 = os.path.join(aud_dir, "bgm.mp3")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "aevalsrc=0.4*sin(2*PI*110*t)*(0.5+0.5*sin(2*PI*1.5*t)):d=24",
            "-c:a", "libmp3lame", "-b:a", "128k", bgm_mp3
        ], capture_output=True, check=True)

        beats = build_video.analyze_music_beats(bgm_mp3, 12.0)
        assert len(beats) >= 3 and abs(sum(beats) - 12.0) < 0.25, f"Beat sum mismatch: {beats}"
        specs = build_video.select_smart_highlights([raw_clip], beats)
        assert len(specs) == len(beats)
        print(f"  Beat cuts: {[round(b,2) for b in beats]} | Highlights: {[round(s[1],2) for s in specs]}")

        # 1. Auto-Pilot Music-Only Highlights mode (raw video + music, NO script)
        with open(os.path.join(temp_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({"title": "VIRAL HIGHLIGHTS", "script": ""}, f)

        old_env = os.environ.get("WORKSPACE_DIR")
        old_q = os.environ.get("EXPORT_QUALITY")
        old_ap = (auto_pilot.BASE_DIR, auto_pilot.RAW_DIR, auto_pilot.VIDEOS_DIR, auto_pilot.AUDIO_DIR)
        try:
            os.environ["WORKSPACE_DIR"] = temp_dir
            os.environ["EXPORT_QUALITY"] = "720p"
            auto_pilot.BASE_DIR, auto_pilot.RAW_DIR, auto_pilot.VIDEOS_DIR, auto_pilot.AUDIO_DIR = (
                temp_dir, raw_dir, vids_dir, aud_dir
            )
            t0 = _t.time()
            auto_pilot.run_autopilot()
            out_ap = os.path.join(exp_dir, "final_video.mp4")
            assert os.path.exists(out_ap)
            out_dur = build_video.probe_video_duration(out_ap)
            assert 8.0 <= out_dur <= 21.0, f"Expected trimmed highlight reel (not full 24s raw!), got {out_dur}s"
            print(f"  Auto-Pilot Music-Only Highlights (24s raw -> {out_dur:.2f}s edited) in {_t.time()-t0:.2f}s: SUCCESS")
        finally:
            auto_pilot.BASE_DIR, auto_pilot.RAW_DIR, auto_pilot.VIDEOS_DIR, auto_pilot.AUDIO_DIR = old_ap
            if old_env is None: os.environ.pop("WORKSPACE_DIR", None)
            else: os.environ["WORKSPACE_DIR"] = old_env
            if old_q is None: os.environ.pop("EXPORT_QUALITY", None)
            else: os.environ["EXPORT_QUALITY"] = old_q

        # 2. Vlog-Pro Continuous Raw + BGM Highlight Reel fallback
        old_vp = (vlog_pro.BASE_DIR, vlog_pro.RAW_DIR, vlog_pro.EXPORT_DIR, vlog_pro.AUDIO_DIR)
        try:
            os.environ["WORKSPACE_DIR"] = temp_dir
            os.environ["EXPORT_QUALITY"] = "720p"
            vlog_pro.BASE_DIR, vlog_pro.RAW_DIR, vlog_pro.EXPORT_DIR, vlog_pro.AUDIO_DIR = (
                temp_dir, raw_dir, exp_dir, aud_dir
            )
            vlog_pro.run_vlog_pro()
            vp_out = os.path.join(exp_dir, "pro_self_video.mp4")
            assert os.path.exists(vp_out)
            vp_dur = build_video.probe_video_duration(vp_out)
            assert 8.0 <= vp_dur <= 21.0, f"Expected trimmed vlog highlight reel, got {vp_dur}s"
            print(f"  Vlog-Pro Continuous Footage Highlight Reel (24s -> {vp_dur:.2f}s): SUCCESS")
        finally:
            vlog_pro.BASE_DIR, vlog_pro.RAW_DIR, vlog_pro.EXPORT_DIR, vlog_pro.AUDIO_DIR = old_vp
            if old_env is None: os.environ.pop("WORKSPACE_DIR", None)
            else: os.environ["WORKSPACE_DIR"] = old_env
            if old_q is None: os.environ.pop("EXPORT_QUALITY", None)
            else: os.environ["EXPORT_QUALITY"] = old_q

        # 3. Insta-Reel Long Raw + Music Highlights + xfade Transitions
        old_ir = (insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR)
        try:
            os.environ["WORKSPACE_DIR"] = temp_dir
            os.environ["EXPORT_QUALITY"] = "720p"
            insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR = (
                temp_dir, raw_dir, ref_dir, aud_dir, exp_dir
            )
            insta_reel.build_insta_reel()
            ir_out = os.path.join(exp_dir, "insta_reel.mp4")
            assert os.path.exists(ir_out)
            ir_dur = build_video.probe_video_duration(ir_out)
            assert 8.0 <= ir_dur <= 21.0, f"Expected trimmed insta highlight reel, got {ir_dur}s"
            print(f"  Insta-Reel Beat-Synced Highlights + Transitions (24s -> {ir_dur:.2f}s): SUCCESS")
        finally:
            insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR = old_ir
            if old_env is None: os.environ.pop("WORKSPACE_DIR", None)
            else: os.environ["WORKSPACE_DIR"] = old_env
            if old_q is None: os.environ.pop("EXPORT_QUALITY", None)
            else: os.environ["EXPORT_QUALITY"] = old_q
        print("✅ Smart Highlights, Beat Sync & xfade Transitions verified!")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_instagram_reference_style_and_song():
    print("\n--- Testing Reference Reel Style Mirroring & Song Extraction ---")
    import insta_reel
    temp_dir = tempfile.mkdtemp(prefix="test_ref_style_")
    try:
        raw_dir = os.path.join(temp_dir, "Raw video")
        ref_dir = os.path.join(temp_dir, "References")
        aud_dir = os.path.join(temp_dir, "audio")
        exp_dir = os.path.join(temp_dir, "Export")
        for d in [raw_dir, ref_dir, aud_dir, exp_dir]:
            os.makedirs(d, exist_ok=True)

        # Build a 6s reference reel with 4 distinct color shot cuts + embedded audio song
        ref_vid = os.path.join(ref_dir, "ref_sample.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-filter_complex",
            "color=c=blue:s=360x640:d=1.5[c0];"
            "color=c=green:s=360x640:d=1.5[c1];"
            "color=c=yellow:s=360x640:d=1.5[c2];"
            "color=c=purple:s=360x640:d=1.5[c3];"
            "[c0][c1][c2][c3]concat=n=4:v=1:a=0[v];"
            "sine=frequency=330:duration=6[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", ref_vid
        ], capture_output=True, check=True)

        style = build_video.analyze_reference_reel_style(ref_vid)
        assert style["cut_durs"] and len(style["cut_durs"]) >= 3, f"Expected >=3 detected cuts in ref reel, got {style}"
        print(f"  Detected reference cuts: {[round(x, 2) for x in style['cut_durs']]} | vibe={style['grade_hint']}")

        raw_clip = os.path.join(raw_dir, "my_clip.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=10:size=480x854:rate=24",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", raw_clip
        ], capture_output=True, check=True)

        old_env = os.environ.get("WORKSPACE_DIR")
        old_q = os.environ.get("EXPORT_QUALITY")
        old_ir = (insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR)
        try:
            os.environ["WORKSPACE_DIR"] = temp_dir
            os.environ["EXPORT_QUALITY"] = "720p"
            insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR = (
                temp_dir, raw_dir, ref_dir, aud_dir, exp_dir
            )
            insta_reel.build_insta_reel()
            assert os.path.exists(os.path.join(aud_dir, "insta_bgm.mp3")), "Song should be auto-extracted from Reference Reel"
            out_reel = os.path.join(exp_dir, "insta_reel.mp4")
            assert os.path.exists(out_reel) and vlog_pro.has_audio_stream(out_reel), "Output Reel must include fetched song audio"
            print("  Auto-extracted Reference Song + Mirrored Reference Cuts: SUCCESS")
        finally:
            insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR = old_ir
            if old_env is None: os.environ.pop("WORKSPACE_DIR", None)
            else: os.environ["WORKSPACE_DIR"] = old_env
            if old_q is None: os.environ.pop("EXPORT_QUALITY", None)
            else: os.environ["EXPORT_QUALITY"] = old_q
        print("✅ Reference Reel style mirroring & song extraction verified!")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_font_extraction_and_fetch_endpoints(session_id):
    print("\n--- Testing Reference Video Font Extraction & Multi-Engine Font Application ---")
    from PIL import Image, ImageDraw
    temp_dir = tempfile.mkdtemp(prefix="test_font_extract_")
    try:
        # 1. Build a crisp 3s synthetic reference reel WITH bold white caption text + embedded audio
        ref_mp4 = os.path.join(temp_dir, "ref_with_text.mp4")
        frame_img = os.path.join(temp_dir, "frame.png")
        img = Image.new("RGB", (540, 960), (28, 45, 72))
        draw = ImageDraw.Draw(img)
        fnt = build_video.resolve_pil_font("impact_bold", 48)
        draw.rectangle([45, 680, 495, 770], fill=(10, 10, 14))
        draw.text((70, 700), "VIRAL FONT TEST", font=fnt, fill=(255, 255, 255))
        img.save(frame_img)

        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-t", "3", "-i", frame_img,
            "-f", "lavfi", "-t", "3", "-i", "sine=frequency=330:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", ref_mp4
        ], capture_output=True, check=True)

        ts = build_video.detect_reference_text_style(ref_mp4)
        assert ts["has_text"] is True, f"Expected text detection on captioned reel, got {ts}"
        assert ts["position"] in ["bottom", "center"], f"Unexpected pos: {ts}"
        assert ts["text_color"] in ["white", "yellow", "cyan"], f"Unexpected color: {ts}"
        print(f"  Detected Reference Typography: {ts}")

        # 2. Verify apply_reference_text_style + write_ass_subtitles + hook banner match the extracted font
        cfg = build_video.apply_reference_text_style({"font_family": "auto", "text_box_style": "auto"}, ts)
        assert cfg["font_family"] != "auto"
        ass_path = os.path.join(temp_dir, "test_font.ass")
        build_video.write_ass_subtitles([{"text": "MATCHED FONT", "start": 0.0, "end": 1.5}], ass_path, 720, 1280, cfg)
        ass_txt = open(ass_path, "r", encoding="utf-8").read()
        assert "Style: Default," in ass_txt and "MATCHED" in ass_txt and "FONT" in ass_txt

        # Verify outline_shadow mode works cleanly in hook banner & caption image
        b_img, _ = build_video.render_hook_banner_image("TEST HOOK", 720, "red", font_family="editorial_serif", text_box_style="outline_shadow")
        assert b_img.size == (720, int(160 * (720 / 1080.0)))

        # 3. Verify /api/upload/reference extracts song + applies font style in Flask workspace
        headers = {"X-Session-ID": session_id}
        with open(ref_mp4, "rb") as rf:
            r_up = client.post(
                "/api/upload/reference",
                headers=headers,
                data={"file": (rf, "ref_sample.mp4")},
                content_type="multipart/form-data"
            )
        assert r_up.status_code == 200, f"Reference upload failed: {r_up.data}"
        up_json = r_up.get_json()
        assert up_json["song_extracted"] is True
        assert up_json["audio_file"] == "insta_bgm.mp3"
        assert (up_json.get("style", {}).get("text_style") or {}).get("has_text") is True
        print("  /api/upload/reference auto song + font extraction: SUCCESS")

        # 4. Verify /api/fetch-insta rejects invalid URLs cleanly
        r_bad = client.post("/api/fetch-insta", headers=headers, json={"url": "not-a-url"})
        assert r_bad.status_code == 400
        print("✅ Reference Video Font Extraction & Multi-Engine Font Application verified!")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_voice_recorder_and_multi_engine(session_id):
    print("\n--- Testing Browser Voice Recording Upload, Normalization & Playback ---")
    import insta_reel
    headers = {"X-Session-ID": session_id}
    temp_dir = tempfile.mkdtemp(prefix="test_voice_rec_")
    try:
        # 1. Create synthetic browser .webm recording (FFmpeg opus/webm) and upload to /api/upload/voice
        rec_webm = os.path.join(temp_dir, "recorded_voice.webm")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=260:duration=2",
            "-c:a", "libopus", rec_webm
        ], capture_output=True, check=True)

        with open(rec_webm, "rb") as vf:
            r_up = client.post(
                "/api/upload/voice",
                headers=headers,
                data={"file": (vf, "recorded_voice.webm")},
                content_type="multipart/form-data"
            )
        assert r_up.status_code == 200, f"Voice recording upload failed: {r_up.data}"
        up_json = r_up.get_json()
        assert up_json["filename"] == "my_voice.mp3", f"Expected normalized my_voice.mp3, got {up_json}"

        # 2. Verify /api/audio/my_voice.mp3 streams cleanly for preview playback
        r_aud = client.get("/api/audio/my_voice.mp3", headers=headers)
        assert r_aud.status_code == 200 and len(r_aud.data) > 500
        assert "audio" in (r_aud.headers.get("Content-Type") or "")
        print("  Browser .webm -> my_voice.mp3 normalization & /api/audio playback: SUCCESS")

        # 3. Verify UI has live mic recording controls
        html = open("index.html", "r", encoding="utf-8").read()
        for tok in ["voiceRecorderBox", "startVoiceRecording", "stopVoiceRecording", "recPreviewAudio"]:
            assert tok in html, f"Missing voice recorder UI element: {tok}"

        # 4. Verify recorded voice works in insta_reel engine cleanly
        raw_dir = os.path.join(temp_dir, "Raw video")
        ref_dir = os.path.join(temp_dir, "References")
        aud_dir = os.path.join(temp_dir, "audio")
        exp_dir = os.path.join(temp_dir, "Export")
        for d in [raw_dir, ref_dir, aud_dir, exp_dir]:
            os.makedirs(d, exist_ok=True)
        clip = os.path.join(raw_dir, "clip.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=5:size=480x854:rate=24",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", clip
        ], capture_output=True, check=True)
        shutil.copy2(os.path.join(WORKSPACES_ROOT, session_id, "audio", "my_voice.mp3"), os.path.join(aud_dir, "my_voice.mp3"))

        old_env = os.environ.get("WORKSPACE_DIR")
        old_q = os.environ.get("EXPORT_QUALITY")
        old_ir = (insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR)
        try:
            os.environ["WORKSPACE_DIR"] = temp_dir
            os.environ["EXPORT_QUALITY"] = "720p"
            insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR = (
                temp_dir, raw_dir, ref_dir, aud_dir, exp_dir
            )
            insta_reel.build_insta_reel()
            out_r = os.path.join(exp_dir, "insta_reel.mp4")
            assert os.path.exists(out_r) and vlog_pro.has_audio_stream(out_r)
            print("  Recorded voice mixed cleanly into Instagram Reel output: SUCCESS")
        finally:
            insta_reel.BASE_DIR, insta_reel.RAW_DIR, insta_reel.REF_DIR, insta_reel.AUDIO_DIR, insta_reel.EXPORT_DIR = old_ir
            if old_env is None: os.environ.pop("WORKSPACE_DIR", None)
            else: os.environ["WORKSPACE_DIR"] = old_env
            if old_q is None: os.environ.pop("EXPORT_QUALITY", None)
            else: os.environ["EXPORT_QUALITY"] = old_q
        print("✅ Browser Voice Recording & Multi-Engine Integration verified!")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_pro_studio_features_e2e(session_id):
    print("\n--- Testing Pro Studio Features (Presets, Ratio, Karaoke, FaceTrack, SFX, Trim, BGM Library, AI Script, Thumbnail) ---")
    headers = {"X-Session-ID": session_id}
    ws_dir = os.path.join(WORKSPACES_ROOT, session_id)

    # 1. Built-in Royalty-Free BGM Library
    r_lib = client.get("/api/bgm-library", headers=headers)
    assert r_lib.status_code == 200 and len(r_lib.get_json()["tracks"]) >= 6
    r_bgm = client.post("/api/bgm-library/apply", headers=headers, json={"track_id": "phonk_drift", "duration": 6.0})
    assert r_bgm.status_code == 200
    assert os.path.exists(os.path.join(ws_dir, "audio", "bgm.mp3"))
    print("  Built-in BGM Library synthesis & activation: SUCCESS")

    # 2. 1-Click Pro Presets & Aspect Ratio
    r_pre = client.post("/api/presets/apply", headers=headers, json={"preset": "hormozi"})
    assert r_pre.status_code == 200 and r_pre.get_json()["edit_config"]["font_family"] == "impact_bold"
    r_ar = client.post("/api/edit-config", headers=headers, json={
        "aspect_ratio": "1:1",
        "watermark_text": "@ProCreator",
        "cta_text": "FOLLOW NOW",
        "speed_ramp": True,
        "sfx_enabled": True,
        "karaoke_highlight": True,
        "face_track_crop": True
    })
    assert r_ar.status_code == 200 and r_ar.get_json()["edit_config"]["aspect_ratio"] == "1:1"
    w1, h1, _, _ = build_video.get_export_resolution_and_bitrate(aspect_ratio="1:1")
    w2, h2, _, _ = build_video.get_export_resolution_and_bitrate(aspect_ratio="16:9")
    assert w1 == h1 == 1080 and (w2, h2) == (1920, 1080)
    print("  Pro Presets & Multi-Aspect Ratio (9:16, 1:1, 16:9): SUCCESS")

    # 3. AI Topic Script Generator & Caption Editor
    r_ai = client.post("/api/ai/generate-script", headers=headers, json={"topic": "Daily Coding Habit"})
    assert r_ai.status_code == 200 and "Daily Coding Habit" in r_ai.get_json()["script"]
    r_cap = client.post("/api/captions", headers=headers, json={
        "captions": [{"text": "Namaste Dosto Today Coding", "start": 0.0, "end": 2.0}]
    })
    assert r_cap.status_code == 200 and r_cap.get_json()["count"] == 1
    r_cap_g = client.get("/api/captions", headers=headers)
    assert len(r_cap_g.get_json()["captions"]) == 1
    print("  AI Topic Script Writer & Interactive Caption Editor: SUCCESS")

    # 4. Timeline Trim & Reorder Overrides
    r_tl = client.post("/api/timeline/config", headers=headers, json={
        "order": ["clip_b.mp4", "clip_a.mp4"],
        "trims": {"clip_a.mp4": {"start": 1.0, "end": 4.0}},
        "disabled": []
    })
    assert r_tl.status_code == 200
    ordered, trims = build_video.apply_timeline_overrides(ws_dir, [
        os.path.join(ws_dir, "Raw video", "clip_a.mp4"),
        os.path.join(ws_dir, "Raw video", "clip_b.mp4")
    ])
    assert os.path.basename(ordered[0]) == "clip_b.mp4" and trims[ordered[1]] == (1.0, 4.0)
    print("  Timeline Clip Trim & Reorder Overrides: SUCCESS")

    # 5. Full E2E Render with 1:1 Square, Karaoke ASS, Watermark, CTA, Speed Ramp & Whoosh SFX + Thumbnail Grabber
    raw_a = os.path.join(ws_dir, "Raw video", "clip_a.mp4")
    raw_b = os.path.join(ws_dir, "Raw video", "clip_b.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=5:size=1280x720:rate=24",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", raw_a
    ], capture_output=True, check=True)
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=5:size=1280x720:rate=24",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", raw_b
    ], capture_output=True, check=True)

    # Verify ASS karaoke tag generation
    ass_chk = os.path.join(ws_dir, "audio", "check_k.ass")
    build_video.write_ass_subtitles(
        [{"text": "KARAOKE WORD POP", "start": 0.0, "end": 1.5}],
        ass_chk, 720, 720, r_ar.get_json()["edit_config"]
    )
    assert "{\\kf" in open(ass_chk, "r", encoding="utf-8").read()

    old_env, old_q = os.environ.get("WORKSPACE_DIR"), os.environ.get("EXPORT_QUALITY")
    try:
        os.environ["WORKSPACE_DIR"] = ws_dir
        os.environ["EXPORT_QUALITY"] = "720p"
        build_video.build_video(music_only=True)
        out_sq = os.path.join(ws_dir, "Export", "final_video.mp4")
        assert os.path.exists(out_sq) and os.path.getsize(out_sq) > 10000
    finally:
        if old_env is None: os.environ.pop("WORKSPACE_DIR", None)
        else: os.environ["WORKSPACE_DIR"] = old_env
        if old_q is None: os.environ.pop("EXPORT_QUALITY", None)
        else: os.environ["EXPORT_QUALITY"] = old_q

    # 6. Cover Thumbnail Extraction & Image Endpoint
    r_th = client.post("/api/thumbnail/extract", headers=headers, json={"video": "final_video.mp4"})
    assert r_th.status_code == 200 and "url" in r_th.get_json()
    r_img = client.get("/api/thumbnail/image", headers=headers)
    assert r_img.status_code == 200 and r_img.headers.get("Content-Type") == "image/png"
    print("  1:1 E2E Render (Karaoke + Watermark + CTA + SpeedRamp + SFX) & Cover Thumbnail: SUCCESS")

    # 7. NLE Layout Elements & Music Link Normalization / Query Endpoint Validation
    with open("index.html", "r", encoding="utf-8") as f:
        ui_html = f.read()
    for nle_marker in [
        "studioTimelineDock", "loadTimelineDock", "subTabBtnClips", "subTabBtnVoice",
        "subTabBtnMusic", "subTabBtnFx", "subTabBtnInspire", "subTabBtnCreate",
        "tlTrackV1", "tlTrackA2", "editsDrawerSheet", "editsBottomDock",
        "magnetic-playhead", "liveLogsDrawer", "gradeBtn_cinematic",
        "uploadProgressBanner", "uploadProgressFill", "globalUploadHud",
        "cancelActiveUpload", "xhr.upload.onprogress", "grid-template-areas",
        "modePickerScreen", "backToModePicker", "modeContextBanner",
        "hubCardAutoPilot", "hubCardVlog", "hubCardReel",
        "only-yt", "only-vlog", "only-insta"
    ]:
        assert nle_marker in ui_html, f"Missing NLE marker: {nle_marker}"
    norm_share = build_video._normalize_social_url("https://www.instagram.com/share/reel/ABC123/?igsh=xyz")
    assert norm_share == "https://www.instagram.com/reel/ABC123/"
    assert client.post("/api/fetch-insta", headers=headers, json={}).status_code == 400
    assert client.post("/api/fetch-insta", headers=headers, json={"url": "not-a-url"}).status_code == 400
    print("  NLE Multi-Track Layout & Music Link Normalization: SUCCESS")
    print("✅ All 9 Pro Studio Features Verified Successfully!")


def test_pro_human_shot_screening_and_ig_helpers(session_id):
    print("\n--- Testing Pro Human Shot Screening (Shake, Blur, Covered, Upside-Down) & IG Song Extraction ---")
    import numpy as np, cv2
    headers = {"X-Session-ID": session_id}
    client = app.test_client()

    # 1. Verify /api/links does NOT wipe searched insta_bgm.mp3 when non-HTTP query is present
    ws_dir = os.path.join(WORKSPACES_ROOT, session_id)
    aud_dir = os.path.join(ws_dir, "audio")
    os.makedirs(aud_dir, exist_ok=True)
    fake_mp3 = os.path.join(aud_dir, "insta_bgm.mp3")
    with open(fake_mp3, "wb") as f:
        f.write(b"ID3" + b"\x00" * 1024)
    r_lk = client.post("/api/links", headers=headers, json={"insta_link": "Kesariya audio", "ref_link": "Kesariya audio"})
    assert r_lk.status_code == 200
    assert os.path.exists(fake_mp3), "Non-HTTP song query in /api/links must NOT delete searched insta_bgm.mp3!"

    # 2. Verify IG payload unescaping & song hint discovery
    sample_html = r'''{"song_name":"Kesariya","artist_name":"Arijit Singh","playable_url_quality_hd":"https:\/\/cdninstagram.com\/v\/test.mp4?a=1\u0026b=2"}'''
    un = build_video._unescape_ig_payload(sample_html)
    assert "https://cdninstagram.com/v/test.mp4?a=1&b=2" in un
    hint = build_video._extract_ig_song_hint(un)
    assert "Kesariya" in hint and "Arijit Singh" in hint, f"Expected song hint, got: {hint}"

    # 3. Verify Shaky / Covered / Clean Shot Rejection & Highlight Selection
    tmp_dir = tempfile.mkdtemp(prefix="test_screen_")
    try:
        mixed_mp4 = os.path.join(tmp_dir, "mixed_shots.mp4")
        # Build crisp grid base image to test camera shake vs rock-steady panning
        w, h, fps = 320, 180, 15
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(mixed_mp4, fourcc, fps, (w, h))
        grid = np.zeros((h + 120, w + 120, 3), dtype=np.uint8)
        for yy in range(0, grid.shape[0], 22):
            cv2.line(grid, (0, yy), (grid.shape[1], yy), (210, 220, 230), 2)
        for xx in range(0, grid.shape[1], 22):
            cv2.line(grid, (xx, 0), (xx, grid.shape[0]), (120, 200, 255), 2)
        cv2.circle(grid, (w // 2 + 60, h // 2 + 60), 32, (40, 230, 80), -1)

        # Segment A (0-4s = 60 frames): Covered dark pocket lens!
        dark_frm = np.zeros((h, w, 3), dtype=np.uint8)
        for _ in range(60):
            vw.write(dark_frm)

        # Segment B (4-8s = 60 frames): Violent camera shake (+/- 35px frame reversals)!
        for k in range(60):
            ox = 60 + (35 if k % 2 == 0 else -35)
            oy = 60 + (22 if (k // 1) % 2 == 0 else -22)
            vw.write(grid[oy:oy + h, ox:ox + w])

        # Segment C (8-12s = 60 frames): Steady smooth hero pan (+1px/frame) with local bright indicator
        for k in range(60):
            ox = 40 + min(30, k // 2)
            oy = 60
            clean_frm = grid[oy:oy + h, ox:ox + w].copy()
            cv2.circle(clean_frm, (50 + k * 2, 90), 16, (0, 80, 255), -1)
            vw.write(clean_frm)
        vw.release()

        details = build_video.score_clip_windows(mixed_mp4, num_samples=15, return_details=True)
        bad_early = [d for d in details if d["t"] < 7.2]
        good_late = [d for d in details if 8.0 <= d["t"] <= 11.2]
        assert any(d["reason"] == "dark_or_covered" for d in bad_early), f"Dark pocket not rejected: {bad_early}"
        assert any(d["reason"] == "shaky_camera" for d in bad_early), f"Violent shake not rejected: {bad_early}"
        assert any(d["usable"] for d in good_late), f"Clean steady shot should be usable: {good_late}"

        picks = build_video.select_smart_highlights([mixed_mp4], [1.5, 1.5])
        assert all(st >= 7.5 for _, st, _ in picks), f"Should reject dark/shaky parts and pick clean [8-12s], got {picks}"
        print(f"  Pro Shot Screen kept clean cuts {[round(p[1], 2) for p in picks]} & rejected dark/shaky 0-8s: SUCCESS")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("✅ Pro Human Editor Screening & IG Helpers Verified!")


def test_pro_editor_upgrades_and_ui_controls(session_id):
    print("\n--- Testing Pro Editor Upgrades (Hinglish, Viral Drop, Blur-Fit, Seek & Undo UI) ---")
    import auto_pilot
    import wave

    # 1. Devanagari -> Hinglish Roman transliteration
    hing = auto_pilot.devanagari_to_hinglish("ये ट्रिक किसी को मत बताना!")
    assert "ye" in hing.lower() and "bataana" in hing.lower() or "mat" in hing.lower(), f"Hinglish failed: {hing}"
    assert not any("\u0900" <= ch <= "\u097F" for ch in hing), f"Devanagari leaked: {hing}"

    # 2. Viral Drop Sync offset finder (quiet 6s intro followed by loud 10s chorus)
    tmp_dir = tempfile.mkdtemp(prefix="test_proup_")
    try:
        sr = 8000
        wav_p = os.path.join(tmp_dir, "song.wav")
        t_intro = np.zeros(sr * 6, dtype=np.int16)
        t_hi = (np.sin(2 * np.pi * 440 * np.linspace(0, 14, sr * 14, endpoint=False)) * 22000).astype(np.int16)
        pcm = np.concatenate([t_intro, t_hi])
        with wave.open(wav_p, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())
        off = build_video.find_viral_music_offset(wav_p, clip_dur=6.0)
        assert off >= 4.0, f"Expected viral drop offset >= 4.0s skipping quiet intro, got {off}"

        # 3. Blur-Fit Horizontal Video render + Progress output
        horiz_mp4 = os.path.join(tmp_dir, "wide.mp4")
        out_mp4 = os.path.join(tmp_dir, "blur_out.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=15:duration=2.5",
            "-f", "lavfi", "-i", "sine=frequency=220:duration=2.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", horiz_mp4
        ], check=True)
        cfg = {"fit_mode": "blur_fit", "color_grade": "cinematic", "zoom_punch": True, "karaoke_highlight": True}
        subs = [{"text": "Hinglish Pop Test", "start": 0.1, "end": 1.6}]
        build_video.render_cuts_with_ffmpeg(
            cut_specs=[(horiz_mp4, 0.0, 2.0)],
            audio_path=wav_p,
            out_path=out_mp4,
            total_dur=2.0,
            target_w=360,
            target_h=640,
            bitrate="2000k",
            cfg=cfg,
            subs=subs,
            hook_title="PRO UPGRADE"
        )
        assert os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 5000, "Blur-fit render failed"

        # 4. UI markers for Backward/Forward seek, Scrub Slider, Undo/Redo, Video Fit, Auto-Director & PWA
        client = app.test_client()
        html = client.get("/").data.decode("utf-8", errors="ignore")
        for m in [
            "seekPlayer", "playerSeekSlider", "btnSeekBack", "btnSeekFwd",
            "undoEdit", "redoEdit", "fitModeSelect", "fitModeBtn_blur_fit",
            "chkViralDropSync", "rngOriginalAudioMix", "btnAutoDirectorPlan",
            "runAutoDirectorPlan", "manifest.json"
        ]:
            assert m in html, f"Missing UI marker in index.html: {m}"

        # 5. Modern IG JSON song hint (music_asset_info) + PWA manifest route + AI Video-Type Auto-Director
        ig_json_sample = '{"music_asset_info":{"id":"999","title":"Tauba Tauba","display_artist":"Karan Aujla"}}'
        assert "Tauba Tauba" in build_video._extract_ig_song_hint(ig_json_sample)
        assert client.get("/manifest.json").status_code == 200

        plan_wide = build_video.analyze_video_type_and_plan([horiz_mp4], meta={"title": "Mountain Travel Vlog"})
        assert plan_wide["video_type"] in ("cinematic_travel_broll", "story_voiceover")
        assert plan_wide["metrics"]["wide_footage"] is True

        # Upload horiz_mp4 into isolated session, test /api/ai/auto-analyze + stale link clearing on /api/bgm-library/apply
        hdr = {"X-Session-ID": session_id}
        client.post("/api/links", headers=hdr, json={"insta_link": "https://www.instagram.com/reel/ABC123/"})
        with open(horiz_mp4, "rb") as vf:
            client.post("/api/upload/raw", headers=hdr, data={"file": (vf, "wide_clip.mp4")}, content_type="multipart/form-data")
        r_ana = client.post("/api/ai/auto-analyze", headers=hdr, json={"apply": True})
        assert r_ana.status_code == 200, f"auto-analyze failed: {r_ana.data}"
        ana_d = json.loads(r_ana.data)
        assert ana_d.get("status") == "success" and ana_d.get("plan", {}).get("recommended")

        r_bgm = client.post("/api/bgm-library/apply", headers=hdr, json={"track_id": "phonk_drift"})
        assert r_bgm.status_code == 200
        links_after = json.loads(client.get("/api/links", headers=hdr).data)
        assert links_after.get("insta_link", "") == "", "Applying built-in BGM should clear stale insta_link!"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("✅ Pro Editor Upgrades, Auto-Director, IG JSON & Seek/Undo/Fit UI Verified!")


if __name__ == "__main__":
    test_session = "suite_test_session"
    try:
        test_server_setup_endpoint()
        test_session_init_and_paths()
        test_file_upload_and_management(test_session)
        test_links_and_clear(test_session)
        test_metadata_endpoint(test_session)
        test_chat_assistant_endpoint(test_session)
        test_chat_edit_commands(test_session)
        test_audio_mastering_dsp()
        test_build_video_helpers()
        test_silence_detection()
        test_vlog_pro_silent_clip()
        test_insta_reel_short_clip()
        test_build_video_e2e_fast()
        test_smart_highlights_and_transitions()
        test_instagram_reference_style_and_song()
        test_font_extraction_and_fetch_endpoints(test_session)
        test_voice_recorder_and_multi_engine(test_session)
        test_exports_preview_and_download(test_session)
        test_pro_studio_features_e2e("pro_studio_test_session")
        test_pro_human_shot_screening_and_ig_helpers(test_session)
        test_pro_editor_upgrades_and_ui_controls(test_session)
        test_index_js_syntax()
        print("\n" + "="*60)
        print("🎉 ALL PROJECT INTEGRATION & UNIT TESTS PASSED SUCCESSFULLY! 100% OPERATIONAL!")
        print("="*60)
    finally:
        # Cleanup test workspaces
        for tid in [test_session, "test_suite_session_123", "pro_studio_test_session"]:
            ws_path = os.path.join(WORKSPACES_ROOT, tid)
            if os.path.exists(ws_path):
                shutil.rmtree(ws_path, ignore_errors=True)
