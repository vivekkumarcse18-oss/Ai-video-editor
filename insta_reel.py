import os, glob, subprocess, shutil, tempfile
import numpy as np
import PIL.Image
if not hasattr(PIL.Image, "ANTIALIAS"):
    PIL.Image.ANTIALIAS = PIL.Image.Resampling.LANCZOS

try:
    from moviepy.editor import VideoFileClip, AudioFileClip
except (ImportError, ModuleNotFoundError):
    try:
        from moviepy import VideoFileClip, AudioFileClip
    except Exception:
        from moviepy.video.io.VideoFileClip import VideoFileClip
        from moviepy.audio.io.AudioFileClip import AudioFileClip

from build_video import get_export_resolution_and_bitrate, render_cuts_with_ffmpeg, probe_video_duration
from edit_config import load_edit_config

import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
BASE_DIR = os.environ.get("WORKSPACE_DIR", SCRIPT_DIR)
RAW_DIR = os.path.join(BASE_DIR, "Raw video")
REF_DIR = os.path.join(BASE_DIR, "References")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
EXPORT_DIR = os.path.join(BASE_DIR, "Export")
for d in [RAW_DIR, REF_DIR, AUDIO_DIR, EXPORT_DIR]:
    os.makedirs(d, exist_ok=True)

def fetch_reference_style():
    ref_link_file = os.path.join(REF_DIR, "style_link.txt")
    ref_vid = os.path.join(REF_DIR, "ref_sample.mp4")
    if os.path.exists(ref_link_file):
        url = open(ref_link_file, "r", encoding="utf-8").read().strip()
        if url.startswith("http"):
            print("1. Downloading Reference Style Reel...")
            if os.path.exists(ref_vid):
                try:
                    os.remove(ref_vid)
                except Exception:
                    pass
            try:
                subprocess.run([
                    "yt-dlp", "-f", "best[ext=mp4]/best", "-o", ref_vid, url
                ], check=True, timeout=60)
                if os.path.exists(ref_vid):
                    rc = VideoFileClip(ref_vid)
                    dur = rc.duration
                    rc.close()
                    cut_speed = 1.3 if dur <= 12 else (1.8 if dur <= 22 else 2.4)
                    return ref_vid, cut_speed, dur
            except Exception as e:
                print(f"Warning: reference reel download skipped ({e}), using default pacing.")
    return None, 1.8, 25.0

def get_insta_audio(ref_vid):
    link_file = os.path.join(AUDIO_DIR, "insta_link.txt")
    insta_mp3 = os.path.join(AUDIO_DIR, "insta_bgm.mp3")
    custom_bgm = os.path.join(AUDIO_DIR, "bgm.mp3")

    if os.path.exists(link_file):
        url = open(link_file, "r", encoding="utf-8").read().strip()
        if url.startswith("http"):
            print("2. Extracting trending audio from audio/insta_link.txt...")
            if os.path.exists(insta_mp3):
                try: os.remove(insta_mp3)
                except Exception: pass
            try:
                subprocess.run([
                    "yt-dlp", "-x", "--audio-format", "mp3",
                    "-o", os.path.join(AUDIO_DIR, "insta_bgm.%(ext)s"), url
                ], check=True, timeout=60)
            except Exception as e:
                print(f"Warning: yt-dlp link download notice: {e}")

            # Check if insta_bgm was downloaded with any audio format
            for f in glob.glob(os.path.join(AUDIO_DIR, "insta_bgm.*")):
                if not f.endswith(".txt"):
                    return f

    if os.path.exists(custom_bgm):
        print("2. Using audio/bgm.mp3...")
        return custom_bgm

    # Check any audio file in audio folder
    for f in glob.glob(os.path.join(AUDIO_DIR, "*.*")):
        if f.lower().endswith((".mp3", ".wav", ".m4a", ".aac")) and not f.endswith("insta_link.txt"):
            print(f"2. Using existing audio track: {f}")
            return f

    if ref_vid and os.path.exists(ref_vid):
        print("2. Extracting audio directly from Reference Reel...")
        try:
            VideoFileClip(ref_vid).audio.write_audiofile(insta_mp3, logger=None)
            if os.path.exists(insta_mp3):
                return insta_mp3
        except Exception as e:
            print(f"Warning: could not extract ref audio: {e}")

    # Safe rhythmic fallback audio
    fallback_mp3 = os.path.join(AUDIO_DIR, "rhythm_beat.mp3")
    print("2. Generating rhythm synth background audio...")
    try:
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=120:duration=30",
            "-c:a", "libmp3lame", "-b:a", "128k", fallback_mp3
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(fallback_mp3):
            return fallback_mp3
    except Exception:
        pass

    raise FileNotFoundError("Audio track missing. Kripya apna audio (.mp3) upload karein ya Instagram link dalein.")

def build_insta_reel():
    cfg = load_edit_config(BASE_DIR)
    target_w, target_h, bitrate, quality_label = get_export_resolution_and_bitrate(RAW_DIR)
    print(f"🎬 Insta Reel Export Mode: {quality_label} -> Canvas: {target_w}x{target_h} @ {bitrate}")

    ref_vid, cut_speed, ref_dur = fetch_reference_style()
    pace = cfg.get("cut_pace", "normal")
    if pace == "fast":
        cut_speed = 1.1
    elif pace == "slow":
        cut_speed = 3.0

    music_path = get_insta_audio(ref_vid)
    bgm = AudioFileClip(music_path)

    raws = sorted([
        f for f in glob.glob(os.path.join(RAW_DIR, "*.*"))
        if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
    ])
    if not raws:
        links_file = os.path.join(RAW_DIR, "links.txt")
        if os.path.exists(links_file):
            urls = [l.strip() for l in open(links_file, "r", encoding="utf-8") if l.strip().startswith("http")]
            for i, u in enumerate(urls, 1):
                out_tpl = os.path.join(RAW_DIR, f"yt_clip_{i:02d}.mp4")
                try:
                    print(f"Downloading video clip {i}/{len(urls)} from link...")
                    subprocess.run([
                        "yt-dlp", "-f", "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                        "--merge-output-format", "mp4", "-o", out_tpl, u
                    ], check=True, timeout=90)
                except Exception as e:
                    print(f"Warning: could not download link {u}: {e}")
            raws = sorted([
                f for f in glob.glob(os.path.join(RAW_DIR, "*.*"))
                if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
            ])
    if not raws:
        alt_raw = os.path.join(BASE_DIR, "videos")
        if os.path.exists(alt_raw):
            raws = sorted([
                f for f in glob.glob(os.path.join(alt_raw, "*.*"))
                if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
            ])

    if not raws:
        raise FileNotFoundError("Raw video clips missing. Kripya pehle apni video clip (.mp4) upload karein!")

    is_synth_fallback = os.path.basename(music_path) == "rhythm_beat.mp3"
    if not ref_vid and is_synth_fallback:
        total_raw_dur = sum(probe_video_duration(r) for r in raws)
        target_len = min(18.0, max(5.0, total_raw_dur))
    else:
        target_len = ref_dur if ref_vid else 25.0

    total_dur = min(bgm.duration, target_len)
    bgm = bgm.subclip(0, total_dur)
    if not cfg.get("bgm_enabled", True):
        bgm = bgm.volumex(0.0)
    else:
        vol_scale = float(cfg.get("bgm_volume", 0.12)) / 0.12
        bgm = bgm.volumex(max(0.15, min(1.5, vol_scale)))

    grade_mode = cfg.get("color_grade", "cinematic")
    zoom_punch = cfg.get("zoom_punch", True)

    print(f"3. Auto-editing {len(raws)} clips matching reference pacing ({cut_speed}s cuts) at {target_w}x{target_h}...")
    cut_specs = []
    if len(raws) == 1:
        src_dur = probe_video_duration(raws[0])
        num_cuts = max(4, int(total_dur // cut_speed))
        per_dur = total_dur / num_cuts
        max_start = max(0.0, src_dur - min(per_dur, src_dur * 0.8))
        starts = np.linspace(0.0, max_start, num_cuts)
        for st in starts:
            cut_specs.append((raws[0], float(st) if src_dur > per_dur + 0.2 else 0.0, per_dur))
    else:
        per_dur = total_dur / len(raws)
        for vp in raws:
            cut_specs.append((vp, 0.0, per_dur))

    tmp_aud_dir = tempfile.mkdtemp(prefix="instaaud_")
    out_path = os.path.join(EXPORT_DIR, "insta_reel.mp4")
    try:
        mixed_audio_path = os.path.join(tmp_aud_dir, "reel_audio.m4a")
        bgm.write_audiofile(mixed_audio_path, fps=44100, codec="aac", bitrate="192k", logger=None)
        bgm.close()

        # Pass a copy of cfg tailored for clean reel rendering (captions/banner off unless user enabled)
        reel_cfg = dict(cfg)
        reel_cfg["captions_enabled"] = False
        reel_cfg["hook_enabled"] = False
        reel_cfg["progress_bar_enabled"] = False

        print("⚡ Rendering Instagram Reel with high-speed native FFmpeg pipeline...")
        render_cuts_with_ffmpeg(
            cut_specs=cut_specs,
            audio_path=mixed_audio_path,
            out_path=out_path,
            total_dur=total_dur,
            target_w=target_w,
            target_h=target_h,
            bitrate=bitrate,
            cfg=reel_cfg
        )
    finally:
        shutil.rmtree(tmp_aud_dir, ignore_errors=True)

    final_copy = os.path.join(EXPORT_DIR, "final_video.mp4")
    try:
        shutil.copy2(out_path, final_copy)
    except Exception:
        pass
    print(f"DONE! Reference-Styled Reel Ready at {target_w}x{target_h}: {out_path}")

if __name__ == "__main__":
    build_insta_reel()
