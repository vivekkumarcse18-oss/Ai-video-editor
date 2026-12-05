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

from build_video import (
    get_export_resolution_and_bitrate, render_cuts_with_ffmpeg,
    probe_video_duration, download_clip_from_url,
    download_instagram_reel, analyze_reference_reel_style,
    apply_reference_text_style, analyze_music_beats, select_smart_highlights,
    apply_timeline_overrides, mix_with_transition_sfx,
    find_viral_music_offset, _clip_has_audio, analyze_video_type_and_plan
)
import json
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

def _read_first_link(paths):
    for p in paths:
        if os.path.exists(p):
            try:
                val = open(p, "r", encoding="utf-8", errors="ignore").read().strip()
                for line in val.splitlines():
                    if line.strip().startswith("http"):
                        return line.strip()
            except Exception:
                pass
    return ""


def fetch_reference_style():
    ref_vid = os.path.join(REF_DIR, "ref_sample.mp4")
    alt_ref_dir = os.path.join(BASE_DIR, "Refrences")
    alt_ref_vid = os.path.join(alt_ref_dir, "ref_sample.mp4")
    insta_mp3 = os.path.join(AUDIO_DIR, "insta_bgm.mp3")

    url = _read_first_link([
        os.path.join(REF_DIR, "style_link.txt"),
        os.path.join(alt_ref_dir, "style_link.txt"),
        os.path.join(AUDIO_DIR, "insta_link.txt")
    ])

    if url:
        marker = os.path.join(REF_DIR, ".last_url")
        cached_url = open(marker, "r", encoding="utf-8").read().strip() if os.path.exists(marker) else ""
        norm_url = url.strip()
        if (cached_url == norm_url or norm_url in cached_url) and os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500:
            if os.path.exists(ref_vid):
                style_info = analyze_reference_reel_style(ref_vid, max_cuts=8)
                print("1. Reusing freshly fetched Reference Reel (Style + Song)...")
                return ref_vid, style_info, True, True, ""
            print("1. Reusing freshly fetched Song (audio/insta_bgm.mp3)...")
            return None, None, True, True, ""

        print(f"1. Fetching Reference Reel (Style + Song) from link: {url}")
        vid_ok, aud_ok, err = download_instagram_reel(url, ref_vid, out_audio_path=insta_mp3, base_dir=BASE_DIR)
        if vid_ok and os.path.exists(ref_vid):
            try:
                os.makedirs(alt_ref_dir, exist_ok=True)
                shutil.copy2(ref_vid, alt_ref_vid)
            except Exception:
                pass
            style_info = analyze_reference_reel_style(ref_vid, max_cuts=8)
            print(
                f"   -> Reference Style analyzed: {style_info['duration']:.1f}s, "
                f"{len(style_info.get('cut_durs') or []) or 'auto'} shot cuts, vibe={style_info['grade_hint']}, song_extracted={aud_ok}"
            )
            return ref_vid, style_info, True, aud_ok, err
        print(f"Warning: Instagram Reference Reel video download failed ({err}), audio_extracted={aud_ok}.")
        return None, None, True, aud_ok, err

    # Fallback: User directly uploaded Reference Reel (.mp4)
    local_ref = ref_vid if os.path.exists(ref_vid) else (alt_ref_vid if os.path.exists(alt_ref_vid) else "")
    if local_ref:
        print("1. Analyzing uploaded Reference Reel (Style + Song)...")
        aud_ok = False
        if not os.path.exists(insta_mp3):
            ext_res = subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", local_ref, "-vn", "-c:a", "libmp3lame", "-b:a", "192k", insta_mp3
            ], capture_output=True)
            aud_ok = ext_res.returncode == 0 and os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500
        style_info = analyze_reference_reel_style(local_ref, max_cuts=8)
        return local_ref, style_info, False, aud_ok, ""

    return None, None, False, False, ""


def get_insta_audio(ref_vid, has_url=False, aud_fetched=False, url_err="", fallback_mood="phonk_drift"):
    insta_mp3 = os.path.join(AUDIO_DIR, "insta_bgm.mp3")
    custom_bgm = os.path.join(AUDIO_DIR, "bgm.mp3")

    # Prioritize freshly fetched/extracted song from Instagram Reference Reel
    if (has_url or aud_fetched) and os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500:
        print("2. Using extracted Song from Instagram Reference Reel (audio/insta_bgm.mp3)...")
        return insta_mp3

    if os.path.exists(custom_bgm) and os.path.getsize(custom_bgm) > 500:
        if has_url and not aud_fetched:
            print(f"⚠️ Instagram link audio fetch skipped ({url_err or 'blocked'}) — using uploaded/selected audio/bgm.mp3!")
        else:
            print("2. Using audio/bgm.mp3...")
        return custom_bgm

    if has_url and not aud_fetched:
        raise RuntimeError(
            f"Instagram/Video link se song fetch nahi ho paya ({url_err or 'blocked/private reel'}). "
            f"Kripya Song Name likh kar Get Song dabayein, Built-in Music chunein ya .mp3/.mp4 upload karein!"
        )

    # Extract audio from uploaded reference reel via fast FFmpeg if available
    if ref_vid and os.path.exists(ref_vid):
        print("2. Extracting song directly from Reference Reel...")
        try:
            ext_res = subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", ref_vid, "-vn", "-c:a", "libmp3lame", "-b:a", "192k", insta_mp3
            ], capture_output=True)
            if ext_res.returncode == 0 and os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500:
                return insta_mp3
        except Exception as e:
            print(f"Warning: could not extract ref audio: {e}")

    # Check any audio file in audio folder
    for f in sorted(glob.glob(os.path.join(AUDIO_DIR, "*.*"))):
        if f.lower().endswith((".mp3", ".wav", ".m4a", ".aac")) and os.path.basename(f) not in ("voiceover.mp3", "raw_ai.mp3", "rhythm_beat.mp3"):
            print(f"2. Using existing audio track: {f}")
            return f

    # Pro musical fallback aligned to detected video type (never a flat 120Hz hum!)
    fallback_mp3 = os.path.join(AUDIO_DIR, "rhythm_beat.mp3")
    print(f"2. Generating Pro Beat Track ({fallback_mood}) matched to your video...")
    try:
        from audio_master import generate_builtin_bgm
        generate_builtin_bgm(fallback_mood, fallback_mp3, dur=24.0)
        if os.path.exists(fallback_mp3):
            return fallback_mp3
    except Exception:
        pass

    raise FileNotFoundError("Audio track missing. Kripya apna audio (.mp3) upload karein ya Instagram link dalein.")

def build_insta_reel():
    cfg = load_edit_config(BASE_DIR)
    target_w, target_h, bitrate, quality_label = get_export_resolution_and_bitrate(RAW_DIR)
    print(f"🎬 Insta Reel Export Mode: {quality_label} -> Canvas: {target_w}x{target_h} @ {bitrate}")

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
                print(f"Downloading video clip {i}/{len(urls)} from link...")
                ok, err = download_clip_from_url(u, out_tpl, base_dir=BASE_DIR)
                if not ok:
                    print(f"Warning: could not download link {u}: {err}")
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

    raws, trims_dict = apply_timeline_overrides(BASE_DIR, raws)

    ref_vid, ref_style, has_url, aud_fetched, url_err = fetch_reference_style()
    director_plan = analyze_video_type_and_plan(raws, has_voice=bool(glob.glob(os.path.join(AUDIO_DIR, "my_voice.*"))))
    print(f"🧠 Pro AI Director -> {director_plan['label']} | {director_plan['why']}")

    ref_dur = (ref_style or {}).get("duration", 20.0)
    cut_speed = (ref_style or {}).get("avg_pace", 1.8)
    pace = cfg.get("cut_pace", "normal")
    if pace == "fast":
        cut_speed = 1.1
    elif pace == "slow":
        cut_speed = 3.0

    rec_mood = director_plan["recommended"].get("bgm_preset", "phonk_drift")
    music_path = get_insta_audio(ref_vid, has_url=has_url, aud_fetched=aud_fetched, url_err=url_err, fallback_mood=rec_mood)
    music_dur = probe_video_duration(music_path)

    my_voices = sorted(glob.glob(os.path.join(AUDIO_DIR, "my_voice.*")))
    voiceover_path = ""
    if my_voices:
        from audio_master import master_voice
        voiceover_path = os.path.join(AUDIO_DIR, "voiceover.mp3")
        print("🎙️ Recorded/Uploaded Voiceover found! Mastering voice & syncing with Reel...")
        master_voice(my_voices[0], voiceover_path)
        voice_dur = max(2.5, probe_video_duration(voiceover_path))
        total_dur = min(30.0, voice_dur)
    else:
        total_raw_dur = sum(probe_video_duration(r) for r in raws)
        cap_len = min(20.0, max(10.0, total_raw_dur * 0.65)) if total_raw_dur > 16.0 else max(4.0, total_raw_dur * 0.85)
        is_synth_fallback = os.path.basename(music_path) == "rhythm_beat.mp3"
        if ref_vid:
            target_len = min(ref_dur, cap_len)
        elif is_synth_fallback:
            target_len = min(12.0, cap_len)
        else:
            target_len = cap_len

        total_dur = min(music_dur, target_len) if music_dur >= 3.0 else target_len
    if not cfg.get("bgm_enabled", True):
        aud_vol = 0.0
    else:
        vol_scale = float(cfg.get("bgm_volume", 0.12)) / 0.12
        aud_vol = max(0.15, min(1.5, vol_scale))

    grade_mode = cfg.get("color_grade", "cinematic")
    zoom_punch = cfg.get("zoom_punch", True)

    print(f"3. Smart Beat-Sync Highlight Editor: extracting top moments at {target_w}x{target_h}...")
    ref_cuts = (ref_style or {}).get("cut_durs")
    if ref_cuts and len(ref_cuts) >= 2 and pace == "normal":
        # Mirror the Reference Reel's exact cut rhythm scaled smoothly to target total_dur
        raw_sum = max(0.5, sum(ref_cuts))
        beat_durs = [max(0.45, d * (total_dur / raw_sum)) for d in ref_cuts[:8]]
        diff = total_dur - sum(beat_durs)
        beat_durs[-1] = max(0.35, beat_durs[-1] + diff)
        print(f"🎯 Mirroring Reference Reel cut rhythm ({len(beat_durs)} cuts): {[round(x, 2) for x in beat_durs]}")
    else:
        min_c = 0.85 if pace == "fast" else (2.0 if pace == "slow" else max(0.85, cut_speed * 0.7))
        max_c = 1.65 if pace == "fast" else (3.5 if pace == "slow" else max(1.6, cut_speed * 1.3))
        beat_durs = analyze_music_beats(voiceover_path or music_path, total_dur, min_cut=min_c, max_cut=max_c, max_cuts=8)
    cut_specs = select_smart_highlights(raws, beat_durs, cfg, trims=trims_dict)

    tmp_aud_dir = tempfile.mkdtemp(prefix="instaaud_")
    out_path = os.path.join(EXPORT_DIR, "insta_reel.mp4")
    try:
        mixed_audio_path = os.path.join(tmp_aud_dir, "reel_audio.m4a")
        sfx_audio_path = os.path.join(tmp_aud_dir, "reel_sfx.m4a")
        music_start = find_viral_music_offset(music_path, total_dur) if cfg.get("viral_drop_sync", True) else 0.0
        music_ss_args = ["-ss", f"{music_start:.3f}"] if music_start > 0.2 else []
        if voiceover_path and os.path.exists(voiceover_path):
            bgm_duck_vol = 0.0 if not cfg.get("bgm_enabled", True) else float(cfg.get("bgm_volume", 0.12))
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", voiceover_path, "-stream_loop", "-1", *music_ss_args, "-i", music_path,
                "-filter_complex", f"[1:a]volume={bgm_duck_vol:.3f}[b];[0:a][b]amix=inputs=2:duration=first:dropout_transition=1:normalize=0[outa]",
                "-map", "[outa]", "-t", f"{total_dur:.3f}",
                "-c:a", "aac", "-b:a", "192k", mixed_audio_path
            ], check=True)
        else:
            orig_mix = float(cfg.get("original_audio_mix", 0.20) or 0.0) if cfg.get("bgm_enabled", True) else 0.0
            amb_clip = cut_specs[0][0] if cut_specs else None
            amb_st = max(0.0, float(cut_specs[0][1])) if cut_specs else 0.0
            res_amb = None
            if orig_mix > 0.02 and amb_clip and _clip_has_audio(amb_clip):
                res_amb = subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-stream_loop", "-1", *music_ss_args, "-i", music_path,
                    "-stream_loop", "-1", "-ss", f"{amb_st:.3f}", "-i", amb_clip,
                    "-filter_complex",
                    f"[0:a]volume={aud_vol:.3f}[m];[1:a]volume={min(0.6, orig_mix):.3f}[a];[m][a]amix=inputs=2:duration=first:dropout_transition=1:normalize=0,dynaudnorm=f=150:g=15[outa]",
                    "-map", "[outa]", "-t", f"{total_dur:.3f}",
                    "-c:a", "aac", "-b:a", "192k", mixed_audio_path
                ], capture_output=True, text=True)
            if res_amb is None or res_amb.returncode != 0 or not os.path.exists(mixed_audio_path):
                subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-stream_loop", "-1", *music_ss_args, "-i", music_path, "-t", f"{total_dur:.3f}",
                    "-af", f"volume={aud_vol:.3f},dynaudnorm=f=150:g=15",
                    "-c:a", "aac", "-b:a", "192k", mixed_audio_path
                ], check=True)
        final_aud = mixed_audio_path
        if cfg.get("sfx_enabled", True) and len(cut_specs) > 1:
            final_aud = mix_with_transition_sfx(mixed_audio_path, cut_specs, total_dur, sfx_audio_path)

        hook_title = ""
        meta_path = os.path.join(BASE_DIR, "metadata.json")
        if os.path.exists(meta_path):
            try:
                hook_title = (json.load(open(meta_path, "r", encoding="utf-8")).get("title") or "").strip()
            except Exception:
                hook_title = ""

        # Enable transitions & visual FX; inherit reference color mood & font across all overlays
        reel_cfg = dict(cfg)
        if ref_style and not os.path.exists(os.path.join(BASE_DIR, "edit_config.json")):
            reel_cfg["color_grade"] = ref_style.get("grade_hint", reel_cfg.get("color_grade", "cinematic"))
        ref_txt_style = (ref_style or {}).get("text_style") or {}
        if ref_txt_style.get("has_text"):
            reel_cfg = apply_reference_text_style(reel_cfg, ref_txt_style)
            print(
                f"✍️ Matched Reference Font -> family={reel_cfg.get('font_family')}, "
                f"color={reel_cfg.get('caption_color')}, box={reel_cfg.get('text_box_style')}, pos={reel_cfg.get('caption_position')}"
            )

        subs = []
        subs_path = os.path.join(AUDIO_DIR, "subs.json")
        if voiceover_path and os.path.exists(voiceover_path):
            try:
                from auto_pilot import transcribe_my_voice
                transcribe_my_voice(voiceover_path, subs_path)
            except Exception:
                pass
        if os.path.exists(subs_path):
            try:
                subs = json.load(open(subs_path, "r", encoding="utf-8"))
            except Exception:
                subs = []
        if not subs and ref_txt_style.get("has_text"):
            try:
                from auto_pilot import transcribe_my_voice
                transcribe_my_voice(music_path, subs_path)
                subs = json.load(open(subs_path, "r", encoding="utf-8"))
            except Exception:
                subs = []

        reel_cfg["captions_enabled"] = bool(cfg.get("captions_enabled", True) and subs)
        reel_cfg["hook_enabled"] = bool(cfg.get("hook_enabled", True) and hook_title)
        reel_cfg["progress_bar_enabled"] = bool(cfg.get("progress_bar_enabled", True))
        reel_cfg["transitions_enabled"] = bool(cfg.get("transitions_enabled", True))

        print("⚡ Rendering Beat-Synced Instagram Reel with Pro Transitions & Highlight Cuts...")
        render_cuts_with_ffmpeg(
            cut_specs=cut_specs,
            audio_path=final_aud,
            out_path=out_path,
            total_dur=total_dur,
            target_w=target_w,
            target_h=target_h,
            bitrate=bitrate,
            cfg=reel_cfg,
            subs=subs,
            hook_title=hook_title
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
