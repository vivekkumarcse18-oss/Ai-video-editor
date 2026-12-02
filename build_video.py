import os, glob, json, subprocess, tempfile, shutil
import numpy as np
import cv2
import PIL.Image
if not hasattr(PIL.Image, "ANTIALIAS"):
    PIL.Image.ANTIALIAS = PIL.Image.Resampling.LANCZOS
from PIL import Image, ImageDraw, ImageFont
try:
    from moviepy.editor import VideoFileClip, AudioFileClip, ImageClip, CompositeVideoClip, CompositeAudioClip, concatenate_videoclips, concatenate_audioclips
    from moviepy.audio.AudioClip import AudioArrayClip
except (ImportError, ModuleNotFoundError):
    try:
        from moviepy import VideoFileClip, AudioFileClip, ImageClip, CompositeVideoClip, CompositeAudioClip, concatenate_videoclips, concatenate_audioclips
        from moviepy.audio.AudioClip import AudioArrayClip
    except Exception:
        from moviepy.video.io.VideoFileClip import VideoFileClip
        from moviepy.audio.io.AudioFileClip import AudioFileClip
        from moviepy.video.VideoClip import ImageClip
        from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
        from moviepy.audio.AudioClip import CompositeAudioClip, AudioArrayClip
        from moviepy.video.compositing.concatenate import concatenate_videoclips
        try:
            from moviepy.audio.AudioClip import concatenate_audioclips
        except Exception:
            pass

import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
BASE_DIR = os.environ.get("WORKSPACE_DIR", SCRIPT_DIR)

from edit_config import load_edit_config, COLOR_RGB_MAP

# Resolution & Quality Detector
def get_export_resolution_and_bitrate(raw_dir=None):
    mode = os.environ.get("EXPORT_QUALITY", "auto").strip().lower()
    if mode == "4k":
        return 2160, 3840, "35000k", "4K Ultra HD (Forced 2160x3840 @ 35 Mbps)"
    elif mode == "1080p":
        return 1080, 1920, "14000k", "1080p Full HD (Forced 1080x1920 @ 14 Mbps)"
    elif mode == "720p":
        return 720, 1280, "5000k", "720p Turbo Fast (720x1280 @ 5 Mbps)"

    # Auto mode: inspect clips in Raw video/
    if not raw_dir:
        raw_dir = os.path.join(BASE_DIR, "Raw video")

    is_4k = False
    clips = []
    if os.path.exists(raw_dir):
        clips.extend([
            os.path.join(raw_dir, f) for f in os.listdir(raw_dir)
            if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
        ])
    if not clips:
        vids_dir = os.path.join(BASE_DIR, "videos")
        if os.path.exists(vids_dir):
            clips.extend([
                os.path.join(vids_dir, f) for f in os.listdir(vids_dir)
                if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
            ])

    for c in clips:
        try:
            cap = cv2.VideoCapture(c)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                if w >= 2160 or h >= 2160:
                    is_4k = True
                    break
        except Exception:
            pass

    if is_4k:
        return 2160, 3840, "35000k", "Auto (4K Detected: 2160x3840 @ 35 Mbps)"
    else:
        return 1080, 1920, "14000k", "Auto (1080p Full HD: 1080x1920 @ 14 Mbps)"

# Dynamic Cached Vignette for any resolution
_VIGNETTE_CACHE = {}

def get_vignette(w, h):
    key = (w, h)
    if key not in _VIGNETTE_CACHE:
        X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        _VIGNETTE_CACHE[key] = np.clip(1.0 - 0.30 * (X**2 + Y**2), 0.58, 1.0)[:, :, None].astype(np.float32)
    return _VIGNETTE_CACHE[key]

def apply_davinci_grade(frame, grade_mode="cinematic"):
    if grade_mode == "natural":
        return frame
    img = frame.astype(np.float32) / 255.0
    contrast = 1.25 if grade_mode == "vivid" else (1.18 if grade_mode == "dark" else 1.15)
    bias = 0.50 if grade_mode == "dark" else 0.52
    sat_mult = 1.38 if grade_mode == "vivid" else (0.92 if grade_mode == "dark" else 1.20)
    img = np.clip((img - 0.5) * contrast + bias, 0.0, 1.0)
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_mult, 0, 255)
    graded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    if grade_mode == "cinematic":
        shadows = graded < 110
        highlights = graded > 160
        graded[:, :, 2][shadows[:, :, 2]] = np.clip(graded[:, :, 2][shadows[:, :, 2]] + 8, 0, 255)
        graded[:, :, 0][highlights[:, :, 0]] = np.clip(graded[:, :, 0][highlights[:, :, 0]] + 7, 0, 255)
    elif grade_mode == "dark":
        graded = np.clip(graded * 0.90, 0, 255)
    h, w = frame.shape[:2]
    vignette = get_vignette(w, h)
    return np.clip(graded * vignette, 0, 255).astype(np.uint8)

def make_whoosh_sfx(dur=0.28, sr=44100):
    t = np.linspace(0, dur, int(sr * dur))
    env = np.sin(np.pi * (t / dur)) ** 2
    noise = np.random.normal(0, 1, len(t))
    smooth = np.convolve(noise, np.ones(18)/18.0, mode="same") * env * 0.35
    return AudioArrayClip(np.column_stack([smooth, smooth]).astype(np.float32), fps=sr)

def make_tension_bed(dur, sr=44100):
    t = np.linspace(0, dur, int(sr * dur))
    pulse = 0.6 + 0.4 * np.sin(2 * np.pi * 1.5 * t)
    bass = (np.sin(2 * np.pi * 55 * t) + 0.5 * np.sin(2 * np.pi * 82.4 * t)) * pulse * 0.045
    return AudioArrayClip(np.column_stack([bass, bass]).astype(np.float32), fps=sr)

def crop_and_pro_fx(clip, mode=0, target_w=1080, target_h=1920, grade_mode="cinematic", zoom_punch=True):
    w, h = clip.size
    target_ratio = target_w / target_h
    if (w / h) > target_ratio:
        new_w = int(h * target_ratio)
        x1 = (w - new_w) // 2
        clip = clip.crop(x1=x1, y1=0, x2=x1+new_w, y2=h)
    else:
        new_h = int(w / target_ratio)
        y1 = (h - new_h) // 2
        clip = clip.crop(x1=0, y1=y1, x2=w, y2=y1+new_h)

    int_w = int(target_w * 1.14815)
    int_h = int(target_h * 1.14815)
    clip = clip.resize((int_w, int_h))
    dur = max(clip.duration, 0.1)
    scale_factor = target_w / 1080.0

    def fx(get_frame, t):
        frm = apply_davinci_grade(get_frame(t), grade_mode=grade_mode)
        if zoom_punch and t < 0.10:
            flash = int((1.0 - t / 0.10) * 55)
            frm = np.clip(frm.astype(np.int16) + flash, 0, 255).astype(np.uint8)
        p = t / dur
        if zoom_punch:
            trans_punch = 0.12 * max(0.0, 1.0 - (t / 0.25)) if t < 0.25 else 0.0
            scale = (1.0 + 0.08 * p + trans_punch) if mode % 2 == 0 else (1.08 - 0.08 * p + trans_punch)
        else:
            scale = 1.0
        cw, ch = int(target_w / scale), int(target_h / scale)
        cx, cy = int_w // 2, int_h // 2
        if zoom_punch and t < 0.20:
            shift = int((1.0 - t / 0.20) * (75 * scale_factor)) * (1 if mode % 2 == 0 else -1)
            cx = max(cw//2, min(int_w - cw//2, cx + shift))
        crop = frm[cy - ch//2 : cy + ch//2, cx - cw//2 : cx + cw//2]
        return cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return clip.fl(fx)

def prep_clip(v_path, target_dur, idx=0, target_w=1080, target_h=1920, grade_mode="cinematic", zoom_punch=True):
    clip = VideoFileClip(v_path).without_audio()
    if clip.duration < target_dur:
        clip = concatenate_videoclips([clip] * (int(target_dur // clip.duration) + 1))
    return crop_and_pro_fx(clip.subclip(0, target_dur), idx, target_w, target_h, grade_mode=grade_mode, zoom_punch=zoom_punch)

def auto_trim_long_video(v_path, total_dur, target_w=1080, target_h=1920, grade_mode="cinematic", zoom_punch=True, cut_pace="normal"):
    src = VideoFileClip(v_path).without_audio()
    pace_sec = 1.6 if cut_pace == "fast" else (5.0 if cut_pace == "slow" else 3.0)
    num_cuts = max(4, int(total_dur // pace_sec))
    per_dur = total_dur / num_cuts
    usable_start = min(5.0, src.duration * 0.1)
    usable_end = max(usable_start + per_dur, src.duration * 0.9 - per_dur)
    starts = np.linspace(usable_start, usable_end, num_cuts)
    cuts = []
    for idx, st in enumerate(starts):
        end_t = min(st + per_dur, src.duration)
        sub = src.subclip(st, end_t)
        if sub.duration < per_dur:
            sub = concatenate_videoclips([sub] * (int(per_dur // max(sub.duration, 0.1)) + 1)).subclip(0, per_dur)
        cuts.append(crop_and_pro_fx(sub, idx, target_w, target_h, grade_mode=grade_mode, zoom_punch=zoom_punch))
    return cuts

def render_hook_banner_image(title_txt, target_w=1080, banner_color="red"):
    scale_factor = target_w / 1080.0
    clean_title = title_txt.split("#")[0].strip()[:34].upper()
    if not clean_title:
        clean_title = "MUST WATCH"
    rgb = COLOR_RGB_MAP.get(banner_color, (220, 20, 40))
    if banner_color == "red":
        rgb = (220, 20, 40)
    font_size = int(54 * scale_factor)
    try:
        font = ImageFont.truetype("impact.ttf", font_size)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

    box_h = int(160 * scale_factor)
    img = Image.new("RGBA", (target_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), clean_title, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = (target_w - tw) // 2, (box_h - th) // 2
    pad_x = int(32 * scale_factor)
    pad_y = int(16 * scale_factor)
    radius = int(20 * scale_factor)
    outline_w = int(4 * scale_factor)
    draw.rounded_rectangle(
        [x - pad_x, y - pad_y, x + tw + pad_x, y + th + int(20 * scale_factor)],
        radius=radius,
        fill=(rgb[0], rgb[1], rgb[2], 235),
        outline=(255, 255, 255, 255),
        width=outline_w
    )
    draw.text((x, y), clean_title, font=font, fill=(255, 255, 255, 255))
    y_pos = int(170 * scale_factor)
    return img, y_pos

def make_hook_banner(title_txt, total_dur, target_w=1080, target_h=1920, banner_color="red", hook_dur=4.0):
    img, y_pos = render_hook_banner_image(title_txt, target_w=target_w, banner_color=banner_color)
    return ImageClip(np.array(img)).set_start(0).set_duration(min(float(hook_dur), total_dur)).set_position(("center", y_pos))

def render_caption_image(txt, target_w=1080, caption_color="yellow", caption_size="medium"):
    scale_factor = target_w / 1080.0
    base_font_px = 64 if caption_size == "small" else (104 if caption_size == "large" else 82)
    font_size = int(base_font_px * scale_factor)
    try:
        font = ImageFont.truetype("impact.ttf", font_size)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

    text_rgb = COLOR_RGB_MAP.get(caption_color, (255, 230, 0))
    box_h = int(300 * scale_factor)
    pad_x = int(30 * scale_factor)
    pad_y = int(18 * scale_factor)
    radius = int(24 * scale_factor)
    shadow_offset = max(2, int(4 * scale_factor))
    img = Image.new("RGBA", (target_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    txt_upper = txt.upper()
    bbox = draw.textbbox((0, 0), txt_upper, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = (target_w - tw) // 2, (box_h - th) // 2
    draw.rounded_rectangle(
        [x - pad_x, y - pad_y, x + tw + pad_x, y + th + int(24 * scale_factor)],
        radius=radius,
        fill=(0, 0, 0, 210)
    )
    draw.text((x + shadow_offset, y + shadow_offset), txt_upper, font=font, fill=(0, 0, 0, 255))
    draw.text((x, y), txt_upper, font=font, fill=(text_rgb[0], text_rgb[1], text_rgb[2], 255))
    return img

def make_caption_clips(subs, target_w=1080, target_h=1920, caption_color="yellow", caption_size="medium", caption_pos="bottom"):
    scale_factor = target_w / 1080.0
    clips = []
    base_y = 340 if caption_pos == "top" else (820 if caption_pos == "center" else 1310)
    y_pos = int(base_y * scale_factor)

    for s in subs:
        dur = max(0.15, s["end"] - s["start"])
        img = render_caption_image(s["text"], target_w=target_w, caption_color=caption_color, caption_size=caption_size)
        c = ImageClip(np.array(img)).set_start(s["start"]).set_duration(dur)
        c = c.set_position(("center", y_pos))
        clips.append(c)
    return clips

def make_progress_bar(total_dur, target_w=1080, target_h=1920, bar_color="red"):
    scale_factor = target_w / 1080.0
    bar_h = max(14, int(14 * scale_factor))
    bar_arr = np.zeros((bar_h, target_w, 3), dtype=np.uint8)
    rgb = COLOR_RGB_MAP.get(bar_color, (255, 45, 45))
    if bar_color == "red":
        rgb = (255, 45, 45)
    bar_arr[:, :] = list(rgb)
    base = ImageClip(bar_arr).set_duration(total_dur).set_position((0, 0))
    def bar_fx(get_frame, t):
        frm = get_frame(t).copy()
        fill_w = int(target_w * (t / max(total_dur, 0.1)))
        frm[:, fill_w:] = [40, 40, 40]
        return frm
    return base.fl(bar_fx)

def probe_video_duration(path):
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=10
        )
        return max(0.2, float(res.stdout.strip()))
    except Exception:
        return 5.0

def download_clip_from_url(url, out_path, base_dir=None):
    """
    Resilient yt-dlp downloader with multiple YouTube player_client fallbacks
    and optional cookies.txt support for cloud deployments.
    Returns (success: bool, error_message: str).
    """
    search_dirs = [d for d in [base_dir, BASE_DIR, SCRIPT_DIR] if d]
    cookies_args = []
    for d in search_dirs:
        cp = os.path.join(d, "cookies.txt")
        if os.path.exists(cp):
            cookies_args = ["--cookies", cp]
            break

    strategies = [
        [
            "yt-dlp", "--no-playlist", "--geo-bypass",
            "--extractor-args", "youtube:player_client=android,tv_embedded,web",
            "-f", "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "--merge-output-format", "mp4",
            *cookies_args,
            "-o", out_path, url
        ],
        [
            "yt-dlp", "--no-playlist", "--geo-bypass",
            "--extractor-args", "youtube:player_client=ios,mweb",
            "-f", "best[ext=mp4]/best",
            "--merge-output-format", "mp4",
            *cookies_args,
            "-o", out_path, url
        ]
    ]

    last_err = ""
    for cmd in strategies:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except Exception:
                pass
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
                return True, ""
            err_lines = [l.strip() for l in (res.stderr or res.stdout or "").splitlines() if l.strip()]
            if err_lines:
                last_err = err_lines[-1]
        except Exception as e:
            last_err = str(e)
    return False, last_err

def _format_ass_time(sec):
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"

def write_ass_subtitles(subs, ass_path, target_w, target_h, cfg):
    """Generates a single lightweight .ass subtitle file with styled pill background."""
    scale_factor = target_w / 1080.0
    c_size = cfg.get("caption_size", "medium")
    base_font_px = 60 if c_size == "small" else (96 if c_size == "large" else 76)
    font_size = int(base_font_px * scale_factor)

    c_color = cfg.get("caption_color", "yellow")
    r, g, b = COLOR_RGB_MAP.get(c_color, (255, 230, 0))
    primary_ass = f"&H00{b:02X}{g:02X}{r:02X}"

    c_pos = cfg.get("caption_position", "bottom")
    align = 8 if c_pos == "top" else (5 if c_pos == "center" else 2)
    margin_v = int((340 if c_pos == "top" else (0 if c_pos == "center" else 360)) * scale_factor)
    box_pad = max(12, int(20 * scale_factor))

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {target_w}",
        f"PlayResY: {target_h}",
        "WrapStyle: 1",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,DejaVu Sans,{font_size},{primary_ass},{primary_ass},&H00000000,&HD2000000,-1,0,0,0,100,100,0,0,3,{box_pad},0,{align},40,40,{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    ]
    for s in subs:
        txt = (s.get("text") or "").strip().upper().replace("\n", " ").replace("{", "(").replace("}", ")")
        if not txt:
            continue
        st = max(0.0, float(s.get("start", 0.0)))
        en = max(st + 0.15, float(s.get("end", st + 0.5)))
        lines.append(f"Dialogue: 0,{_format_ass_time(st)},{_format_ass_time(en)},Default,,0,0,0,,{txt}")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def render_cuts_with_ffmpeg(cut_specs, audio_path, out_path, total_dur, target_w, target_h, bitrate, cfg, subs=None, hook_title=""):
    """
    High-speed native FFmpeg renderer (~15-30x faster than Python frame-by-frame MoviePy).
    Handles aspect-crop, alternating punch-zoom, DaVinci/Vivid/Dark color grading,
    progress bar, hook banner overlay, and word-synced subtitle PNG overlays in C/SIMD.
    """
    temp_dir = tempfile.mkdtemp(prefix="ffrender_")
    try:
        inputs = []
        fc_parts = []
        concat_labels = []

        grade_mode = cfg.get("color_grade", "cinematic")
        zoom_punch = cfg.get("zoom_punch", True)

        grade_filter = ""
        if grade_mode == "cinematic":
            grade_filter = ",eq=contrast=1.10:brightness=0.01:saturation=1.18"
        elif grade_mode == "vivid":
            grade_filter = ",eq=contrast=1.18:saturation=1.35"
        elif grade_mode == "dark":
            grade_filter = ",eq=contrast=1.14:brightness=-0.06:saturation=0.90"

        unique_paths = list({cs[0] for cs in cut_specs})
        if len(cut_specs) > 1 and len(unique_paths) == 1:
            single_path = unique_paths[0]
            max_end = max(max(0.0, float(st)) + max(0.15, float(dur)) for _, st, dur in cut_specs)
            inputs.extend(["-stream_loop", "-1", "-t", f"{max_end + 0.25:.3f}", "-i", single_path])
            fc_parts.append(
                f"[0:v]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                f"crop={target_w}:{target_h},setsar=1,fps=30,format=yuv420p{grade_filter}[src_v]"
            )
            split_outs = "".join(f"[sp{i}]" for i in range(len(cut_specs)))
            fc_parts.append(f"[src_v]split={len(cut_specs)}{split_outs}")
            for i, (_, start_t, cut_dur) in enumerate(cut_specs):
                safe_dur = max(0.15, float(cut_dur))
                safe_st = max(0.0, float(start_t))
                zoom_f = ""
                if zoom_punch and i % 2 == 1:
                    zoom_f = f",scale=trunc(iw*1.06/2)*2:trunc(ih*1.06/2)*2,crop={target_w}:{target_h},setsar=1"
                fc_parts.append(
                    f"[sp{i}]trim=start={safe_st:.3f}:duration={safe_dur:.3f},setpts=PTS-STARTPTS{zoom_f}[v{i}]"
                )
                concat_labels.append(f"[v{i}]")
            in_idx = 1
        else:
            in_idx = 0
            for i, (clip_path, start_t, cut_dur) in enumerate(cut_specs):
                safe_dur = max(0.15, float(cut_dur))
                safe_st = max(0.0, float(start_t))
                inputs.extend(["-stream_loop", "-1"])
                if safe_st > 0.01:
                    inputs.extend(["-ss", f"{safe_st:.3f}"])
                inputs.extend(["-t", f"{safe_dur:.3f}", "-i", clip_path])

                zoom_f = ""
                if zoom_punch and i % 2 == 1:
                    zoom_f = f",scale=trunc(iw*1.06/2)*2:trunc(ih*1.06/2)*2,crop={target_w}:{target_h}"

                fc_parts.append(
                    f"[{in_idx}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                    f"crop={target_w}:{target_h}{zoom_f},setsar=1,fps=30,format=yuv420p{grade_filter}[v{i}]"
                )
                concat_labels.append(f"[v{i}]")
                in_idx += 1

        if len(concat_labels) == 1:
            cur_v = "v0"
        else:
            fc_parts.append(f"{''.join(concat_labels)}concat=n={len(concat_labels)}:v=1:a=0[basev]")
            cur_v = "basev"

        # Audio input
        aud_idx = in_idx
        inputs.extend(["-i", audio_path])
        in_idx += 1

        # Progress bar overlay (pure FFmpeg)
        if cfg.get("progress_bar_enabled", True):
            scale_factor = target_w / 1080.0
            bar_h = max(14, int(14 * scale_factor))
            bar_color = cfg.get("progress_bar_color", "red")
            rgb = COLOR_RGB_MAP.get(bar_color, (255, 45, 45))
            if bar_color == "red":
                rgb = (255, 45, 45)
            bar_hex = f"{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
            fc_parts.append(f"color=c=0x282828:s={target_w}x{bar_h}:r=30:d={total_dur:.3f}[pbg]")
            fc_parts.append(f"color=c=0x{bar_hex}:s={target_w}x{bar_h}:r=30:d={total_dur:.3f}[pfg]")
            fc_parts.append(f"[pbg][pfg]overlay=x='-W+(W*t/{max(total_dur, 0.1):.3f})':y=0[pbar]")
            fc_parts.append(f"[{cur_v}][pbar]overlay=x=0:y=0:shortest=1[vpbar]")
            cur_v = "vpbar"

        # Hook banner PNG overlay
        if cfg.get("hook_enabled", True) and (hook_title or "").strip():
            hook_img, hook_y = render_hook_banner_image(
                hook_title, target_w=target_w, banner_color=cfg.get("hook_color", "red")
            )
            hook_png = os.path.join(temp_dir, "hook.png")
            hook_img.save(hook_png)
            hook_dur = min(float(cfg.get("hook_duration", 4.0)), total_dur)
            inputs.extend(["-i", hook_png])
            fc_parts.append(
                f"[{cur_v}][{in_idx}:v]overlay=x=(W-w)/2:y={hook_y}:repeatlast=1:enable='between(t,0,{hook_dur:.3f})'[vhook]"
            )
            cur_v = "vhook"
            in_idx += 1

        # Captions burned via single ASS filter (zero extra input decoders, low RAM for long videos)
        if cfg.get("captions_enabled", True) and subs:
            has_text = any((s.get("text") or "").strip() for s in subs)
            if has_text:
                ass_path = os.path.join(temp_dir, "subs.ass")
                write_ass_subtitles(subs, ass_path, target_w, target_h, cfg)
                fc_parts.append(f"[{cur_v}]ass=subs.ass[vsub]")
                cur_v = "vsub"

        fc_str = ";".join(fc_parts)

        abs_out = os.path.abspath(out_path)
        os.makedirs(os.path.dirname(abs_out), exist_ok=True)
        crf_val = "21" if target_w >= 2160 else ("24" if target_w <= 720 else "23")
        max_rate = "25000k" if target_w >= 2160 else ("5000k" if target_w <= 720 else "8000k")
        buf_sz = "50000k" if target_w >= 2160 else ("10000k" if target_w <= 720 else "16000k")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            *inputs,
            "-filter_complex", fc_str,
            "-map", f"[{cur_v}]",
            "-map", f"{aud_idx}:a",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-crf", crf_val, "-maxrate", max_rate, "-bufsize", buf_sz,
            "-pix_fmt", "yuv420p", "-r", "30",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{total_dur:.3f}",
            "-threads", "0",
            "-movflags", "+faststart",
            abs_out
        ]
        res = subprocess.run(cmd, cwd=temp_dir, capture_output=True, text=True)
        if res.returncode != 0:
            err_tail = "\n".join((res.stderr or "").splitlines()[-15:])
            raise RuntimeError(f"FFmpeg render failed (code {res.returncode}): {err_tail}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def build_video():
    base_dir = os.environ.get("WORKSPACE_DIR", BASE_DIR)
    cfg = load_edit_config(base_dir)
    target_w, target_h, bitrate, quality_label = get_export_resolution_and_bitrate()
    print(f"🎬 Studio Master Export Mode: {quality_label} -> Canvas: {target_w}x{target_h} @ {bitrate}")
    print(f"🎛️ Edit Config: Grade={cfg['color_grade']}, Captions={cfg['captions_enabled']}({cfg['caption_color']}/{cfg['caption_size']}), Hook={cfg['hook_enabled']}, BGM={cfg['bgm_enabled']}({cfg['bgm_volume']})")

    audio_path = os.path.join(base_dir, "audio", "voiceover.mp3")
    bgm_path = os.path.join(base_dir, "audio", "bgm.mp3")
    subs_path = os.path.join(base_dir, "audio", "subs.json")
    meta_path = os.path.join(base_dir, "metadata.json")
    out_path = os.path.join(base_dir, "Export", "final_video.mp4")

    total_dur = max(0.5, probe_video_duration(audio_path))

    vids = sorted(glob.glob(os.path.join(base_dir, "videos", "*.mp4")))
    if not vids:
        vids = sorted([
            f for f in glob.glob(os.path.join(base_dir, "Raw video", "*.*"))
            if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
        ])
    if not vids:
        raise FileNotFoundError("No video clips found! Please upload a clip or paste a valid YouTube link.")

    cut_pace = cfg.get("cut_pace", "normal")
    cut_specs = []
    if len(vids) == 1:
        src_dur = probe_video_duration(vids[0])
        pace_sec = 1.6 if cut_pace == "fast" else (5.0 if cut_pace == "slow" else 3.0)
        num_cuts = min(8, max(3, int(total_dur // pace_sec)))
        per_dur = total_dur / num_cuts
        usable_start = min(2.0, src_dur * 0.1) if src_dur > per_dur * 1.5 else 0.0
        usable_end = max(usable_start, src_dur - per_dur)
        starts = np.linspace(usable_start, usable_end, num_cuts)
        for st in starts:
            cut_specs.append((vids[0], float(st) if src_dur > per_dur + 0.2 else 0.0, per_dur))
    else:
        per_dur = total_dur / max(1, len(vids))
        for vp in vids:
            cut_specs.append((vp, 0.0, per_dur))

    # Fast native FFmpeg audio mixing (avoids slow MoviePy frame/sample loops)
    tmp_aud_dir = tempfile.mkdtemp(prefix="ffaud_")
    mixed_audio_path = os.path.join(tmp_aud_dir, "mixed_audio.m4a")
    render_audio_path = audio_path
    try:
        if cfg.get("bgm_enabled", True):
            bgm_vol = float(cfg.get("bgm_volume", 0.12))
            if os.path.exists(bgm_path):
                res_mix = subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", audio_path, "-stream_loop", "-1", "-i", bgm_path,
                    "-filter_complex",
                    f"[1:a]volume={bgm_vol:.3f}[b];[0:a][b]amix=inputs=2:duration=first:dropout_transition=1[outa]",
                    "-map", "[outa]", "-t", f"{total_dur:.3f}",
                    "-c:a", "aac", "-b:a", "192k", mixed_audio_path
                ], capture_output=True, text=True)
            else:
                bed_vol = max(0.01, min(0.20, 0.05 * (bgm_vol / 0.12)))
                res_mix = subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", audio_path, "-f", "lavfi", "-i", f"sine=frequency=55:sample_rate=44100:duration={total_dur:.3f}",
                    "-filter_complex",
                    f"[1:a]volume={bed_vol:.3f}[b];[0:a][b]amix=inputs=2:duration=first[outa]",
                    "-map", "[outa]", "-t", f"{total_dur:.3f}",
                    "-c:a", "aac", "-b:a", "192k", mixed_audio_path
                ], capture_output=True, text=True)
            if res_mix.returncode == 0 and os.path.exists(mixed_audio_path):
                render_audio_path = mixed_audio_path

        hook_title = ""
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            hook_title = meta.get("title", "")

        subs = []
        if os.path.exists(subs_path):
            with open(subs_path, "r", encoding="utf-8") as sf:
                subs = json.load(sf)

        print("⚡ Rendering video with high-speed native FFmpeg pipeline...")
        render_cuts_with_ffmpeg(
            cut_specs=cut_specs,
            audio_path=render_audio_path,
            out_path=out_path,
            total_dur=total_dur,
            target_w=target_w,
            target_h=target_h,
            bitrate=bitrate,
            cfg=cfg,
            subs=subs,
            hook_title=hook_title
        )
    finally:
        shutil.rmtree(tmp_aud_dir, ignore_errors=True)

    print(f"STUDIO MASTER EDIT READY AT {target_w}x{target_h}: {out_path}")

if __name__ == "__main__":
    build_video()
