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

# Resolution, Aspect Ratio & Quality Detector
def _dims_for_quality(q_mode, aspect_ratio):
    ar = (aspect_ratio or "9:16").strip()
    if q_mode == "4k":
        short_s, br, tag = 2160, "35000k", "4K Ultra HD"
    elif q_mode == "720p":
        short_s, br, tag = 720, "5000k", "720p Turbo Fast"
    else:
        short_s, br, tag = 1080, "14000k", "1080p Full HD"

    if ar == "1:1":
        return short_s, short_s, br, f"{tag} Square (1:1 {short_s}x{short_s})"
    elif ar == "16:9":
        w, h = (3840, 2160) if short_s >= 2160 else ((1280, 720) if short_s <= 720 else (1920, 1080))
        return w, h, br, f"{tag} Widescreen (16:9 {w}x{h})"
    else:
        w, h = (2160, 3840) if short_s >= 2160 else ((720, 1280) if short_s <= 720 else (1080, 1920))
        return w, h, br, f"{tag} ({w}x{h})"


def get_export_resolution_and_bitrate(raw_dir=None, aspect_ratio=None):
    mode = os.environ.get("EXPORT_QUALITY", "auto").strip().lower()
    if aspect_ratio is None:
        ws_dir = os.environ.get("WORKSPACE_DIR", BASE_DIR)
        try:
            aspect_ratio = load_edit_config(ws_dir).get("aspect_ratio", "9:16")
        except Exception:
            aspect_ratio = "9:16"

    if mode in ("4k", "1080p", "720p"):
        w, h, br, desc = _dims_for_quality(mode, aspect_ratio)
        if mode == "4k" and aspect_ratio == "9:16":
            desc = "4K Ultra HD (Forced 2160x3840 @ 35 Mbps)"
        elif mode == "1080p" and aspect_ratio == "9:16":
            desc = "1080p Full HD (Forced 1080x1920 @ 14 Mbps)"
        elif mode == "720p" and aspect_ratio == "9:16":
            desc = "720p Turbo Fast (720x1280 @ 5 Mbps)"
        return w, h, br, desc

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
        w, h, br, desc = _dims_for_quality("4k", aspect_ratio)
        if aspect_ratio == "9:16":
            desc = "Auto (4K Detected: 2160x3840 @ 35 Mbps)"
        return w, h, br, desc
    else:
        w, h, br, desc = _dims_for_quality("1080p", aspect_ratio)
        if aspect_ratio == "9:16":
            desc = "Auto (1080p Full HD: 1080x1920 @ 14 Mbps)"
        return w, h, br, desc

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

FONT_PROFILES = {
    "impact_bold": {
        "pil": ["impact.ttf", "ARIALNB.TTF", "LiberationSansNarrow-Bold.ttf", "DejaVuSansCondensed-Bold.ttf", "FreeSansBold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"],
        "ass_win": "Impact",
        "ass_lin": "DejaVu Sans",
        "scale_x": 86,
        "spacing": 0,
    },
    "clean_sans": {
        "pil": ["arialbd.ttf", "calibrib.ttf", "LiberationSans-Bold.ttf", "FreeSansBold.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"],
        "ass_win": "Arial",
        "ass_lin": "Liberation Sans",
        "scale_x": 100,
        "spacing": 0,
    },
    "editorial_serif": {
        "pil": ["georgiab.ttf", "georgia.ttf", "timesbd.ttf", "times.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf", "FreeSerifBold.ttf"],
        "ass_win": "Georgia",
        "ass_lin": "DejaVu Serif",
        "scale_x": 100,
        "spacing": 0,
    },
    "heavy_pop": {
        "pil": ["ariblk.ttf", "impact.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf"],
        "ass_win": "Arial Black",
        "ass_lin": "DejaVu Sans",
        "scale_x": 112,
        "spacing": 1,
    },
}


def resolve_pil_font(font_family="impact_bold", font_size=54):
    """Loads the closest installed TrueType font for PIL banners/captions on Windows & Linux."""
    key = font_family if font_family in FONT_PROFILES else "impact_bold"
    candidates = FONT_PROFILES[key]["pil"] + ["arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]
    search_dirs = [
        "",
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/truetype/freefont",
        r"C:\Windows\Fonts",
    ]
    for name in candidates:
        for d in search_dirs:
            path = os.path.join(d, name) if d else name
            try:
                return ImageFont.truetype(path, font_size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_hook_banner_image(title_txt, target_w=1080, banner_color="red", font_family="auto", text_box_style="auto"):
    scale_factor = target_w / 1080.0
    clean_title = title_txt.split("#")[0].strip()[:34].upper()
    if not clean_title:
        clean_title = "MUST WATCH"
    rgb = COLOR_RGB_MAP.get(banner_color, (220, 20, 40))
    if banner_color == "red":
        rgb = (220, 20, 40)
    font_size = int(54 * scale_factor)
    fam = font_family if font_family in FONT_PROFILES else "impact_bold"
    font = resolve_pil_font(fam, font_size)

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
    if text_box_style == "outline_shadow":
        for dx, dy in [(-3, -3), (3, -3), (-3, 3), (3, 3), (0, 4)]:
            draw.text((x + dx, y + dy), clean_title, font=font, fill=(0, 0, 0, 255))
        draw.text((x, y), clean_title, font=font, fill=(255, 255, 255, 255))
    else:
        fill_rgba = (18, 18, 22, 225) if text_box_style == "dark_pill" else (rgb[0], rgb[1], rgb[2], 235)
        draw.rounded_rectangle(
            [x - pad_x, y - pad_y, x + tw + pad_x, y + th + int(20 * scale_factor)],
            radius=radius,
            fill=fill_rgba,
            outline=(255, 255, 255, 255),
            width=outline_w
        )
        draw.text((x, y), clean_title, font=font, fill=(255, 255, 255, 255))
    y_pos = int(170 * scale_factor)
    return img, y_pos

def make_hook_banner(title_txt, total_dur, target_w=1080, target_h=1920, banner_color="red", hook_dur=4.0, font_family="auto", text_box_style="auto"):
    img, y_pos = render_hook_banner_image(
        title_txt, target_w=target_w, banner_color=banner_color,
        font_family=font_family, text_box_style=text_box_style
    )
    return ImageClip(np.array(img)).set_start(0).set_duration(min(float(hook_dur), total_dur)).set_position(("center", y_pos))

def render_caption_image(txt, target_w=1080, caption_color="yellow", caption_size="medium", font_family="auto", text_box_style="auto"):
    scale_factor = target_w / 1080.0
    base_font_px = 64 if caption_size == "small" else (104 if caption_size == "large" else 82)
    font_size = int(base_font_px * scale_factor)
    fam = font_family if font_family in FONT_PROFILES else "impact_bold"
    font = resolve_pil_font(fam, font_size)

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
    if text_box_style != "outline_shadow":
        draw.rounded_rectangle(
            [x - pad_x, y - pad_y, x + tw + pad_x, y + th + int(24 * scale_factor)],
            radius=radius,
            fill=(0, 0, 0, 210)
        )
    else:
        for dx, dy in [(-3, -3), (3, -3), (-3, 3), (3, 3)]:
            draw.text((x + dx, y + dy), txt_upper, font=font, fill=(0, 0, 0, 255))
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
    Resilient yt-dlp downloader with Instagram public fallback + YouTube player_client fallbacks
    and optional cookies.txt support for cloud deployments.
    Returns (success: bool, error_message: str).
    """
    raw_u = str(url or "").strip()
    if ("instagram.com" in raw_u.lower()) or ("instagr.am" in raw_u.lower()):
        vid_ok, _, err = download_instagram_reel(raw_u, out_path, out_audio_path=None, base_dir=base_dir)
        if vid_ok:
            return True, ""
        return False, err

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


def _normalize_social_url(url):
    """Resolves /share/reel/... redirects and strips tracking query params on Instagram URLs."""
    import re, requests
    from urllib.parse import urlparse, urlunparse
    u = str(url or "").strip()
    if not u.startswith("http"):
        return u
    if "instagram.com" in u or "instagr.am" in u:
        if "/share/" in u:
            req_hdrs = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36"
            }
            for method in (requests.get, requests.head):
                try:
                    kw = {"allow_redirects": True, "timeout": 8, "headers": req_hdrs}
                    if method is requests.get:
                        kw["stream"] = True
                    r = method(u, **kw)
                    final_u = getattr(r, "url", "")
                    if method is requests.get:
                        r.close()
                    if final_u and "instagram.com" in final_u and "/share/" not in final_u:
                        u = final_u
                        break
                except Exception:
                    continue
        p = urlparse(u)
        m_aud = re.search(r"/reels/audio/(\d+)", p.path)
        if m_aud:
            return f"https://www.instagram.com/reels/audio/{m_aud.group(1)}/"
        m = re.search(r"/(reel|reels|p|tv)/([A-Za-z0-9_-]+)", p.path)
        if m:
            kind = "reel" if m.group(1) == "reels" else m.group(1)
            return f"https://www.instagram.com/{kind}/{m.group(2)}/"
        return urlunparse((p.scheme, p.netloc, p.path, "", "", ""))
    return u


def _unescape_ig_payload(raw_txt):
    import html as html_lib
    txt = str(raw_txt or "")
    for src, dst in [
        ("\\\\u0026", "&"), ("\\u0026", "&"),
        ("\\\\u002F", "/"), ("\\u002F", "/"), ("\\u002f", "/"),
        ("\\\\u0025", "%"), ("\\u0025", "%"),
        ("\\\\/", "/"), ("\\/", "/"),
    ]:
        txt = txt.replace(src, dst)
    return html_lib.unescape(txt)


def _extract_ig_song_hint(body, oembed_json=None):
    """Extracts probable song/track title & artist from Instagram embed, JSON/GraphQL, or oEmbed HTML."""
    import re
    candidates = []

    # Modern IG JSON: music_asset_info { title, display_artist }
    mai_m = re.search(r'"music_asset_info"\s*:\s*\{([^}]{1,500})\}', body)
    if mai_m:
        blk = mai_m.group(1)
        t_m = re.search(r'"title"\s*:\s*"([^"]{2,90})"', blk)
        a_m = re.search(r'"display_artist"\s*:\s*"([^"]{2,60})"', blk)
        if t_m:
            sn = t_m.group(1).strip()
            an = a_m.group(1).strip() if a_m else ""
            if "original audio" not in sn.lower():
                candidates.append(f"{sn} {an}".strip())

    # Modern IG JSON: original_sound_info { original_audio_title, ig_artist { username } }
    osi_m = re.search(r'"original_sound_info"\s*:\s*\{([^}]{1,500})"', body) or re.search(r'"original_sound_info"\s*:\s*\{([^}]{1,500})\}', body)
    if osi_m:
        blk = osi_m.group(1)
        ot_m = re.search(r'"original_audio_title"\s*:\s*"([^"]{2,90})"', blk)
        if ot_m and "original audio" not in ot_m.group(1).lower():
            candidates.append(ot_m.group(1).strip())

    song_m = re.search(r'"song_name"\s*:\s*"([^"]{2,90})"', body)
    art_m = re.search(r'"display_artist"\s*:\s*"([^"]{2,60})"|"artist_name"\s*:\s*"([^"]{2,60})"', body)
    if song_m:
        song_n = song_m.group(1).strip()
        art_n = ((art_m.group(1) or art_m.group(2)) if art_m else "").strip()
        if "original audio" not in song_n.lower():
            candidates.append(f"{song_n} {art_n}".strip())

    orig_m = re.search(r'"original_audio_title"\s*:\s*"([^"]{2,90})"', body)
    if orig_m and "original audio" not in orig_m.group(1).lower():
        candidates.append(orig_m.group(1).strip())

    aud_lbl = re.search(r'class="[^"]*Audio[^"]*"[^>]*>([^<]{3,80})<', body)
    if aud_lbl and "original audio" not in aud_lbl.group(1).lower():
        candidates.append(aud_lbl.group(1).strip())

    # Audio tag in og:title / meta description (e.g. "Song · Artist")
    og_t = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']', body)
    if og_t:
        ot = og_t.group(1).strip()
        if "·" in ot and "instagram" not in ot.lower():
            candidates.append(ot.replace("·", " "))

    if isinstance(oembed_json, dict):
        t = (oembed_json.get("title") or "").strip()
        a = (oembed_json.get("author_name") or "").strip()
        if t and len(t) >= 4 and "instagram" not in t.lower():
            clean_t = re.sub(r"#\S+", "", t).strip()[:65]
            if len(clean_t) >= 4:
                candidates.append(f"{clean_t} {a}".strip())

    for c in candidates:
        cleaned = re.sub(r"\s+", " ", re.sub(r"[\r\n\"']+", " ", c)).strip()
        if len(cleaned) >= 4:
            return cleaned[:80]
    return ""


def _fetch_itunes_preview_audio(query_str, out_audio_path):
    """
    Fast, zero-bot-wall official iTunes Search API fallback (30s studio-quality AAC -> MP3).
    Ideal for cloud servers where YouTube/Instagram block datacenter IPs.
    """
    import requests
    q = re.sub(r"\s+", " ", re.sub(r"#\S+", "", str(query_str or ""))).strip()
    if not q or not out_audio_path:
        return False
    try:
        r = requests.get(
            "https://itunes.apple.com/search",
            params={"term": q, "media": "music", "entity": "song", "limit": 5},
            timeout=10
        )
        if r.status_code != 200:
            return False
        results = (r.json() or {}).get("results") or []
        for item in results:
            prev_u = (item.get("previewUrl") or "").strip()
            if not prev_u.startswith("http"):
                continue
            tmp_m4a = out_audio_path + ".itunes.m4a"
            try:
                ar = requests.get(prev_u, stream=True, timeout=15)
                if ar.status_code == 200:
                    with open(tmp_m4a, "wb") as f:
                        for ch in ar.iter_content(chunk_size=65536):
                            if ch:
                                f.write(ch)
                    if os.path.exists(tmp_m4a) and os.path.getsize(tmp_m4a) > 2000:
                        conv = subprocess.run([
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-i", tmp_m4a, "-vn", "-ac", "2", "-ar", "44100",
                            "-c:a", "libmp3lame", "-b:a", "192k", out_audio_path
                        ], capture_output=True, timeout=20)
                        if conv.returncode == 0 and os.path.exists(out_audio_path) and os.path.getsize(out_audio_path) > 1000:
                            track_name = item.get("trackName") or q
                            artist_name = item.get("artistName") or ""
                            print(f"🎵 Matched studio audio via Music Catalog: '{track_name}' ({artist_name})")
                            return True
            finally:
                if os.path.exists(tmp_m4a):
                    try: os.remove(tmp_m4a)
                    except Exception: pass
    except Exception:
        pass
    return False


def _fetch_instagram_public_media(url, out_video_path, ua, out_audio_path=None):
    """
    Multi-endpoint Instagram embed, JSON/GraphQL, CDN audio/video & oEmbed song extractor.
    Returns (vid_ok: bool, aud_ok: bool, song_hint: str, err_msg: str).
    """
    import re, html as html_lib, requests
    m = re.search(r"/(reel|reels|p|tv)/([A-Za-z0-9_-]+)", url)
    m_aud = re.search(r"/reels/audio/(\d+)", url)
    if not m and not m_aud:
        return False, False, "", "Unrecognized Instagram URL format"

    endpoints = []
    if m:
        kind = "reel" if m.group(1) == "reels" else m.group(1)
        code = m.group(2)
        endpoints = [
            f"https://www.instagram.com/{kind}/{code}/embed/captioned/",
            f"https://www.instagram.com/p/{code}/embed/captioned/",
            f"https://www.instagram.com/{kind}/{code}/embed/",
            f"https://www.instagram.com/{kind}/{code}/?__a=1&__d=dis",
            f"https://www.instagram.com/{kind}/{code}/",
        ]
    elif m_aud:
        endpoints = [url, f"https://www.instagram.com/reels/audio/{m_aud.group(1)}/?__a=1&__d=dis"]

    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.instagram.com/",
    }

    vid_ok = False
    aud_ok = False
    song_hint = ""

    for eu in endpoints:
        try:
            resp = requests.get(eu, headers=headers, timeout=15)
            if resp.status_code != 200 or not resp.text:
                continue
            body = _unescape_ig_payload(resp.text)
            if not song_hint:
                song_hint = _extract_ig_song_hint(body)

            # 1) Try direct video stream candidates
            if not vid_ok:
                v_matches = []
                v_matches.extend(re.findall(r'<meta[^>]+property=["\']og:video(?::secure_url)?["\'][^>]+content=["\']([^"\']+)["\']', body))
                v_matches.extend(re.findall(r'"playable_url_quality_hd"\s*:\s*"([^"]+)"', body))
                v_matches.extend(re.findall(r'"playable_url"\s*:\s*"([^"]+)"', body))
                v_matches.extend(re.findall(r'"video_url"\s*:\s*"([^"]+)"', body))
                v_matches.extend(re.findall(r'"fallbackUrl"\s*:\s*"([^"]+)"', body))
                v_matches.extend(re.findall(r'"video_versions"\s*:\s*\[\s*\{[^}]*"url"\s*:\s*"([^"]+)"', body))
                v_matches.extend(re.findall(r'<video[^>]+src=["\']([^"\']+)["\']', body))
                v_matches.extend(re.findall(r'"url"\s*:\s*"(https://[^"]*(?:scontent|cdninstagram|fbcdn)[^"]*\.mp4[^"]*)"', body))
                # DASH manifest BaseURLs (video AdaptationSet)
                for dash_v in re.findall(r'contentType="video".*?<BaseURL>(https://[^<]+)</BaseURL>', body, flags=re.S):
                    v_matches.append(dash_v)
                for raw_v in v_matches:
                    vid_url = html_lib.unescape(raw_v).strip()
                    if not vid_url.startswith("http"):
                        continue
                    try:
                        vr = requests.get(vid_url, headers=headers, stream=True, timeout=30)
                        if vr.status_code == 200:
                            with open(out_video_path, "wb") as f:
                                for chunk in vr.iter_content(chunk_size=65536):
                                    if chunk:
                                        f.write(chunk)
                            if os.path.exists(out_video_path) and os.path.getsize(out_video_path) > 5000:
                                vid_ok = True
                                break
                    except Exception:
                        continue

            # 2) Try direct Instagram CDN audio asset URLs (works even when video failed or for /reels/audio/)
            if not vid_ok and not aud_ok and out_audio_path:
                a_matches = []
                a_matches.extend(re.findall(r'"progressive_download_url"\s*:\s*"([^"]+)"', body))
                a_matches.extend(re.findall(r'"fast_start_progressive_download_url"\s*:\s*"([^"]+)"', body))
                a_matches.extend(re.findall(r'"audio_src"\s*:\s*"([^"]+)"', body))
                a_matches.extend(re.findall(r'"audio_url"\s*:\s*"([^"]+)"', body))
                for dash_a in re.findall(r'contentType="audio".*?<BaseURL>(https://[^<]+)</BaseURL>', body, flags=re.S):
                    a_matches.append(dash_a)
                for raw_a in a_matches:
                    aud_url = html_lib.unescape(raw_a).strip()
                    if not aud_url.startswith("http"):
                        continue
                    tmp_raw_a = out_audio_path + ".raw_dl"
                    try:
                        ar = requests.get(aud_url, headers=headers, stream=True, timeout=25)
                        if ar.status_code == 200:
                            with open(tmp_raw_a, "wb") as f:
                                for chunk in ar.iter_content(chunk_size=65536):
                                    if chunk:
                                        f.write(chunk)
                            if os.path.exists(tmp_raw_a) and os.path.getsize(tmp_raw_a) > 1000:
                                r_conv = subprocess.run([
                                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                                    "-i", tmp_raw_a, "-vn", "-ac", "2", "-ar", "44100",
                                    "-c:a", "libmp3lame", "-b:a", "192k", out_audio_path
                                ], capture_output=True, timeout=30)
                                if r_conv.returncode == 0 and os.path.exists(out_audio_path) and os.path.getsize(out_audio_path) > 500:
                                    aud_ok = True
                                    break
                    except Exception:
                        pass
                    finally:
                        if os.path.exists(tmp_raw_a):
                            try: os.remove(tmp_raw_a)
                            except Exception: pass

            if vid_ok or aud_ok:
                return vid_ok, aud_ok, song_hint, ""
        except Exception:
            continue

    # 3) Check official oEmbed endpoint for song/reel title fallback if needed
    if not song_hint:
        try:
            oe = requests.get(
                "https://www.instagram.com/api/v1/oembed/",
                params={"url": url}, headers=headers, timeout=10
            )
            if oe.status_code == 200:
                song_hint = _extract_ig_song_hint("", oembed_json=oe.json())
        except Exception:
            pass

    return False, False, song_hint, "Instagram login/IP wall on server — try typing Song Name in Music search or upload .mp3/.mp4"


def _fetch_instagram_embed_mp4(url, out_video_path, ua):
    """Backward-compatible wrapper around `_fetch_instagram_public_media`."""
    vid_ok, _, _, err = _fetch_instagram_public_media(url, out_video_path, ua)
    return vid_ok, err


def download_instagram_reel(url, out_video_path, out_audio_path=None, base_dir=None):
    """
    Fetches BOTH Reference video (for style/cut/font analysis) AND extracts its song cleanly.
    Supports Instagram links (including /share/reel/, /reels/audio/, GraphQL/embed, & song-hint search fallback),
    YouTube/Shorts links, direct .mp3/.mp4 URLs, and `ytsearch1:` song queries.
    Returns (vid_ok: bool, aud_ok: bool, err_msg: str).
    """
    raw_in = str(url or "").strip()
    is_search = raw_in.startswith("ytsearch")
    if not raw_in or (not raw_in.startswith("http") and not is_search):
        return False, False, "Invalid URL or search query"
    url = raw_in if is_search else _normalize_social_url(raw_in)

    search_dirs = [d for d in [base_dir, BASE_DIR, SCRIPT_DIR] if d]
    cookies_args = []
    for d in search_dirs:
        cp = os.path.join(d, "cookies.txt")
        if os.path.exists(cp):
            cookies_args = ["--cookies", cp]
            break

    os.makedirs(os.path.dirname(os.path.abspath(out_video_path)), exist_ok=True)
    if out_audio_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_audio_path)), exist_ok=True)

    ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    lower_u = url.lower()
    is_yt = is_search or ("youtube.com" in lower_u) or ("youtu.be" in lower_u)
    is_ig = ("instagram.com" in lower_u) or ("instagr.am" in lower_u)
    is_ig_audio_only = is_ig and ("/reels/audio/" in lower_u)

    vid_ok = False
    aud_ok = False
    song_hint = ""
    last_err = ""

    if not is_search and not is_ig_audio_only:
        if is_yt:
            strategies = [
                [
                    "yt-dlp", "--no-playlist", "--geo-bypass",
                    "--extractor-args", "youtube:player_client=android,tv_embedded,web",
                    "-f", "best[ext=mp4]/bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best",
                    "--merge-output-format", "mp4",
                    *cookies_args, "-o", out_video_path, url
                ],
                [
                    "yt-dlp", "--no-playlist", "--geo-bypass",
                    "--extractor-args", "youtube:player_client=ios,mweb",
                    "-f", "best[ext=mp4]/best",
                    *cookies_args, "-o", out_video_path, url
                ]
            ]
        elif is_ig:
            strategies = [
                [
                    "yt-dlp", "--no-playlist", "--geo-bypass",
                    "--user-agent", ua,
                    "--add-header", "Referer:https://www.instagram.com/",
                    "-f", "best[ext=mp4]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best",
                    "--merge-output-format", "mp4",
                    *cookies_args, "-o", out_video_path, url
                ],
                [
                    "yt-dlp", "--no-playlist", "--geo-bypass",
                    "--user-agent", "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1",
                    "-f", "best/mp4",
                    *cookies_args, "-o", out_video_path, url
                ]
            ]
        else:
            strategies = [[
                "yt-dlp", "--no-playlist", "--geo-bypass", "--user-agent", ua,
                "-f", "best[ext=mp4]/best", "--merge-output-format", "mp4",
                *cookies_args, "-o", out_video_path, url
            ]]

        for cmd in strategies:
            if os.path.exists(out_video_path):
                try: os.remove(out_video_path)
                except Exception: pass
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if res.returncode == 0 and os.path.exists(out_video_path) and os.path.getsize(out_video_path) > 1000:
                    vid_ok = True
                    break
                err_lines = [l.strip() for l in (res.stderr or res.stdout or "").splitlines() if l.strip()]
                if err_lines:
                    last_err = err_lines[-1]
            except Exception as e:
                last_err = str(e)

    # Fallback: public Instagram multi-endpoint embed/JSON/audio/song-hint extractor
    if not vid_ok and is_ig:
        emb_v_ok, emb_a_ok, song_hint, emb_err = _fetch_instagram_public_media(
            url, out_video_path, ua, out_audio_path=out_audio_path
        )
        if emb_v_ok:
            vid_ok = True
        if emb_a_ok:
            aud_ok = True
        if not (vid_ok or aud_ok) and emb_err:
            last_err = f"{last_err} | {emb_err}".strip(" |")

    # Extract song cleanly from downloaded video in <0.3s via FFmpeg
    if vid_ok and out_audio_path and not aud_ok:
        try:
            if os.path.exists(out_audio_path):
                os.remove(out_audio_path)
            ext_res = subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", out_video_path, "-vn", "-ac", "2", "-ar", "44100",
                "-c:a", "libmp3lame", "-b:a", "192k", out_audio_path
            ], capture_output=True, text=True, timeout=30)
            if ext_res.returncode == 0 and os.path.exists(out_audio_path) and os.path.getsize(out_audio_path) > 500:
                aud_ok = True
        except Exception as e:
            last_err = last_err or str(e)

    # Audio-only / YouTube audio / SoundCloud / ytsearch + iTunes fallback
    if not aud_ok and out_audio_path:
        audio_candidates = []
        itunes_q = ""
        if is_search:
            q_clean = raw_in.replace("ytsearch1:", "").replace("ytsearch:", "").strip()
            itunes_q = q_clean
            audio_candidates.append((url, ["--extractor-args", "youtube:player_client=tv_embedded,android,ios"]))
            if q_clean:
                audio_candidates.append((f"scsearch1:{q_clean}", []))
        elif is_ig and song_hint:
            itunes_q = song_hint
            print(f"🎵 Extracted Reel track hint '{song_hint}' -> fetching audio match...")
            audio_candidates.append((f"ytsearch1:{song_hint} audio", ["--extractor-args", "youtube:player_client=tv_embedded,android,ios"]))
            audio_candidates.append((f"scsearch1:{song_hint}", []))
        elif not (is_ig and ("login" in last_err.lower() or "rate" in last_err.lower())):
            extra = ["--extractor-args", "youtube:player_client=tv_embedded,android,ios"] if is_yt else []
            audio_candidates.append((url, extra))

        stem = os.path.splitext(out_audio_path)[0]
        for cand_target, cand_extra in audio_candidates:
            if aud_ok:
                break
            try:
                for old_f in glob.glob(f"{stem}.*"):
                    try: os.remove(old_f)
                    except Exception: pass

                cmd_a = [
                    "yt-dlp", "--no-playlist", "--geo-bypass", "--user-agent", ua,
                    *cand_extra,
                    "-f", "bestaudio[ext=m4a]/bestaudio/best",
                    "-x", "--audio-format", "mp3", *cookies_args,
                    "-o", f"{stem}.%(ext)s", cand_target
                ]
                res_a = subprocess.run(cmd_a, capture_output=True, text=True, timeout=45)
                if os.path.exists(out_audio_path) and os.path.getsize(out_audio_path) > 500:
                    aud_ok = True
                    break
                for cand in glob.glob(f"{stem}.*"):
                    if cand != out_audio_path and os.path.getsize(cand) > 500:
                        r_conv = subprocess.run([
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-i", cand, "-vn", "-ac", "2", "-ar", "44100",
                            "-c:a", "libmp3lame", "-b:a", "192k", out_audio_path
                        ], capture_output=True, timeout=30)
                        if r_conv.returncode == 0 and os.path.exists(out_audio_path) and os.path.getsize(out_audio_path) > 500:
                            aud_ok = True
                            break
                if not aud_ok and not last_err:
                    err_lines = [l.strip() for l in (res_a.stderr or res_a.stdout or "").splitlines() if l.strip()]
                    if err_lines:
                        last_err = err_lines[-1]
            except Exception as e:
                last_err = last_err or str(e)

        # Zero-bot-wall studio preview fallback for song searches or IG reels with extracted song hint
        if not aud_ok and itunes_q:
            if _fetch_itunes_preview_audio(itunes_q, out_audio_path):
                aud_ok = True
                last_err = ""

    # Human-friendly error cleanup (never show raw CLI flags or github wiki links to creators)
    if not (vid_ok or aud_ok) and last_err:
        low_e = last_err.lower()
        if any(k in low_e for k in ["sign in", "cookies", "bot", "login", "rate-limit", "401", "403"]):
            last_err = "Platform security wall on cloud server — try Built-in Music below or upload your .mp3 / .mp4"

    if (vid_ok or aud_ok):
        try:
            marker = os.path.join(os.path.dirname(os.path.abspath(out_video_path)), ".last_url")
            with open(marker, "w", encoding="utf-8") as mf:
                mf.write(url)
        except Exception:
            pass

    return vid_ok, aud_ok, last_err


def _nearest_named_color(rgb_tuple):
    palette = {k: COLOR_RGB_MAP[k] for k in ["white", "yellow", "cyan", "red", "green", "pink", "orange"]}
    best_k, best_d = "white", 1e9
    r0, g0, b0 = rgb_tuple
    for name, (r1, g1, b1) in palette.items():
        d = (r0 - r1) ** 2 + (g0 - g1) ** 2 + (b0 - b1) ** 2
        if d < best_d:
            best_d = d
            best_k = name
    return best_k


def detect_reference_text_style(ref_vid_path, num_frames=6):
    """
    Inspects sampled frames of a Reference Video with OpenCV morphology & stroke metrics
    to detect whether overlaid typography/captions exist, and extracts:
    {has_text, font_family, box_style, text_color, position, size}.
    """
    default_out = {
        "has_text": False,
        "font_family": "impact_bold",
        "box_style": "dark_pill",
        "text_color": "yellow",
        "position": "bottom",
        "size": "medium",
    }
    if not ref_vid_path or not os.path.exists(ref_vid_path):
        return default_out

    cap = cv2.VideoCapture(ref_vid_path)
    if not cap.isOpened():
        return default_out

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        dur = (n_frames / fps) if (fps > 0 and n_frames > 0) else probe_video_duration(ref_vid_path)
        dur = max(0.4, float(dur))
        ts = np.linspace(min(0.25, dur * 0.1), max(0.3, dur * 0.9), num_frames)

        aspect_ratios = []
        stroke_ratios = []
        y_centers = []
        box_heights = []
        fg_colors = []
        bg_lumas = []
        bg_stds = []
        bg_sats = []
        frames_with_text = 0

        top_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))

        for t in ts:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            small = cv2.resize(frm, (360, 640), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

            # High-contrast stroke extraction (bright letters or dark banner letters)
            tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, top_k)
            _, th_b = cv2.threshold(tophat, 42, 255, cv2.THRESH_BINARY)
            grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            _, th_g = cv2.threshold(np.clip(grad_x, 0, 255).astype(np.uint8), 55, 255, cv2.THRESH_BINARY)
            stroke_mask = cv2.bitwise_and(th_b, th_g)
            if int(np.count_nonzero(stroke_mask)) < 80:
                continue

            word_mask = cv2.morphologyEx(th_b, cv2.MORPH_CLOSE, close_k)
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(word_mask)
            frame_hit = False
            for idx in range(1, n_lbl):
                x, y, w, h, area = [int(v) for v in stats[idx]]
                if y < 40 or (y + h) > 600:
                    continue
                if w < 55 or h < 12 or h > 95 or (w / max(h, 1)) < 2.0:
                    continue

                roi_b = th_b[y:y + h, x:x + w]
                fill = float(np.count_nonzero(roi_b)) / max(1, w * h)
                if not (0.14 <= fill <= 0.72):
                    continue

                # Require at least 3 distinct glyph components horizontally in this band
                nc, _, cstats, _ = cv2.connectedComponentsWithStats(roi_b)
                valid_glyphs = [cstats[c] for c in range(1, nc) if 2 <= cstats[c][2] <= 55 and 8 <= cstats[c][3] <= 85 and cstats[c][4] >= 12]
                if len(valid_glyphs) < 3:
                    continue

                frame_hit = True
                box_heights.append(h)
                y_centers.append((y + h * 0.5) / 640.0)
                for gx, gy, gw, gh, _ in valid_glyphs:
                    aspect_ratios.append(gh / max(1.0, float(gw)))

                dist = cv2.distanceTransform(roi_b, cv2.DIST_L2, 3)
                nz_dist = dist[dist > 0]
                if nz_dist.size > 0:
                    stroke_ratios.append((float(np.percentile(nz_dist, 80)) * 2.0) / max(8.0, float(h)))

                roi_bgr = small[y:y + h, x:x + w]
                fg_px = roi_bgr[roi_b > 0]
                bg_px = roi_bgr[roi_b == 0]
                if fg_px.size > 0:
                    rgb_med = np.median(fg_px, axis=0)[::-1]  # BGR -> RGB
                    fg_colors.append(tuple(float(c) for c in rgb_med))
                if bg_px.size > 0:
                    bg_gray = gray[y:y + h, x:x + w][roi_b == 0]
                    bg_sat = hsv[y:y + h, x:x + w, 1][roi_b == 0]
                    bg_lumas.append(float(np.mean(bg_gray)))
                    bg_stds.append(float(np.std(bg_gray)))
                    bg_sats.append(float(np.mean(bg_sat)))

            if frame_hit:
                frames_with_text += 1

        if frames_with_text == 0 or not aspect_ratios:
            return default_out

        med_ar = float(np.median(aspect_ratios))
        med_stroke = float(np.median(stroke_ratios)) if stroke_ratios else 0.14
        med_h = float(np.median(box_heights))
        med_y = float(np.median(y_centers))
        med_rgb = tuple(float(np.median([c[k] for c in fg_colors])) for k in range(3)) if fg_colors else (255, 255, 255)
        med_bg_luma = float(np.median(bg_lumas)) if bg_lumas else 120.0
        med_bg_std = float(np.median(bg_stds)) if bg_stds else 40.0
        med_bg_sat = float(np.median(bg_sats)) if bg_sats else 40.0

        if med_ar >= 1.52:
            font_family = "impact_bold"
        elif med_stroke >= 0.21:
            font_family = "heavy_pop"
        elif med_ar <= 1.05 and med_stroke <= 0.125:
            font_family = "editorial_serif"
        else:
            font_family = "clean_sans"

        if med_bg_std < 28.0 and med_bg_luma < 65.0:
            box_style = "dark_pill"
        elif med_bg_std < 32.0 and med_bg_sat > 90.0:
            box_style = "color_banner"
        else:
            box_style = "outline_shadow"

        pos = "top" if med_y < 0.30 else ("bottom" if med_y > 0.65 else "center")
        sz = "large" if med_h >= 42 else ("small" if med_h <= 20 else "medium")

        return {
            "has_text": True,
            "font_family": font_family,
            "box_style": box_style,
            "text_color": _nearest_named_color(med_rgb),
            "position": pos,
            "size": sz,
        }
    finally:
        cap.release()


def apply_reference_text_style(cfg, text_style):
    """Applies extracted Reference Reel typography to edit_config across all text overlays."""
    if not text_style or not text_style.get("has_text"):
        return cfg
    updated = dict(cfg)
    if updated.get("font_family", "auto") == "auto":
        updated["font_family"] = text_style.get("font_family", "impact_bold")
    if updated.get("text_box_style", "auto") == "auto":
        updated["text_box_style"] = text_style.get("box_style", "dark_pill")
    updated["caption_color"] = text_style.get("text_color", updated.get("caption_color", "yellow"))
    updated["caption_size"] = text_style.get("size", updated.get("caption_size", "medium"))
    updated["caption_position"] = text_style.get("position", updated.get("caption_position", "bottom"))
    return updated


def analyze_reference_reel_style(ref_vid_path, max_cuts=10):
    """
    Inspects a Reference Instagram Reel / Short using fast OpenCV frame sampling:
    - Detects actual shot/scene change timestamps to match its cut rhythm.
    - Extracts color saturation/contrast mood ('vivid', 'dark', or 'cinematic').
    - Detects overlaid text & font typography via detect_reference_text_style().
    Returns dict {duration, cut_durs, avg_pace, grade_hint, text_style}.
    """
    dur = probe_video_duration(ref_vid_path)
    default_pace = 1.3 if dur <= 12 else (1.8 if dur <= 22 else 2.4)
    result = {
        "duration": dur,
        "cut_durs": None,
        "avg_pace": default_pace,
        "grade_hint": "cinematic",
        "text_style": detect_reference_text_style(ref_vid_path)
    }
    if not ref_vid_path or not os.path.exists(ref_vid_path):
        return result

    cap = cv2.VideoCapture(ref_vid_path)
    if not cap.isOpened():
        return result
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        if fps > 0 and n_frames > 0:
            dur = max(0.5, float(n_frames / fps))
            result["duration"] = dur

        step_sec = 0.25  # 4 Hz scan -> ultra fast (~0.2s total)
        sample_ts = np.arange(0.0, max(0.25, dur - 0.1), step_sec)
        prev_hist = None
        prev_gray = None
        cut_times = [0.0]
        sats = []
        lumas = []

        for t in sample_ts:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            small = cv2.resize(frm, (128, 72), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            sats.append(float(np.mean(hsv[:, :, 1])))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            lumas.append(float(np.mean(gray)))

            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None and prev_gray is not None:
                hist_diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                pix_diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray)))
                # Scene change if histogram jumps or sharp visual cut occurs (>= 0.8s after previous cut)
                if (hist_diff > 0.34 or pix_diff > 36.0) and (t - cut_times[-1]) >= 0.8:
                    cut_times.append(float(t))
            prev_hist = hist
            prev_gray = gray.astype(np.float32)

        if sats and lumas:
            avg_s = float(np.mean(sats))
            avg_l = float(np.mean(lumas))
            if avg_s > 115:
                result["grade_hint"] = "vivid"
            elif avg_l < 70:
                result["grade_hint"] = "dark"

        # Convert detected shot timestamps into clean cut durations capped to max_cuts
        if len(cut_times) >= 2:
            bounds = cut_times + [dur]
            durs = [max(0.6, bounds[i + 1] - bounds[i]) for i in range(len(bounds) - 1)]
            # Compress into <= max_cuts while preserving relative pace
            if len(durs) > max_cuts:
                avg_d = dur / max_cuts
                durs = [avg_d] * max_cuts
            result["cut_durs"] = durs
            result["avg_pace"] = float(np.mean(durs))
    finally:
        cap.release()
    return result

def _format_ass_time(sec):
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"

def write_ass_subtitles(subs, ass_path, target_w, target_h, cfg):
    """Generates a single lightweight .ass subtitle file matching font_family & text_box_style."""
    scale_factor = target_w / 1080.0
    c_size = cfg.get("caption_size", "medium")
    base_font_px = 60 if c_size == "small" else (96 if c_size == "large" else 76)
    font_size = int(base_font_px * scale_factor)

    c_color = cfg.get("caption_color", "yellow")
    r, g, b = COLOR_RGB_MAP.get(c_color, (255, 230, 0))
    primary_ass = f"&H00{b:02X}{g:02X}{r:02X}"

    fam = cfg.get("font_family", "auto")
    prof = FONT_PROFILES.get(fam, FONT_PROFILES["clean_sans"])
    ass_font = prof["ass_win"] if os.name == "nt" else prof["ass_lin"]
    scale_x = prof["scale_x"]
    spacing = prof["spacing"]

    box_style = cfg.get("text_box_style", "auto")
    if box_style == "outline_shadow":
        border_style = 1
        outline_px = max(3, int(5 * scale_factor))
        shadow_px = max(2, int(3 * scale_factor))
        back_col = "&H80000000"
    else:
        border_style = 3
        outline_px = max(12, int(20 * scale_factor))
        shadow_px = 0
        back_col = "&HD2000000"

    karaoke_on = bool(cfg.get("karaoke_highlight", True))
    sec_ass = ("&H00FFFFFF" if c_color != "white" else "&H0000E6FF") if karaoke_on else primary_ass

    c_pos = cfg.get("caption_position", "bottom")
    align = 8 if c_pos == "top" else (5 if c_pos == "center" else 2)
    if target_w >= target_h:
        margin_v = int((90 if c_pos == "top" else (0 if c_pos == "center" else 90)) * scale_factor)
    else:
        margin_v = int((340 if c_pos == "top" else (0 if c_pos == "center" else 360)) * scale_factor)

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {target_w}",
        f"PlayResY: {target_h}",
        "WrapStyle: 1",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{ass_font},{font_size},{primary_ass},{sec_ass},&H00000000,{back_col},-1,0,0,0,{scale_x},100,{spacing},0,{border_style},{outline_px},{shadow_px},{align},40,40,{margin_v},1",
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
        words = txt.split()
        if karaoke_on and len(words) > 1:
            total_cs = max(15, int(round((en - st) * 100)))
            per_cs = max(5, total_cs // len(words))
            pop_fx = r"{\t(0,80,\fscx110\fscy110)\t(80,160,\fscx100\fscy100)}"
            k_txt = pop_fx + " ".join(f"{{\\kf{per_cs}}}{w}" for w in words)
        elif karaoke_on:
            k_txt = r"{\t(0,80,\fscx110\fscy110)\t(80,160,\fscx100\fscy100)}" + txt
        else:
            k_txt = txt
        lines.append(f"Dialogue: 0,{_format_ass_time(st)},{_format_ass_time(en)},Default,,0,0,0,,{k_txt}")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


_SUBJECT_X_CACHE = {}


def detect_subject_center_x(clip_path):
    """
    Fast OpenCV Active Speaker / Subject horizontal tracker (<0.15s):
    Finds average face/salient subject X ratio in [0.15, 0.85] so 9:16 crop never cuts off off-center people.
    """
    if not clip_path or not os.path.exists(clip_path):
        return 0.5
    if clip_path in _SUBJECT_X_CACHE:
        return _SUBJECT_X_CACHE[clip_path]

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return 0.5
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        dur = (n_frames / fps) if (fps > 0 and n_frames > 0) else 4.0
        ts = np.linspace(min(0.2, dur * 0.1), max(0.3, dur * 0.85), 4)

        cascade = None
        try:
            xml_p = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(xml_p):
                cascade = cv2.CascadeClassifier(xml_p)
        except Exception:
            cascade = None

        face_xs = []
        edge_xs = []
        for t in ts:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            small = cv2.resize(frm, (240, 135), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if cascade is not None:
                faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=3, minSize=(20, 20))
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                    face_xs.append((fx + fw * 0.5) / 240.0)
                    continue
            # Fallback saliency via horizontal edge energy centroid
            edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            col_energy = np.sum(edges, axis=0)
            tot = float(np.sum(col_energy))
            if tot > 1e-3:
                cx = float(np.sum(np.arange(240) * col_energy) / tot) / 240.0
                edge_xs.append(cx)

        chosen = float(np.median(face_xs)) if face_xs else (float(np.median(edge_xs)) if edge_xs else 0.5)
        res_x = max(0.15, min(0.85, chosen))
        _SUBJECT_X_CACHE[clip_path] = res_x
        return res_x
    finally:
        cap.release()


def render_watermark_image(text, target_w=1080):
    scale_factor = target_w / 1080.0
    clean = str(text or "").strip()[:28]
    font_size = max(18, int(30 * scale_factor))
    font = resolve_pil_font("clean_sans", font_size)
    tmp = Image.new("RGBA", (10, 10))
    d0 = ImageDraw.Draw(tmp)
    bbox = d0.textbbox((0, 0), clean, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = max(10, int(18 * scale_factor)), max(6, int(10 * scale_factor))
    img = Image.new("RGBA", (tw + pad_x * 2 + 8, th + pad_y * 2 + 8), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, tw + pad_x * 2, th + pad_y * 2],
        radius=max(10, int(14 * scale_factor)),
        fill=(15, 15, 20, 175),
        outline=(255, 255, 255, 140),
        width=max(1, int(2 * scale_factor))
    )
    draw.text((pad_x, pad_y - 2), clean, font=font, fill=(255, 255, 255, 240))
    return img


def render_cta_banner_image(cta_txt, target_w=1080, accent_color="red", font_family="impact_bold"):
    scale_factor = target_w / 1080.0
    clean = str(cta_txt or "").strip()[:36].upper()
    rgb = COLOR_RGB_MAP.get(accent_color, (220, 20, 40))
    font = resolve_pil_font(font_family, max(24, int(44 * scale_factor)))
    box_h = int(120 * scale_factor)
    img = Image.new("RGBA", (target_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), clean, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = (target_w - tw) // 2, (box_h - th) // 2
    pad_x, pad_y = int(28 * scale_factor), int(14 * scale_factor)
    draw.rounded_rectangle(
        [x - pad_x, y - pad_y, x + tw + pad_x, y + th + pad_y],
        radius=int(20 * scale_factor),
        fill=(rgb[0], rgb[1], rgb[2], 235),
        outline=(255, 255, 255, 255),
        width=max(2, int(3 * scale_factor))
    )
    draw.text((x, y), clean, font=font, fill=(255, 255, 255, 255))
    return img


def apply_timeline_overrides(base_dir, raw_clips):
    """
    Applies user clip order, start/end trim bounds, and disabled flags from timeline_overrides.json.
    Returns (ordered_paths, trims_dict) where trims_dict maps clip_path -> (start_sec, end_sec_or_None).
    """
    ov_path = os.path.join(base_dir, "timeline_overrides.json")
    if not os.path.exists(ov_path):
        return raw_clips, {}
    try:
        ov = json.load(open(ov_path, "r", encoding="utf-8"))
    except Exception:
        return raw_clips, {}

    disabled = set(ov.get("disabled") or [])
    order = ov.get("order") or []
    trims_cfg = ov.get("trims") or {}

    by_name = {os.path.basename(p): p for p in raw_clips}
    ordered = []
    for name in order:
        if name in by_name and name not in disabled:
            ordered.append(by_name[name])
    for p in raw_clips:
        bn = os.path.basename(p)
        if p not in ordered and bn not in disabled:
            ordered.append(p)
    if not ordered:
        ordered = raw_clips

    trims_dict = {}
    for p in ordered:
        bn = os.path.basename(p)
        tr = trims_cfg.get(bn)
        if isinstance(tr, dict):
            st = max(0.0, float(tr.get("start", 0.0) or 0.0))
            en = tr.get("end")
            en_val = float(en) if (en is not None and str(en).strip() != "" and float(en) > st + 0.3) else None
            trims_dict[p] = (st, en_val)
    return ordered, trims_dict


def mix_with_transition_sfx(base_audio_path, cut_specs, total_dur, out_m4a_path):
    """Mixes subtle whoosh SFX at each cut transition point into `out_m4a_path` in <0.15s."""
    if not cut_specs or len(cut_specs) <= 1:
        return base_audio_path
    sr = 44100
    n_total = max(1, int(total_dur * sr))
    sfx_buf = np.zeros(n_total, dtype=np.float32)

    whoosh_len = int(0.22 * sr)
    wt = np.linspace(0.0, 0.22, whoosh_len, endpoint=False)
    env = (np.sin(np.pi * (wt / 0.22)) ** 2) * 0.24
    noise = np.random.default_rng(42).normal(0.0, 1.0, whoosh_len)
    whoosh_wave = (np.convolve(noise, np.ones(20) / 20.0, mode="same") * env).astype(np.float32)

    cur_t = 0.0
    for _, _, cdur in cut_specs[:-1]:
        cur_t += float(cdur)
        pos = max(0, int((cur_t - 0.11) * sr))
        end_pos = min(n_total, pos + whoosh_len)
        seg_n = end_pos - pos
        if seg_n > 0:
            sfx_buf[pos:end_pos] += whoosh_wave[:seg_n]

    if float(np.max(np.abs(sfx_buf))) < 1e-4:
        return base_audio_path

    tmp_wav = out_m4a_path + ".whoosh.wav"
    stereo_sfx = (np.clip(np.column_stack([sfx_buf, sfx_buf]), -0.8, 0.8) * 32767.0).astype(np.int16)
    import wave
    with wave.open(tmp_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo_sfx.tobytes())

    try:
        res = subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", base_audio_path, "-i", tmp_wav,
            "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.85[outa]",
            "-map", "[outa]", "-t", f"{total_dur:.3f}",
            "-c:a", "aac", "-b:a", "192k", out_m4a_path
        ], capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(out_m4a_path) and os.path.getsize(out_m4a_path) > 500:
            return out_m4a_path
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass
    return base_audio_path


def extract_best_thumbnail(video_path, out_png_path):
    """Picks the sharpest, highest-visual-impact frame from an exported video as cover PNG."""
    if not video_path or not os.path.exists(video_path):
        raise FileNotFoundError("Exported video not found.")
    cands = score_clip_windows(video_path, num_samples=18)
    best_t, best_score = max(cands, key=lambda x: x[1])
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video for thumbnail extraction.")
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(best_t) * 1000.0)
        ok, frm = cap.read()
        if not ok or frm is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frm = cap.read()
        if not ok or frm is None:
            raise RuntimeError("Could not decode frame for thumbnail.")
        os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
        cv2.imwrite(out_png_path, frm)
        return {"timestamp": round(float(best_t), 2), "score": round(float(best_score), 2), "path": out_png_path}
    finally:
        cap.release()

def _clip_has_audio(video_path):
    """Returns True if video_path contains at least one audio stream."""
    if not video_path or not os.path.exists(video_path):
        return False
    try:
        res = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path
        ], capture_output=True, text=True, timeout=6)
        return "audio" in (res.stdout or "").lower()
    except Exception:
        return False


def find_viral_music_offset(audio_path, clip_dur=15.0):
    """
    Finds the highest-energy chorus / beat-drop segment in a music file in <0.15s
    so short reels start on the hook drop instead of a quiet 0.0s intro.
    """
    if not audio_path or not os.path.exists(audio_path):
        return 0.0
    clip_dur = max(2.0, float(clip_dur or 15.0))
    try:
        sr = 2000
        hop = 1000  # 0.5s bins
        res = subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", audio_path, "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"
        ], capture_output=True, timeout=15)
        pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32)
        dur = len(pcm) / float(sr)
        if dur <= clip_dur + 4.0 or len(pcm) < sr * 6:
            return 0.0

        n_bins = len(pcm) // hop
        frames = pcm[:n_bins * hop].reshape(n_bins, hop)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        if np.std(rms) < 1e-3 * max(1.0, float(np.mean(rms))):
            return 0.0

        win_bins = max(2, min(len(rms) - 1, int(round(clip_dur * 2.0))))
        if win_bins >= len(rms):
            return 0.0
        win_energy = np.convolve(rms, np.ones(win_bins, dtype=np.float32) / win_bins, mode="valid")
        min_start_bin = 8 if len(win_energy) > 12 else 0  # skip first 4s intro
        search_slice = win_energy[min_start_bin:]
        if len(search_slice) == 0:
            return 0.0
        best_bin = min_start_bin + int(np.argmax(search_slice))
        offset = round(best_bin * 0.5, 2)
        max_safe = max(0.0, dur - clip_dur - 0.4)
        offset = min(offset, max_safe)
        if offset >= 1.5:
            print(f"🎵 Viral Drop Sync: jumping into music hook at {offset:.1f}s (track {dur:.1f}s)")
        return float(max(0.0, offset))
    except Exception:
        return 0.0


def _fallback_beat_durs(total_dur, min_cut, max_cut, max_cuts):
    """Natural human-like rhythmic cut durations (avoids robotic uniform slices)."""
    avg = (min_cut + max_cut) * 0.5
    num_cuts = min(max_cuts, max(3, int(round(total_dur / max(avg, 0.4)))))
    weights = [1.05, 0.85, 0.95, 1.15, 0.90, 1.10, 0.85, 1.15][:num_cuts]
    s = sum(weights)
    durs = [max(0.45, total_dur * (w / s)) for w in weights]
    diff = total_dur - sum(durs)
    durs[-1] = max(0.35, durs[-1] + diff)
    return durs


def analyze_music_beats(audio_path, total_dur, min_cut=1.15, max_cut=2.6, max_cuts=8):
    """
    Analyzes uploaded music PCM energy peaks in <0.1s via FFmpeg + NumPy
    to produce beat-synced cut durations totaling exact `total_dur`.
    """
    total_dur = max(0.5, float(total_dur))
    if not audio_path or not os.path.exists(audio_path):
        return _fallback_beat_durs(total_dur, min_cut, max_cut, max_cuts)

    # Adjust bounds if long video with max_cuts cap
    if total_dur / max_cuts > max_cut:
        max_cut = total_dur / max_cuts * 1.15
        min_cut = max(1.0, max_cut * 0.65)

    try:
        sr = 8000
        hop = 400  # 50ms windows -> 20 bins/sec
        res = subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-t", f"{total_dur:.3f}", "-i", audio_path,
            "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"
        ], capture_output=True, timeout=15)
        pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32)
        if len(pcm) < sr * 1.2:
            return _fallback_beat_durs(total_dur, min_cut, max_cut, max_cuts)

        n_bins = len(pcm) // hop
        if n_bins < 10:
            return _fallback_beat_durs(total_dur, min_cut, max_cut, max_cuts)
        frames = pcm[:n_bins * hop].reshape(n_bins, hop)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        if np.std(rms) < 1e-3 * max(1.0, float(np.mean(rms))):
            # Constant test tone / ambient hum -> use natural rhythmic pacing
            return _fallback_beat_durs(total_dur, min_cut, max_cut, max_cuts)

        flux = np.zeros_like(rms)
        flux[1:] = np.maximum(0.0, rms[1:] - rms[:-1])
        score = flux + 0.35 * rms

        bins_per_sec = sr / hop
        cuts = []
        cur_t = 0.0
        while cur_t < total_dur - 0.1 and len(cuts) < max_cuts - 1:
            rem = total_dur - cur_t
            if rem <= max_cut * 1.25:
                break
            lo_t = min(total_dur - 0.4, cur_t + min_cut)
            hi_t = min(total_dur - 0.4, cur_t + max_cut)
            if hi_t <= lo_t:
                break
            lo_bin = max(0, min(n_bins - 1, int(lo_t * bins_per_sec)))
            hi_bin = max(lo_bin + 1, min(n_bins, int(hi_t * bins_per_sec)))
            peak_bin = lo_bin + int(np.argmax(score[lo_bin:hi_bin]))
            cut_t = peak_bin / bins_per_sec
            cuts.append(max(0.45, cut_t - cur_t))
            cur_t = cut_t

        rem = max(0.45, total_dur - sum(cuts))
        cuts.append(rem)
        return cuts
    except Exception:
        return _fallback_beat_durs(total_dur, min_cut, max_cut, max_cuts)


_CLIP_ORIENTATION_CACHE = {}


def _load_face_cascade():
    try:
        xml_p = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(xml_p):
            return cv2.CascadeClassifier(xml_p)
    except Exception:
        pass
    return None


def detect_clip_orientation_fix(clip_path, num_samples=5):
    """
    Detects if an entire raw video clip was filmed physically upside-down (no rotation tag)
    by comparing upright vs 180-deg rotated frontal face detections conservatively.
    Returns 180 if whole clip should be flipped right-side up, else 0.
    """
    if not clip_path or not os.path.exists(clip_path):
        return 0
    if clip_path in _CLIP_ORIENTATION_CACHE:
        return _CLIP_ORIENTATION_CACHE[clip_path]

    cascade = _load_face_cascade()
    if cascade is None:
        _CLIP_ORIENTATION_CACHE[clip_path] = 0
        return 0

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        _CLIP_ORIENTATION_CACHE[clip_path] = 0
        return 0

    upright_hits = 0
    upside_hits = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        dur = (n_frames / fps) if (fps > 0 and n_frames > 0) else probe_video_duration(clip_path)
        dur = max(0.4, float(dur))
        ts = np.linspace(min(0.25, dur * 0.1), max(0.3, dur * 0.85), num_samples)

        for t in ts:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            small = cv2.resize(frm, (240, 135), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < 20.0:
                continue
            f_up = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
            f_dn = cascade.detectMultiScale(
                cv2.rotate(gray, cv2.ROTATE_180), scaleFactor=1.15, minNeighbors=5, minSize=(24, 24)
            )
            if len(f_up) > 0:
                upright_hits += 1
            if len(f_dn) > 0 and len(f_up) == 0:
                upside_hits += 1
    finally:
        cap.release()

    fix_deg = 180 if (upside_hits >= 2 and upright_hits == 0) else 0
    _CLIP_ORIENTATION_CACHE[clip_path] = fix_deg
    return fix_deg


def _evaluate_window_frames(cap, start_t, win_span, dur, cascade=None, clip_rot=0):
    """
    Pro-editor multi-frame quality inspector across a continuous window [start_t, start_t + win_span].
    Detects violent camera shake (`is_shaky`), upside-down orientation, extreme blur, and covered/dark lens.
    """
    n_micro = 4
    end_t = min(max(start_t + 0.25, start_t + win_span), max(0.1, dur - 0.04))
    micro_ts = np.linspace(max(0.0, start_t), end_t, n_micro)

    grays = []
    sharps = []
    lumas = []
    stds = []
    mid_bgr = None
    mid_gray_hi = None

    for idx, mt in enumerate(micro_ts):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(mt) * 1000.0)
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        if clip_rot == 180:
            frm = cv2.rotate(frm, cv2.ROTATE_180)
        small = cv2.resize(frm, (160, 90), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        grays.append(g)
        lumas.append(float(np.mean(g)))
        stds.append(float(np.std(g)))
        sharps.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        if idx == 1 or mid_bgr is None:
            mid_bgr = small
            hi = cv2.resize(frm, (240, 135), interpolation=cv2.INTER_AREA)
            mid_gray_hi = cv2.cvtColor(hi, cv2.COLOR_BGR2GRAY)

    if not grays:
        return None

    mean_luma = float(np.mean(lumas))
    std_luma = float(np.median(stds))
    med_sharp = float(np.median(sharps))
    min_sharp = float(np.min(sharps))

    # Global camera shake & jitter via sub-pixel phase correlation across consecutive micro-frames
    shifts = []
    vecs = []
    local_diffs = []
    hann = cv2.createHanningWindow((160, 90), cv2.CV_32F)
    for i in range(1, len(grays)):
        g0 = grays[i - 1].astype(np.float32)
        g1 = grays[i].astype(np.float32)
        try:
            (dx, dy), _ = cv2.phaseCorrelate(g0, g1, hann)
            # Clamp huge wrap-around phase errors when frames are near-blank
            dx = float(max(-40.0, min(40.0, dx)))
            dy = float(max(-25.0, min(25.0, dy)))
        except Exception:
            dx, dy = 0.0, 0.0
        vecs.append((dx, dy))
        shifts.append(float(np.hypot(dx, dy)))
        # Measure motion after factoring out excessive camera shake
        diff_raw = float(np.mean(np.abs(g1 - g0)))
        local_diffs.append(diff_raw)

    avg_shift = float(np.mean(shifts)) if shifts else 0.0
    max_shift = float(np.max(shifts)) if shifts else 0.0
    accels = [
        float(np.hypot(vecs[i][0] - vecs[i - 1][0], vecs[i][1] - vecs[i - 1][1]))
        for i in range(1, len(vecs))
    ]
    avg_jerk = float(np.mean(accels)) if accels else (avg_shift * 1.2)
    avg_motion = float(np.mean(local_diffs)) if local_diffs else 3.0

    # Upright vs Upside-Down face orientation check
    upright_faces = 0
    upside_faces = 0
    if cascade is not None and mid_gray_hi is not None and mean_luma >= 20.0:
        try:
            f_up = cascade.detectMultiScale(mid_gray_hi, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20))
            upright_faces = len(f_up)
            if clip_rot == 0:
                f_dn = cascade.detectMultiScale(
                    cv2.rotate(mid_gray_hi, cv2.ROTATE_180), scaleFactor=1.15, minNeighbors=5, minSize=(22, 22)
                )
                upside_faces = len(f_dn)
        except Exception:
            pass

    # Color histogram for shot-diversity comparison
    hsv = cv2.cvtColor(mid_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 12], [0, 180, 0, 256])
    cv2.normalize(hist, hist)

    # Quality Gate: reject dark/covered lens, blank monochrome wall, blurry smear, upside-down shot, violent shake
    reason = None
    if mean_luma < 18.0 or mean_luma > 244.0 or std_luma < 9.0:
        reason = "dark_or_covered"
    elif med_sharp < 18.0:
        reason = "blurry"
    elif clip_rot == 0 and upside_faces > upright_faces:
        reason = "upside_down"
    elif avg_jerk > 6.5 or max_shift > 14.0 or (avg_shift > 4.5 and min_sharp < 25.0):
        reason = "shaky_camera"

    usable = (reason is None)
    # Human Pro Score: sharp clarity + smooth subject action + upright face + stability bonus (penalize jitter!)
    exposure_mult = 0.7 if (mean_luma < 32.0 or mean_luma > 225.0) else 1.0
    stability_mult = 1.0 / (1.0 + 0.35 * avg_jerk)
    smooth_motion = min(avg_motion, 12.0) * (1.0 if avg_shift < 4.5 else 0.45)
    face_bonus = 12.0 if upright_faces > 0 else 0.0
    base_score = (min(med_sharp, 500.0) * 0.035 + smooth_motion * 1.45 + face_bonus + 1.0) * exposure_mult * stability_mult
    final_score = base_score if usable else max(0.01, base_score * 0.02)

    return {
        "t": float(start_t),
        "score": float(final_score),
        "usable": usable,
        "reason": reason,
        "sharp": med_sharp,
        "jerk": avg_jerk,
        "max_shift": max_shift,
        "has_face": upright_faces > 0,
        "hist": hist,
    }


def score_clip_windows(clip_path, num_samples=24, return_details=False):
    """
    Fast Pro-Editor OpenCV shot screener (~0.3-0.7s per clip):
    Evaluates multi-frame windows for sharpness, camera shake, exposure, and face orientation.
    Rejects shaky, blurry, upside-down, and pocket/covered shots cleanly.
    """
    fallback = [{"t": 0.0, "score": 1.0, "usable": False, "reason": "unreadable", "has_face": False, "jerk": 0.0, "sharp": 0.0, "hist": None}]
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return fallback if return_details else [(0.0, 1.0)]

    cascade = _load_face_cascade()
    clip_rot = detect_clip_orientation_fix(clip_path)
    details = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        dur = (frame_count / fps) if (fps > 0 and frame_count > 0) else probe_video_duration(clip_path)
        dur = max(0.3, float(dur))
        n = min(num_samples, max(5, int(dur * 1.6)))
        win_span = min(0.95, max(0.30, dur * 0.25))
        sample_times = np.linspace(0.0, max(0.05, dur - min(0.5, dur * 0.2)), n)

        for t in sample_times:
            ev = _evaluate_window_frames(cap, float(t), win_span, dur, cascade=cascade, clip_rot=clip_rot)
            if ev is not None:
                details.append(ev)
    finally:
        cap.release()

    if not details:
        details = fallback
    if return_details:
        return details
    return [(d["t"], d["score"]) for d in details]


def filter_clean_video_segments(clip_path, segs):
    """
    Filters/trims Vlog speech segments using visual quality screening so camera-down,
    heavily shaking, or upside-down portions do not end up in the final Vlog cut.
    Always keeps at least the least-bad segment so renders never fail on dark clips.
    """
    if not segs or not os.path.exists(clip_path):
        return segs
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return segs
    cascade = _load_face_cascade()
    clip_rot = detect_clip_orientation_fix(clip_path)
    dur = probe_video_duration(clip_path)
    kept = []
    scored_fallback = []
    rejected_cnt = 0
    try:
        for ss, ee in segs:
            seg_len = ee - ss
            if seg_len < 0.25:
                continue
            mid_t = ss + min(0.35, seg_len * 0.25)
            ev = _evaluate_window_frames(cap, mid_t, min(0.9, seg_len * 0.7), dur, cascade=cascade, clip_rot=clip_rot)
            if ev is None or ev["usable"]:
                kept.append((ss, ee))
            else:
                # If long speech block started/ended bad, check inner core
                core_res = False
                if seg_len >= 2.2:
                    ev_mid = _evaluate_window_frames(cap, ss + seg_len * 0.4, min(0.9, seg_len * 0.4), dur, cascade=cascade, clip_rot=clip_rot)
                    if ev_mid and ev_mid["usable"]:
                        kept.append((round(ss + min(0.6, seg_len * 0.2), 2), round(ee - min(0.4, seg_len * 0.15), 2)))
                        core_res = True
                if not core_res:
                    rejected_cnt += 1
                    scored_fallback.append((ev["score"], (ss, ee)))
    finally:
        cap.release()

    if kept:
        if rejected_cnt > 0:
            print(f"✂️ Pro Visual Screen ({os.path.basename(clip_path)}): kept {len(kept)} clean speech cuts, removed {rejected_cnt} shaky/bad segment(s).")
        return kept
    if scored_fallback:
        scored_fallback.sort(key=lambda x: x[0], reverse=True)
        return segs
    return segs


def _pick_diverse_usable_windows(details, needed_n, eff_lo, eff_hi, cut_durs, clip_label="clip"):
    """
    Pro Human Editor selector on one clip's screened windows:
    - Strictly filters to `usable=True` windows first (shaky/blurry/upside-down/covered excluded!).
    - Places the strongest upright Hero Shot first as the opening Hook.
    - Avoids picking back-to-back visually identical frames via HSV histogram similarity.
    - Only uses fallback non-usable windows if zero usable windows exist across the clip.
    """
    in_bounds = [d for d in details if eff_lo <= d["t"] <= max(eff_lo, eff_hi - 0.25)]
    if not in_bounds:
        in_bounds = details

    usable = [d for d in in_bounds if d.get("usable")]
    rejected = [d for d in in_bounds if not d.get("usable")]
    if rejected:
        reasons = sorted({r.get("reason") for r in rejected if r.get("reason")})
        print(
            f"✂️ Pro Editor Screen ({clip_label}): {len(usable)} steady clean windows kept, "
            f"{len(rejected)} bad windows rejected {reasons}"
        )

    pool = usable if usable else in_bounds
    ranked = sorted(pool, key=lambda x: x["score"], reverse=True)
    eff_dur = max(0.3, eff_hi - eff_lo)
    min_gap = max(0.85, (eff_dur / max(needed_n, 1)) * 0.42)

    chosen = []
    # Step 1: Pick the #1 Hero Hook Shot first, then fill remaining diverse steady cuts
    for pass_strict in (True, False):
        for d in ranked:
            if len(chosen) >= needed_n:
                break
            if any(abs(d["t"] - c["t"]) < (min_gap if pass_strict else 0.40) for c in chosen):
                continue
            if pass_strict and chosen and d.get("hist") is not None:
                # Visual variety check against already chosen shots
                too_similar = any(
                    c.get("hist") is not None and float(cv2.compareHist(d["hist"], c["hist"], cv2.HISTCMP_BHATTACHARYYA)) < 0.08
                    for c in chosen
                )
                if too_similar and len(ranked) > needed_n + 2:
                    continue
            chosen.append(d)

    if len(chosen) < needed_n:
        max_need = max(cut_durs)
        fallback_starts = np.linspace(eff_lo, max(eff_lo, eff_hi - max_need), needed_n)
        for ft in fallback_starts:
            if len(chosen) >= needed_n:
                break
            chosen.append({"t": float(ft), "score": 0.1, "usable": False})
        while len(chosen) < needed_n:
            chosen.append(chosen[len(chosen) % len(chosen)])

    # Human Story Flow: Hero Hook Shot stays FIRST (#0), remaining shots flow chronologically!
    hook_shot = chosen[0]
    rest_chrono = sorted(chosen[1:needed_n], key=lambda x: x["t"])
    return [hook_shot] + rest_chrono


def select_smart_highlights(video_paths, cut_durs, cfg=None, trims=None):
    """
    Pro Human Editor highlight selector:
    - Screens windows for camera shake, blur, covered/dark lens, and upside-down framing.
    - Detects whole-clip 180-deg upside-down orientation cleanly.
    - Places the strongest upright, steady Hero Shot first as the 0-2s Hook.
    - Dynamically prefers cleaner clips over unusable/shaky multi-clip uploads while respecting trims.
    """
    if not video_paths or not cut_durs:
        return []
    trims = trims or {}

    def _bounds(vp, sd):
        tr_s, tr_e = trims.get(vp, (0.0, None))
        lo = max(0.0, float(tr_s or 0.0))
        hi = min(sd, float(tr_e)) if tr_e is not None else sd
        if hi <= lo + 0.3:
            return 0.0, sd
        return lo, hi

    cut_specs = []
    if len(video_paths) == 1:
        vp = video_paths[0]
        src_dur = probe_video_duration(vp)
        lo, hi = _bounds(vp, src_dur)
        eff_dur = max(0.3, hi - lo)
        max_need = max(cut_durs)
        if eff_dur <= max_need + 0.35:
            starts = np.linspace(lo, max(lo, hi - min(eff_dur * 0.85, max_need)), len(cut_durs))
            for st, cd in zip(starts, cut_durs):
                cut_specs.append((vp, float(st) if eff_dur > cd + 0.2 else lo, float(cd)))
            return cut_specs

        details = score_clip_windows(vp, num_samples=min(36, max(12, int(src_dur * 1.4))), return_details=True)
        picked = _pick_diverse_usable_windows(details, len(cut_durs), lo, hi, cut_durs, os.path.basename(vp))
        for p_win, cd in zip(picked, cut_durs):
            safe_st = min(max(lo, p_win["t"]), max(lo, hi - cd))
            cut_specs.append((vp, float(safe_st), float(cd)))
        return cut_specs

    # Multi-clip pool: prioritize clips that actually have clean usable footage
    clip_pools = {}
    clip_bounds = {}
    clip_usable_cnt = {}
    for vp in video_paths:
        sd = probe_video_duration(vp)
        lo, hi = _bounds(vp, sd)
        clip_bounds[vp] = (lo, hi)
        details = [
            d for d in score_clip_windows(vp, num_samples=min(20, max(6, int(sd * 1.4))), return_details=True)
            if lo <= d["t"] <= max(lo, hi - 0.25)
        ]
        usable_only = sorted([d for d in details if d.get("usable")], key=lambda x: x["score"], reverse=True)
        rejected_cnt = len(details) - len(usable_only)
        if rejected_cnt > 0:
            print(f"✂️ Pro Editor Screen ({os.path.basename(vp)}): {len(usable_only)} clean windows, {rejected_cnt} bad rejected")
        clip_usable_cnt[vp] = len(usable_only)
        clip_pools[vp] = usable_only if usable_only else sorted(details, key=lambda x: x["score"], reverse=True)

    active_clips = [vp for vp in video_paths if clip_usable_cnt[vp] > 0]
    if not active_clips:
        active_clips = list(video_paths)
    elif len(active_clips) < len(video_paths):
        skipped = [os.path.basename(vp) for vp in video_paths if vp not in active_clips]
        print(f"✂️ Pro Editor skipped {len(skipped)} completely shaky/unusable clip(s): {skipped}")

    # Pick #1 overall clean Hero Hook clip/moment first, then cycle cleanly across active clips
    used_per_clip = {vp: [] for vp in active_clips}
    for i, cd in enumerate(cut_durs):
        if i == 0:
            vp = max(active_clips, key=lambda p: clip_pools[p][0]["score"] if clip_pools[p] else 0.0)
        else:
            vp = active_clips[i % len(active_clips)]
        lo, hi = clip_bounds[vp]
        eff_dur = max(0.3, hi - lo)
        pick_t = lo
        for cand in clip_pools[vp]:
            if all(abs(cand["t"] - ut) >= max(0.8, cd * 0.55) for ut in used_per_clip[vp]):
                pick_t = cand["t"]
                break
        used_per_clip[vp].append(pick_t)
        safe_st = min(max(lo, pick_t), max(lo, hi - cd)) if eff_dur > cd + 0.2 else lo
        cut_specs.append((vp, float(safe_st), float(cd)))
    return cut_specs


def render_cuts_with_ffmpeg(cut_specs, audio_path, out_path, total_dur, target_w, target_h, bitrate, cfg, subs=None, hook_title=""):
    """
    High-speed native FFmpeg renderer (~15-30x faster than Python frame-by-frame MoviePy).
    Handles aspect-crop, 3-step dynamic punch-zoom, xfade transitions (fadewhite, zoomin,
    smoothleft, wipeup, dissolve), cinema color grading, progress bar, hook banner, and ASS captions.
    """
    temp_dir = tempfile.mkdtemp(prefix="ffrender_")
    try:
        inputs = []
        fc_parts = []
        concat_labels = []

        grade_mode = cfg.get("color_grade", "cinematic")
        fit_mode = (cfg.get("fit_mode") or "crop").strip().lower()
        zoom_punch = cfg.get("zoom_punch", True)
        face_track = bool(cfg.get("face_track_crop", True))
        speed_ramp = bool(cfg.get("speed_ramp", False)) and len(cut_specs) > 1
        min_cut_d = min(max(0.15, float(cs[2])) for cs in cut_specs) if cut_specs else 1.0
        xf_dur = round(min(0.14, min_cut_d * 0.25), 3)
        use_xfade = bool(cfg.get("transitions_enabled", True)) and len(cut_specs) > 1 and xf_dur >= 0.06

        grade_filter = ""
        if grade_mode == "cinematic":
            grade_filter = ",eq=contrast=1.12:brightness=0.01:saturation=1.22"
        elif grade_mode == "vivid":
            grade_filter = ",eq=contrast=1.18:saturation=1.35"
        elif grade_mode == "dark":
            grade_filter = ",eq=contrast=1.14:brightness=-0.06:saturation=0.90"

        def _rot_expr(clip_path):
            return "hflip,vflip," if detect_clip_orientation_fix(clip_path) == 180 else ""

        def _crop_expr(clip_path):
            cx = detect_subject_center_x(clip_path) if face_track else 0.5
            return f"crop={target_w}:{target_h}:x='max(0,min(iw-ow,(iw-ow)*{cx:.3f}))':y='(ih-oh)/2'"

        def _build_fit_chain(in_lbl, clip_path, out_lbl, tail_filters=""):
            rot = _rot_expr(clip_path)
            if fit_mode == "blur_fit":
                uid = out_lbl.replace("[", "").replace("]", "")
                return (
                    f"[{in_lbl}]{rot}split=2[bgr_{uid}][fgr_{uid}];"
                    f"[bgr_{uid}]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                    f"crop={target_w}:{target_h},boxblur=22:3,eq=brightness=-0.12[bg_{uid}];"
                    f"[fgr_{uid}]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease[fg_{uid}];"
                    f"[bg_{uid}][fg_{uid}]overlay=(W-w)/2:(H-h)/2,setsar=1{tail_filters}[{out_lbl}]"
                )
            return (
                f"[{in_lbl}]{rot}scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                f"{_crop_expr(clip_path)},setsar=1{tail_filters}[{out_lbl}]"
            )

        def _zoom_filter(idx):
            if not zoom_punch:
                return ""
            z_step = idx % 3
            if z_step == 1:
                return f",scale=trunc(iw*1.08/2)*2:trunc(ih*1.08/2)*2,crop={target_w}:{target_h},setsar=1"
            elif z_step == 2:
                return f",scale=trunc(iw*1.14/2)*2:trunc(ih*1.14/2)*2,crop={target_w}:{target_h},setsar=1"
            return ""

        def _pts_speed(idx, safe_dur):
            if not speed_ramp:
                return safe_dur, "setpts=PTS-STARTPTS"
            if idx % 3 == 2:
                return max(0.15, safe_dur * 0.85), "setpts=1.1765*(PTS-STARTPTS)"
            elif idx % 3 == 1:
                return max(0.15, safe_dur * 1.15), "setpts=0.8696*(PTS-STARTPTS)"
            return safe_dur, "setpts=PTS-STARTPTS"

        unique_paths = list({cs[0] for cs in cut_specs})
        if len(cut_specs) > 1 and len(unique_paths) == 1:
            single_path = unique_paths[0]
            max_end = max(
                max(0.0, float(st)) + (max(0.15, float(dur)) + (xf_dur if (use_xfade and i < len(cut_specs) - 1) else 0.0)) * (1.18 if speed_ramp else 1.0)
                for i, (_, st, dur) in enumerate(cut_specs)
            )
            inputs.extend(["-stream_loop", "-1", "-t", f"{max_end + 0.35:.3f}", "-i", single_path])
            fc_parts.append(
                _build_fit_chain("0:v", single_path, "src_v", tail_filters=f",fps=30,format=yuv420p{grade_filter}")
            )
            split_outs = "".join(f"[sp{i}]" for i in range(len(cut_specs)))
            fc_parts.append(f"[src_v]split={len(cut_specs)}{split_outs}")
            for i, (_, start_t, cut_dur) in enumerate(cut_specs):
                extra_xf = xf_dur if (use_xfade and i < len(cut_specs) - 1) else 0.0
                safe_dur = max(0.15, float(cut_dur)) + extra_xf
                trim_d, pts_f = _pts_speed(i, safe_dur)
                safe_st = max(0.0, float(start_t))
                zoom_f = _zoom_filter(i)
                fc_parts.append(
                    f"[sp{i}]trim=start={safe_st:.3f}:duration={trim_d:.3f},{pts_f}{zoom_f}[v{i}]"
                )
                concat_labels.append(f"[v{i}]")
            in_idx = 1
        else:
            in_idx = 0
            for i, (clip_path, start_t, cut_dur) in enumerate(cut_specs):
                extra_xf = xf_dur if (use_xfade and i < len(cut_specs) - 1) else 0.0
                safe_dur = max(0.15, float(cut_dur)) + extra_xf
                trim_d, pts_f = _pts_speed(i, safe_dur)
                safe_st = max(0.0, float(start_t))
                inputs.extend(["-stream_loop", "-1"])
                if safe_st > 0.01:
                    inputs.extend(["-ss", f"{safe_st:.3f}"])
                inputs.extend(["-t", f"{trim_d:.3f}", "-i", clip_path])

                zoom_f = _zoom_filter(i)
                fc_parts.append(
                    _build_fit_chain(f"{in_idx}:v", clip_path, f"v{i}", tail_filters=f"{zoom_f},{pts_f},fps=30,format=yuv420p{grade_filter}")
                )
                concat_labels.append(f"[v{i}]")
                in_idx += 1

        if len(concat_labels) == 1:
            cur_v = "v0"
        elif use_xfade:
            trans_pool = ["fadewhite", "dissolve", "zoomin", "dissolve", "fadewhite", "smoothleft"]
            cur_v = "v0"
            cum_offset = 0.0
            for i in range(len(concat_labels) - 1):
                cum_offset += max(0.15, float(cut_specs[i][2]))
                tr = trans_pool[i % len(trans_pool)]
                nxt = f"xf{i}"
                fc_parts.append(
                    f"[{cur_v}][v{i+1}]xfade=transition={tr}:duration={xf_dur:.3f}:offset={cum_offset:.3f}[{nxt}]"
                )
                cur_v = nxt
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
                hook_title,
                target_w=target_w,
                banner_color=cfg.get("hook_color", "red"),
                font_family=cfg.get("font_family", "auto"),
                text_box_style=cfg.get("text_box_style", "auto")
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

        # Channel Watermark Badge
        wm_txt = (cfg.get("watermark_text") or "").strip()
        if wm_txt:
            wm_img = render_watermark_image(wm_txt, target_w=target_w)
            wm_png = os.path.join(temp_dir, "watermark.png")
            wm_img.save(wm_png)
            inputs.extend(["-i", wm_png])
            pad_m = max(18, int(28 * (target_w / 1080.0)))
            fc_parts.append(f"[{cur_v}][{in_idx}:v]overlay=x=W-w-{pad_m}:y={pad_m + 18}:repeatlast=1[vwm]")
            cur_v = "vwm"
            in_idx += 1

        # End-Screen CTA Card (final 1.8s)
        cta_txt = (cfg.get("cta_text") or "").strip()
        if cta_txt and total_dur >= 2.2:
            cta_img = render_cta_banner_image(
                cta_txt, target_w=target_w,
                accent_color=cfg.get("hook_color", "red"),
                font_family=cfg.get("font_family", "auto")
            )
            cta_png = os.path.join(temp_dir, "cta.png")
            cta_img.save(cta_png)
            inputs.extend(["-i", cta_png])
            cta_st = max(0.0, total_dur - 1.8)
            cta_y = int(target_h * 0.78)
            fc_parts.append(
                f"[{cur_v}][{in_idx}:v]overlay=x=(W-w)/2:y={cta_y}:repeatlast=1:enable='between(t,{cta_st:.3f},{total_dur:.3f})'[vcta]"
            )
            cur_v = "vcta"
            in_idx += 1

        fc_str = ";".join(fc_parts)

        abs_out = os.path.abspath(out_path)
        os.makedirs(os.path.dirname(abs_out), exist_ok=True)
        crf_val = "21" if target_w >= 2160 else ("24" if target_w <= 720 else "23")
        max_rate = "25000k" if target_w >= 2160 else ("5000k" if target_w <= 720 else "8000k")
        buf_sz = "50000k" if target_w >= 2160 else ("10000k" if target_w <= 720 else "16000k")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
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
        proc = subprocess.Popen(cmd, cwd=temp_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        last_pct = -5
        if proc.stdout:
            for line in proc.stdout:
                line = line.strip()
                sec_done = None
                if line.startswith("out_time="):
                    hms = line.split("=", 1)[1].strip().split(":")
                    if len(hms) == 3:
                        try:
                            sec_done = float(hms[0]) * 3600 + float(hms[1]) * 60 + float(hms[2])
                        except Exception:
                            sec_done = None
                elif line.startswith("out_time_us="):
                    try:
                        sec_done = float(line.split("=", 1)[1]) / 1_000_000.0
                    except Exception:
                        sec_done = None
                if sec_done is not None and total_dur > 0:
                    pct = max(0, min(98, int((sec_done / total_dur) * 100)))
                    if pct >= last_pct + 8:
                        last_pct = pct
                        print(f"[PROGRESS] {pct}%", flush=True)
        stderr_txt = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            err_tail = "\n".join((stderr_txt or "").splitlines()[-15:])
            raise RuntimeError(f"FFmpeg render failed (code {rc}): {err_tail}")
        print("[PROGRESS] 100%", flush=True)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def analyze_video_type_and_plan(vids, has_voice=False, meta=None, has_speech=False):
    """
    Pro Human Video Editor AI Director:
    Inspects raw clips' visual motion, faces, lighting, aspect orientation & metadata topic
    to classify the video type and decide the best editing style, pacing, grade, fit mode & music mood.
    """
    vids = [v for v in (vids or []) if v and os.path.exists(v)]
    meta = meta if isinstance(meta, dict) else {}
    context_txt = " ".join([
        str(meta.get("title") or ""),
        str(meta.get("script") or ""),
        " ".join(os.path.basename(v) for v in vids),
    ]).lower()

    lumas, sats, motions, face_hits, total_sampled, wide_cnt = [], [], [], 0, 0, 0
    cascade = _load_face_cascade()

    for vp in vids[:2]:
        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            continue
        try:
            vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if vw > vh * 1.15:
                wide_cnt += 1
            dur = probe_video_duration(vp)
            prev_gray = None
            for t in np.linspace(min(0.2, dur * 0.1), max(0.3, dur * 0.85), 5):
                cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
                ok, frm = cap.read()
                if not ok or frm is None:
                    continue
                sm = cv2.resize(frm, (180, 320), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
                gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
                lumas.append(float(np.mean(hsv[:, :, 2])))
                sats.append(float(np.mean(hsv[:, :, 1])))
                if prev_gray is not None:
                    motions.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
                prev_gray = gray
                if cascade is not None:
                    faces = cascade.detectMultiScale(gray, 1.15, 3, minSize=(22, 22))
                    if len(faces) > 0:
                        face_hits += 1
                total_sampled += 1
        finally:
            cap.release()

    mean_luma = float(np.mean(lumas)) if lumas else 120.0
    mean_sat = float(np.mean(sats)) if sats else 60.0
    motion_score = float(np.mean(motions)) if motions else 8.0
    face_ratio = (face_hits / float(total_sampled)) if total_sampled > 0 else 0.0
    is_wide = wide_cnt > 0 and wide_cnt >= max(1, len(vids[:2]) // 2)

    is_gym_action = any(k in context_txt for k in ["gym", "workout", "fit", "car", "bike", "drift", "action", "sport", "run", "box"])
    is_travel = any(k in context_txt for k in ["travel", "trip", "vlog", "mountain", "beach", "sunset", "city", "nature", "tour"])
    is_tech = any(k in context_txt for k in ["ai", "tech", "code", "coding", "phone", "laptop", "review", "unbox", "app", "hack"])

    if has_voice or meta.get("script"):
        vtype = "story_voiceover"
        label = "🎙️ Voiceover Story / Explainer"
        rec = {
            "cut_pace": "fast",
            "karaoke_highlight": True,
            "captions_enabled": True,
            "hook_enabled": True,
            "progress_bar_enabled": True,
            "sfx_enabled": True,
            "color_grade": "vivid" if mean_luma >= 95 else "cinematic",
            "zoom_punch": True,
            "transitions_enabled": True,
            "fit_mode": "blur_fit" if (is_wide and face_ratio < 0.25) else "crop",
            "bgm_preset": "upbeat_tech" if is_tech else "cinematic_tension",
        }
        why = "Voiceover/Script mila -> Pop Karaoke Captions, Hook Banner, Whoosh SFX aur Ducked Background Music auto-set kiya."
    elif (face_ratio >= 0.30 or has_speech) and not is_gym_action:
        vtype = "talking_head_vlog"
        label = "🗣️ Talking-Head / Creator Vlog"
        rec = {
            "cut_pace": "normal",
            "face_track_crop": True,
            "zoom_punch": True,
            "karaoke_highlight": True,
            "captions_enabled": True,
            "sfx_enabled": True,
            "color_grade": "cinematic",
            "fit_mode": "crop",
            "bgm_preset": "lofi_chill",
        }
        why = "Camera par Face/Speech detect hua -> Face Auto-Center, Smooth Zoom Cuts, Hinglish Captions aur Soft Lo-Fi Music chuna."
    elif is_gym_action or motion_score >= 16.0:
        vtype = "fitness_action_hype"
        label = "🏋️ High-Energy Action / Gym / Auto"
        rec = {
            "cut_pace": "fast",
            "speed_ramp": True,
            "zoom_punch": True,
            "transitions_enabled": True,
            "sfx_enabled": True,
            "viral_drop_sync": True,
            "color_grade": "dark" if mean_luma < 105 else "vivid",
            "fit_mode": "blur_fit" if is_wide else "crop",
            "bgm_preset": "phonk_drift",
        }
        why = "Fast motion / high-energy shots mile -> Beat-Drop Fast Cuts, Speed Ramp, Dark/Vivid Grade aur Phonk Energy Track chuna."
    elif is_travel or is_wide or mean_sat >= 65.0:
        vtype = "cinematic_travel_broll"
        label = "🌄 Scenic / Travel / Cinematic B-Roll"
        rec = {
            "cut_pace": "normal",
            "speed_ramp": True,
            "transitions_enabled": True,
            "zoom_punch": True,
            "viral_drop_sync": True,
            "color_grade": "cinematic",
            "fit_mode": "blur_fit" if is_wide else "crop",
            "original_audio_mix": 0.25,
            "bgm_preset": "cinematic_tension",
        }
        why = "Wide / scenic B-roll mila -> Warm Cinema Film Grade, Blur-Fit Wide Frame, Ambient Mix aur Cinematic Music chuna."
    else:
        vtype = "lifestyle_general_reel"
        label = "✨ Dynamic Highlight Reel"
        rec = {
            "cut_pace": "normal",
            "zoom_punch": True,
            "transitions_enabled": True,
            "sfx_enabled": True,
            "viral_drop_sync": True,
            "color_grade": "vivid",
            "fit_mode": "crop",
            "bgm_preset": "upbeat_tech" if is_tech else "lofi_chill",
        }
        why = "Highlight montage clips mile -> Beat-Synced Cuts, Smooth Zoom, Vivid Pop Look aur Rhythmic Music chuna."

    return {
        "video_type": vtype,
        "label": label,
        "why": why,
        "metrics": {
            "brightness": round(mean_luma, 1),
            "saturation": round(mean_sat, 1),
            "motion": round(motion_score, 1),
            "face_ratio": round(face_ratio, 2),
            "wide_footage": bool(is_wide),
        },
        "recommended": rec,
    }


def build_video(music_only=False):
    base_dir = os.environ.get("WORKSPACE_DIR", BASE_DIR)
    cfg = load_edit_config(base_dir)
    ref_vid_cand = os.path.join(base_dir, "References", "ref_sample.mp4")
    ref_style = None
    if os.path.exists(ref_vid_cand):
        ref_style = analyze_reference_reel_style(ref_vid_cand, max_cuts=8)
        ref_txt_style = ref_style.get("text_style") or {}
        if ref_txt_style.get("has_text"):
            cfg = apply_reference_text_style(cfg, ref_txt_style)
        if not os.path.exists(os.path.join(base_dir, "edit_config.json")):
            cfg["color_grade"] = ref_style.get("grade_hint", cfg.get("color_grade", "cinematic"))
    target_w, target_h, bitrate, quality_label = get_export_resolution_and_bitrate()

    audio_path = os.path.join(base_dir, "audio", "voiceover.mp3")
    bgm_path = os.path.join(base_dir, "audio", "bgm.mp3")
    insta_bgm_path = os.path.join(base_dir, "audio", "insta_bgm.mp3")
    subs_path = os.path.join(base_dir, "audio", "subs.json")
    meta_path = os.path.join(base_dir, "metadata.json")
    out_path = os.path.join(base_dir, "Export", "final_video.mp4")

    # Resolve primary audio for Music-Only Highlights mode (prioritize fresh insta_bgm/bgm)
    resolved_music = insta_bgm_path if (os.path.exists(insta_bgm_path) and os.path.getsize(insta_bgm_path) > 500) else (bgm_path if (os.path.exists(bgm_path) and os.path.getsize(bgm_path) > 500) else "")
    if not resolved_music:
        for af in sorted(glob.glob(os.path.join(base_dir, "audio", "*.*"))):
            if af.lower().endswith((".mp3", ".wav", ".m4a", ".aac")) and os.path.basename(af) not in ("voiceover.mp3", "raw_ai.mp3", "rhythm_beat.mp3"):
                resolved_music = af
                break

    vids = sorted(glob.glob(os.path.join(base_dir, "videos", "*.mp4")))
    if not vids:
        vids = sorted([
            f for f in glob.glob(os.path.join(base_dir, "Raw video", "*.*"))
            if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
        ])
    if not vids:
        raise FileNotFoundError("No video clips found! Please upload a clip or paste a valid YouTube link.")

    vids, trims_dict = apply_timeline_overrides(base_dir, vids)

    meta_obj = {}
    if os.path.exists(meta_path):
        try:
            meta_obj = json.load(open(meta_path, "r", encoding="utf-8"))
        except Exception:
            meta_obj = {}

    # Smart Pro AI Director: inspect clip type and tune settings when using default/custom smart auto-edit
    has_voice_now = (not music_only) and os.path.exists(audio_path)
    director_plan = analyze_video_type_and_plan(vids, has_voice=has_voice_now, meta=meta_obj)
    print(f"🧠 Pro AI Director -> {director_plan['label']} | {director_plan['why']}")
    if cfg.get("preset", "custom") == "custom" and not os.path.exists(os.path.join(base_dir, "edit_config.json")):
        for k, v in director_plan["recommended"].items():
            if k in cfg:
                cfg[k] = v

    print(f"🎬 Studio Master Export Mode: {quality_label} -> Canvas: {target_w}x{target_h} @ {bitrate}")
    print(f"🎛️ Edit Config: Grade={cfg['color_grade']}, Fit={cfg.get('fit_mode','crop')}, Captions={cfg['captions_enabled']}({cfg['caption_color']}/{cfg['caption_size']}), Font={cfg.get('font_family','auto')}, Hook={cfg['hook_enabled']}, Transitions={cfg.get('transitions_enabled', True)}, BGM={cfg['bgm_enabled']}({cfg['bgm_volume']})")

    if music_only or not os.path.exists(audio_path):
        music_only = True
        if not resolved_music and vids:
            os.makedirs(os.path.join(base_dir, "audio"), exist_ok=True)
            if os.path.exists(ref_vid_cand) and _clip_has_audio(ref_vid_cand):
                ext_aud = os.path.join(base_dir, "audio", "insta_bgm.mp3")
                r_ext = subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", ref_vid_cand, "-vn", "-c:a", "libmp3lame", "-b:a", "192k", ext_aud
                ], capture_output=True)
                if r_ext.returncode == 0 and os.path.exists(ext_aud) and os.path.getsize(ext_aud) > 500:
                    resolved_music = ext_aud
            if not resolved_music:
                from audio_master import generate_builtin_bgm
                mood_id = director_plan["recommended"].get("bgm_preset", "cinematic_tension")
                auto_bgm = os.path.join(base_dir, "audio", "bgm.mp3")
                generate_builtin_bgm(mood_id, auto_bgm, dur=24.0)
                resolved_music = auto_bgm
                print(f"🎵 Auto-Selected Matching Pro Music ({mood_id}) for {director_plan['label']}!")
        if not resolved_music:
            raise FileNotFoundError("Audio/BGM file missing! Please upload a music track (.mp3) or voiceover.")
        raw_aud_dur = probe_video_duration(resolved_music)
        sum_raw_dur = sum(probe_video_duration(v) for v in vids)
        cap_len = min(20.0, max(10.0, sum_raw_dur * 0.65)) if sum_raw_dur > 16.0 else max(4.0, sum_raw_dur * 0.85)
        total_dur = min(cap_len, raw_aud_dur) if raw_aud_dur >= 4.0 else cap_len
    else:
        total_dur = max(0.5, probe_video_duration(audio_path))

    cut_pace = cfg.get("cut_pace", "normal")
    ref_cuts = (ref_style or {}).get("cut_durs")
    if ref_cuts and len(ref_cuts) >= 2 and cut_pace == "normal":
        raw_sum = max(0.5, sum(ref_cuts))
        cut_durs = [max(0.45, d * (total_dur / raw_sum)) for d in ref_cuts[:8]]
        diff = total_dur - sum(cut_durs)
        cut_durs[-1] = max(0.35, cut_durs[-1] + diff)
        print(f"🎯 Mirroring Reference cut rhythm in YouTube Shorts ({len(cut_durs)} cuts): {[round(x, 2) for x in cut_durs]}")
    else:
        min_c = 0.9 if cut_pace == "fast" else (2.2 if cut_pace == "slow" else 1.2)
        max_c = 1.8 if cut_pace == "fast" else (4.0 if cut_pace == "slow" else 2.5)
        beat_src = resolved_music if (resolved_music and os.path.exists(resolved_music)) else audio_path
        cut_durs = analyze_music_beats(beat_src, total_dur, min_cut=min_c, max_cut=max_c, max_cuts=8)
    print(f"🎯 Smart Highlight & Beat Sync: selecting {len(cut_durs)} high-energy moments...")
    cut_specs = select_smart_highlights(vids, cut_durs, cfg, trims=trims_dict)

    # Fast native FFmpeg audio mixing (avoids slow MoviePy frame/sample loops)
    tmp_aud_dir = tempfile.mkdtemp(prefix="ffaud_")
    mixed_audio_path = os.path.join(tmp_aud_dir, "mixed_audio.m4a")
    sfx_audio_path = os.path.join(tmp_aud_dir, "mixed_sfx.m4a")
    render_audio_path = resolved_music if music_only else audio_path
    try:
        if music_only:
            vol_val = 0.0 if not cfg.get("bgm_enabled", True) else min(1.5, max(0.4, float(cfg.get("bgm_volume", 0.12)) / 0.12 * 0.90))
            music_start = find_viral_music_offset(resolved_music, total_dur) if cfg.get("viral_drop_sync", True) else 0.0
            music_ss_args = ["-ss", f"{music_start:.3f}"] if music_start > 0.2 else []
            orig_mix = float(cfg.get("original_audio_mix", 0.20) or 0.0) if cfg.get("bgm_enabled", True) else 0.0
            amb_clip = cut_specs[0][0] if cut_specs else None
            amb_st = max(0.0, float(cut_specs[0][1])) if cut_specs else 0.0
            res_mix = None
            if orig_mix > 0.02 and amb_clip and _clip_has_audio(amb_clip):
                res_mix = subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-stream_loop", "-1", *music_ss_args, "-i", resolved_music,
                    "-stream_loop", "-1", "-ss", f"{amb_st:.3f}", "-i", amb_clip,
                    "-filter_complex",
                    f"[0:a]volume={vol_val:.3f}[m];[1:a]volume={min(0.6, orig_mix):.3f}[a];[m][a]amix=inputs=2:duration=first:dropout_transition=1:normalize=0,dynaudnorm=f=150:g=15[outa]",
                    "-map", "[outa]", "-t", f"{total_dur:.3f}",
                    "-c:a", "aac", "-b:a", "192k", mixed_audio_path
                ], capture_output=True, text=True)
            if res_mix is None or res_mix.returncode != 0 or not os.path.exists(mixed_audio_path):
                res_mix = subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-stream_loop", "-1", *music_ss_args, "-i", resolved_music, "-t", f"{total_dur:.3f}",
                    "-af", f"volume={vol_val:.3f},dynaudnorm=f=150:g=15",
                    "-c:a", "aac", "-b:a", "192k", mixed_audio_path
                ], capture_output=True, text=True)
            if res_mix.returncode == 0 and os.path.exists(mixed_audio_path):
                render_audio_path = mixed_audio_path
        elif cfg.get("bgm_enabled", True):
            bgm_vol = float(cfg.get("bgm_volume", 0.12))
            if resolved_music and os.path.exists(resolved_music):
                res_mix = subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", audio_path, "-stream_loop", "-1", "-i", resolved_music,
                    "-filter_complex",
                    f"[1:a]volume={bgm_vol:.3f}[b];[0:a][b]amix=inputs=2:duration=first:dropout_transition=1:normalize=0[outa]",
                    "-map", "[outa]", "-t", f"{total_dur:.3f}",
                    "-c:a", "aac", "-b:a", "192k", mixed_audio_path
                ], capture_output=True, text=True)
            else:
                bed_vol = max(0.01, min(0.20, 0.05 * (bgm_vol / 0.12)))
                res_mix = subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", audio_path, "-f", "lavfi", "-i", f"sine=frequency=55:sample_rate=44100:duration={total_dur:.3f}",
                    "-filter_complex",
                    f"[1:a]volume={bed_vol:.3f}[b];[0:a][b]amix=inputs=2:duration=first:normalize=0[outa]",
                    "-map", "[outa]", "-t", f"{total_dur:.3f}",
                    "-c:a", "aac", "-b:a", "192k", mixed_audio_path
                ], capture_output=True, text=True)
            if res_mix.returncode == 0 and os.path.exists(mixed_audio_path):
                render_audio_path = mixed_audio_path

        if cfg.get("sfx_enabled", True) and len(cut_specs) > 1:
            render_audio_path = mix_with_transition_sfx(render_audio_path, cut_specs, total_dur, sfx_audio_path)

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
