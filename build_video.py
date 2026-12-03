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


def _normalize_social_url(url):
    """Resolves /share/reel/... redirects and strips tracking query params on Instagram URLs."""
    import re, requests
    from urllib.parse import urlparse, urlunparse
    u = str(url or "").strip()
    if not u.startswith("http"):
        return u
    if "instagram.com" in u or "instagr.am" in u:
        try:
            if "/share/" in u:
                r = requests.head(u, allow_redirects=True, timeout=8, headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36"
                })
                if r.url and "instagram.com" in r.url:
                    u = r.url
        except Exception:
            pass
        p = urlparse(u)
        m = re.search(r"/(reel|reels|p|tv)/([A-Za-z0-9_-]+)", p.path)
        if m:
            kind = "reel" if m.group(1) == "reels" else m.group(1)
            return f"https://www.instagram.com/{kind}/{m.group(2)}/"
        return urlunparse((p.scheme, p.netloc, p.path, "", "", ""))
    return u


def _fetch_instagram_embed_mp4(url, out_video_path, ua):
    """Fallback public Instagram embed/meta MP4 extractor when yt-dlp API is rate-limited."""
    import re, html as html_lib, requests
    m = re.search(r"/(reel|reels|p|tv)/([A-Za-z0-9_-]+)", url)
    if not m:
        return False, "Unrecognized Instagram URL format"
    kind = "reel" if m.group(1) == "reels" else m.group(1)
    code = m.group(2)
    embed_urls = [
        f"https://www.instagram.com/{kind}/{code}/embed/captioned/",
        f"https://www.instagram.com/p/{code}/embed/captioned/",
        f"https://www.instagram.com/{kind}/{code}/",
    ]
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.instagram.com/",
    }
    for eu in embed_urls:
        try:
            resp = requests.get(eu, headers=headers, timeout=15)
            if resp.status_code != 200 or not resp.text:
                continue
            body = resp.text.replace("\\u0026", "&").replace("\\/", "/").replace("\\u0025", "%")
            v_matches = []
            v_matches.extend(re.findall(r'<meta[^>]+property=["\']og:video(?::secure_url)?["\'][^>]+content=["\']([^"\']+)["\']', body))
            v_matches.extend(re.findall(r'"video_url"\s*:\s*"([^"]+)"', body))
            v_matches.extend(re.findall(r'<video[^>]+src=["\']([^"\']+)["\']', body))
            v_matches.extend(re.findall(r'"url"\s*:\s*"(https://[^"]*(?:scontent|cdninstagram|fbcdn)[^"]*\.mp4[^"]*)"', body))
            for raw_v in v_matches:
                vid_url = html_lib.unescape(raw_v)
                if not vid_url.startswith("http"):
                    continue
                vr = requests.get(vid_url, headers=headers, stream=True, timeout=30)
                if vr.status_code == 200:
                    with open(out_video_path, "wb") as f:
                        for chunk in vr.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
                    if os.path.exists(out_video_path) and os.path.getsize(out_video_path) > 5000:
                        return True, ""
        except Exception:
            continue
    return False, "Instagram login/IP wall on server — upload .mp4/.mp3 or use Built-in BGM / Song Search"


def download_instagram_reel(url, out_video_path, out_audio_path=None, base_dir=None):
    """
    Fetches BOTH Reference video (for style/cut/font analysis) AND extracts its song cleanly.
    Supports Instagram links, YouTube/Shorts links, direct .mp3/.mp4 URLs, and `ytsearch1:` song queries.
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

    vid_ok = False
    aud_ok = False
    last_err = ""

    if not is_search:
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
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=75)
                if res.returncode == 0 and os.path.exists(out_video_path) and os.path.getsize(out_video_path) > 1000:
                    vid_ok = True
                    break
                err_lines = [l.strip() for l in (res.stderr or res.stdout or "").splitlines() if l.strip()]
                if err_lines:
                    last_err = err_lines[-1]
            except Exception as e:
                last_err = str(e)

        # Fallback: public Instagram embed HTML extractor if yt-dlp failed on Instagram
        if not vid_ok and is_ig:
            emb_ok, emb_err = _fetch_instagram_embed_mp4(url, out_video_path, ua)
            if emb_ok:
                vid_ok = True
            elif emb_err:
                last_err = f"{last_err} | {emb_err}".strip(" |")

    # Extract song cleanly from downloaded video in <0.3s via FFmpeg
    if vid_ok and out_audio_path:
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

    # Audio-only / YouTube audio / ytsearch fallback (converts ANY downloaded audio format to MP3)
    if not aud_ok and out_audio_path:
        try:
            stem = os.path.splitext(out_audio_path)[0]
            for old_f in glob.glob(f"{stem}.*"):
                try: os.remove(old_f)
                except Exception: pass

            extra_yt = ["--extractor-args", "youtube:player_client=android,tv_embedded,ios"] if is_yt else []
            cmd_a = [
                "yt-dlp", "--no-playlist", "--geo-bypass", "--user-agent", ua,
                *extra_yt,
                "-f", "bestaudio[ext=m4a]/bestaudio/best",
                "-x", "--audio-format", "mp3", *cookies_args,
                "-o", f"{stem}.%(ext)s", url
            ]
            res_a = subprocess.run(cmd_a, capture_output=True, text=True, timeout=60)
            if os.path.exists(out_audio_path) and os.path.getsize(out_audio_path) > 500:
                aud_ok = True
            else:
                # Convert any non-mp3 downloaded stream (e.g. .m4a, .webm, .opus) cleanly via FFmpeg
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
            k_txt = " ".join(f"{{\\kf{per_cs}}}{w}" for w in words)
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


def score_clip_windows(clip_path, num_samples=32):
    """
    Fast OpenCV visual highlight detector (~0.2-0.5s):
    Scores timestamps by motion energy, sharpness (Laplacian), and visual exposure
    so Reels/Shorts pick engaging action moments instead of boring/static frames.
    """
    candidates = []
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return [(0.0, 1.0)]
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        dur = (frame_count / fps) if (fps > 0 and frame_count > 0) else probe_video_duration(clip_path)
        dur = max(0.3, float(dur))
        n = min(num_samples, max(6, int(dur * 2.0)))
        sample_times = np.linspace(0.0, max(0.05, dur - 0.35), n)

        prev_gray = None
        for idx, t in enumerate(sample_times):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            small = cv2.resize(frm, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            mean_luma = float(np.mean(gray))
            # Sharpness via Laplacian variance + brightness penalty on blank black/white fades
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            motion = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray))) if prev_gray is not None else 6.0
            prev_gray = gray.astype(np.float32)

            exposure_mult = 0.25 if (mean_luma < 14 or mean_luma > 244) else 1.0
            # Slight hook bias for early frames and dynamic action
            score = (motion * 2.2 + min(sharp, 800.0) * 0.04) * exposure_mult
            candidates.append((float(t), float(score)))
    finally:
        cap.release()

    return candidates if candidates else [(0.0, 1.0)]


def select_smart_highlights(video_paths, cut_durs, cfg=None, trims=None):
    """
    Human-editor-like highlight selector: extracts top visual-energy timestamps
    from long or multi-clip raw videos, avoids duplicate moments, respects trim bounds,
    and keeps chronological flow.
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

        cands = [c for c in score_clip_windows(vp, num_samples=min(42, max(16, int(src_dur * 1.5)))) if lo <= c[0] <= max(lo, hi - 0.3)]
        ranked = sorted(cands, key=lambda x: x[1], reverse=True)
        chosen = []
        min_gap = max(0.9, (eff_dur / max(len(cut_durs), 1)) * 0.45)

        for cand_t, _ in ranked:
            if all(abs(cand_t - ct) >= min_gap for ct in chosen):
                chosen.append(cand_t)
                if len(chosen) >= len(cut_durs):
                    break

        if len(chosen) < len(cut_durs):
            fallback_starts = np.linspace(lo, max(lo, hi - max_need), len(cut_durs))
            for ft in fallback_starts:
                if len(chosen) >= len(cut_durs):
                    break
                if all(abs(float(ft) - ct) >= 0.45 for ct in chosen):
                    chosen.append(float(ft))
            while len(chosen) < len(cut_durs):
                chosen.append(float(fallback_starts[len(chosen) % len(fallback_starts)]))

        chosen = sorted(chosen[:len(cut_durs)])
        for st, cd in zip(chosen, cut_durs):
            safe_st = min(max(lo, st), max(lo, hi - cd))
            cut_specs.append((vp, float(safe_st), float(cd)))
        return cut_specs

    clip_pools = {}
    clip_bounds = {}
    for vp in video_paths:
        sd = probe_video_duration(vp)
        lo, hi = _bounds(vp, sd)
        clip_bounds[vp] = (lo, hi)
        cands = [c for c in score_clip_windows(vp, num_samples=min(20, max(6, int(sd * 1.5)))) if lo <= c[0] <= max(lo, hi - 0.3)]
        clip_pools[vp] = sorted(cands, key=lambda x: x[1], reverse=True)

    used_per_clip = {vp: [] for vp in video_paths}
    for i, cd in enumerate(cut_durs):
        vp = video_paths[i % len(video_paths)]
        lo, hi = clip_bounds[vp]
        eff_dur = max(0.3, hi - lo)
        pick_t = lo
        for cand_t, _ in clip_pools[vp]:
            if all(abs(cand_t - ut) >= max(0.8, cd * 0.6) for ut in used_per_clip[vp]):
                pick_t = cand_t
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
        zoom_punch = cfg.get("zoom_punch", True)
        face_track = bool(cfg.get("face_track_crop", True))
        speed_ramp = bool(cfg.get("speed_ramp", False)) and len(cut_specs) > 1
        min_cut_d = min(max(0.15, float(cs[2])) for cs in cut_specs) if cut_specs else 1.0
        xf_dur = round(min(0.20, min_cut_d * 0.35), 3)
        use_xfade = bool(cfg.get("transitions_enabled", True)) and len(cut_specs) > 1 and xf_dur >= 0.08

        grade_filter = ""
        if grade_mode == "cinematic":
            grade_filter = ",eq=contrast=1.12:brightness=0.01:saturation=1.22"
        elif grade_mode == "vivid":
            grade_filter = ",eq=contrast=1.18:saturation=1.35"
        elif grade_mode == "dark":
            grade_filter = ",eq=contrast=1.14:brightness=-0.06:saturation=0.90"

        def _crop_expr(clip_path):
            cx = detect_subject_center_x(clip_path) if face_track else 0.5
            return f"crop={target_w}:{target_h}:x='max(0,min(iw-ow,(iw-ow)*{cx:.3f}))':y='(ih-oh)/2'"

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
                f"[0:v]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                f"{_crop_expr(single_path)},setsar=1,fps=30,format=yuv420p{grade_filter}[src_v]"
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
                    f"[{in_idx}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                    f"{_crop_expr(clip_path)},setsar=1{zoom_f},{pts_f},fps=30,format=yuv420p{grade_filter}[v{i}]"
                )
                concat_labels.append(f"[v{i}]")
                in_idx += 1

        if len(concat_labels) == 1:
            cur_v = "v0"
        elif use_xfade:
            trans_pool = ["fadewhite", "zoomin", "smoothleft", "wipeup", "smoothright", "dissolve"]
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
    print(f"🎬 Studio Master Export Mode: {quality_label} -> Canvas: {target_w}x{target_h} @ {bitrate}")
    print(f"🎛️ Edit Config: Grade={cfg['color_grade']}, Captions={cfg['captions_enabled']}({cfg['caption_color']}/{cfg['caption_size']}), Font={cfg.get('font_family','auto')}, Hook={cfg['hook_enabled']}, Transitions={cfg.get('transitions_enabled', True)}, BGM={cfg['bgm_enabled']}({cfg['bgm_volume']})")

    audio_path = os.path.join(base_dir, "audio", "voiceover.mp3")
    bgm_path = os.path.join(base_dir, "audio", "bgm.mp3")
    insta_bgm_path = os.path.join(base_dir, "audio", "insta_bgm.mp3")
    subs_path = os.path.join(base_dir, "audio", "subs.json")
    meta_path = os.path.join(base_dir, "metadata.json")
    out_path = os.path.join(base_dir, "Export", "final_video.mp4")

    # Resolve primary audio for Music-Only Highlights mode (prioritize fresh insta_bgm/bgm)
    resolved_music = insta_bgm_path if os.path.exists(insta_bgm_path) else (bgm_path if os.path.exists(bgm_path) else "")
    if not resolved_music:
        for af in sorted(glob.glob(os.path.join(base_dir, "audio", "*.*"))):
            if af.lower().endswith((".mp3", ".wav", ".m4a", ".aac")) and os.path.basename(af) not in ("voiceover.mp3", "raw_ai.mp3"):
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

    if music_only or not os.path.exists(audio_path):
        music_only = True
        if not resolved_music and vids:
            # Extract audio from reference/raw clip or synthesize beat so link-only YouTube Shorts also succeed
            os.makedirs(os.path.join(base_dir, "audio"), exist_ok=True)
            ext_aud = os.path.join(base_dir, "audio", "bgm.mp3")
            src_for_aud = ref_vid_cand if os.path.exists(ref_vid_cand) else vids[0]
            r_ext = subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", src_for_aud, "-vn", "-c:a", "libmp3lame", "-b:a", "192k", ext_aud
            ], capture_output=True)
            if r_ext.returncode == 0 and os.path.exists(ext_aud) and os.path.getsize(ext_aud) > 500:
                resolved_music = ext_aud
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
            res_mix = subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-stream_loop", "-1", "-i", resolved_music, "-t", f"{total_dur:.3f}",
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
