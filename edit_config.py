import os
import re
import json
import copy

DEFAULT_EDIT_CONFIG = {
    "captions_enabled": True,
    "caption_color": "yellow",       # yellow, white, cyan, green, red, orange, pink
    "caption_size": "medium",        # small, medium, large
    "caption_position": "bottom",    # top, center, bottom
    "hook_enabled": True,
    "hook_color": "red",             # red, blue, purple, green, black, gold
    "hook_duration": 4.0,
    "progress_bar_enabled": True,
    "progress_bar_color": "red",     # red, blue, green, gold, white
    "color_grade": "cinematic",      # cinematic, vivid, dark, natural
    "bgm_enabled": True,
    "bgm_volume": 0.12,
    "voice_speed": "+12%",           # -8%, +0%, +12%, +22%
    "cut_pace": "normal",            # fast, normal, slow
    "silence_threshold": "-30dB",    # -24dB, -30dB, -38dB
    "zoom_punch": True,
    "transitions_enabled": True,
    "font_family": "auto",           # auto, impact_bold, clean_sans, editorial_serif, heavy_pop
    "text_box_style": "auto",        # auto, dark_pill, outline_shadow, color_banner
    "aspect_ratio": "9:16",          # 9:16 (Reels/Shorts), 1:1 (Square), 16:9 (YouTube)
    "watermark_text": "",            # optional @handle overlay
    "cta_text": "",                  # optional end-screen CTA ("FOLLOW FOR MORE")
    "karaoke_highlight": True,       # active word-by-word highlight in ASS subtitles
    "face_track_crop": True,         # OpenCV active face/subject auto-center crop
    "sfx_enabled": True,             # whoosh/beat SFX on cut transitions
    "speed_ramp": False,             # subtle tempo variation across highlight cuts
    "fit_mode": "crop",              # crop (Full 9:16 Fill) or blur_fit (Full Horizontal + Blur Bg)
    "original_audio_mix": 0.20,      # 0.0 to 0.50 ambient clip audio blended under BGM
    "viral_drop_sync": True,         # auto-seek song's highest-energy drop/chorus instead of 0.0s intro
    "preset": "custom",
    "quality": "auto"                # auto, 720p, 1080p, 4k
}

PRO_PRESETS = {
    "hormozi": {
        "label": "Hormozi Viral",
        "desc": "Big yellow/white pop captions, Karaoke highlight, fast cuts & whoosh SFX",
        "config": {
            "preset": "hormozi",
            "font_family": "impact_bold",
            "text_box_style": "outline_shadow",
            "caption_color": "yellow",
            "caption_size": "large",
            "caption_position": "center",
            "karaoke_highlight": True,
            "color_grade": "vivid",
            "cut_pace": "fast",
            "zoom_punch": True,
            "transitions_enabled": True,
            "sfx_enabled": True,
            "speed_ramp": False,
            "hook_color": "red",
        }
    },
    "cinematic": {
        "label": "Cinematic Travel",
        "desc": "Editorial serif typography, film grade, smooth transitions & speed ramps",
        "config": {
            "preset": "cinematic",
            "font_family": "editorial_serif",
            "text_box_style": "outline_shadow",
            "caption_color": "white",
            "caption_size": "medium",
            "caption_position": "bottom",
            "karaoke_highlight": False,
            "color_grade": "cinematic",
            "cut_pace": "normal",
            "zoom_punch": True,
            "transitions_enabled": True,
            "sfx_enabled": True,
            "speed_ramp": True,
            "hook_color": "black",
        }
    },
    "dark_motivation": {
        "label": "Motivational Dark",
        "desc": "Moody dark contrast, heavy centered text, intense beats & SFX",
        "config": {
            "preset": "dark_motivation",
            "font_family": "heavy_pop",
            "text_box_style": "dark_pill",
            "caption_color": "white",
            "caption_size": "large",
            "caption_position": "center",
            "karaoke_highlight": True,
            "color_grade": "dark",
            "cut_pace": "fast",
            "zoom_punch": True,
            "transitions_enabled": True,
            "sfx_enabled": True,
            "speed_ramp": True,
            "hook_color": "gold",
        }
    },
    "tech_clean": {
        "label": "Tech & Review",
        "desc": "Clean cyan sans captions, red progress bar & crisp fast cuts",
        "config": {
            "preset": "tech_clean",
            "font_family": "clean_sans",
            "text_box_style": "dark_pill",
            "caption_color": "cyan",
            "caption_size": "medium",
            "caption_position": "bottom",
            "karaoke_highlight": True,
            "color_grade": "cinematic",
            "cut_pace": "fast",
            "progress_bar_enabled": True,
            "progress_bar_color": "cyan",
            "zoom_punch": True,
            "transitions_enabled": True,
            "sfx_enabled": True,
            "speed_ramp": False,
            "hook_color": "blue",
        }
    },
}


def apply_pro_preset(base_dir, preset_id):
    pid = (preset_id or "").strip().lower()
    if pid not in PRO_PRESETS:
        return None
    cfg = load_edit_config(base_dir)
    cfg.update(PRO_PRESETS[pid]["config"])
    save_edit_config(base_dir, cfg)
    return cfg


def generate_topic_script(topic, lang="hinglish"):
    """Generates varied high-retention Indian Hinglish/English hook titles, scripts, tags & B-roll prompts."""
    t = re.sub(r"\s+", " ", str(topic or "").strip()) or "Success Mindset"
    short_t = t[:34].upper()
    low = t.lower()
    words = [w for w in re.sub(r"[^a-zA-Z0-9 ]", "", t).split() if len(w) > 2][:3]
    base_tag = " ".join(words) or "cinematic city"

    if lang == "english":
        hook = f"THE TRUTH ABOUT {short_t}"
        script = (
            f"Wait 5 seconds! Most people get {t} completely wrong. "
            f"Number one: focus on consistent daily execution before chasing shortcuts. "
            f"Number two: eliminate noisy distractions while building momentum. "
            f"Save this reel right now so you never forget!"
        )
        prompts = [f"{base_tag} aesthetic", "cinematic city night lights", "minimalist workspace dark"]
    elif any(k in low for k in ["gym", "fit", "workout", "body", "diet", "run", "health"]):
        hook = f"{short_t} REALITY"
        script = (
            f"Bhai sach suno! {t} me log ek hi galti baar-baar karte hain. "
            f"Bina proper recovery aur daily discipline ke koi result tikta nahi hai. "
            f"Kal se nahi, aaj ke session se form par focus shuru karo — farq 21 din me dikhega!"
        )
        prompts = [f"gym workout dark lighting {base_tag}", "athlete running sunrise", "fitness dumbbell cinematic"]
    elif any(k in low for k in ["ai", "tech", "code", "coding", "app", "phone", "laptop", "tool"]):
        hook = f"{short_t} HACK"
        script = (
            f"Yeh trick aapke ghanton bachayegi! {t} ka smart tareeka 90% log use hi nahi karte. "
            f"Sahi workflow set kar lo to wahi kaam 5 minute me pro level par ho jata hai. "
            f"Is video ko abhi save karo aur dost ko zaroor bhejo!"
        )
        prompts = [f"futuristic neon tech {base_tag}", "coding laptop dark aesthetic", "digital hologram screen"]
    elif any(k in low for k in ["money", "paisa", "business", "finance", "stock", "earn", "rich"]):
        hook = f"{short_t} RULE"
        script = (
            f"Dhyan se suno! {t} sirf luck ka game nahi, smart system ka game hai. "
            f"Pehle ek high-value skill strong karo, phir uska compounding effect dekho. "
            f"Aisi hi real growth tips ke liye abhi follow karo!"
        )
        prompts = [f"luxury modern skyline {base_tag}", "minimalist dark office", "city traffic timelapse night"]
    else:
        hook = f"{short_t} KA SECRET"
        script = (
            f"Ek second ruko! {t} ke baare me yeh baat aapko shayad kisi ne nahi batayi. "
            f"Chhote daily steps aur sahi direction mil jaye to result double speed se aata hai. "
            f"Abhi is reel ko save kar lo aur comment me apna goal zaroor likho!"
        )
        prompts = [f"{base_tag} motion", "aesthetic golden hour city", "dramatic clouds nature"]

    tags = [w.lower() for w in words] + ["shorts", "reels", "viral", "hindi"]
    return {"title": hook, "script": script, "tags": tags, "prompts": prompts}

COLOR_RGB_MAP = {
    "yellow": (255, 230, 0),
    "white": (255, 255, 255),
    "cyan": (0, 235, 255),
    "green": (34, 197, 94),
    "red": (239, 68, 68),
    "orange": (249, 115, 22),
    "pink": (244, 114, 182),
    "blue": (37, 99, 235),
    "purple": (147, 51, 234),
    "black": (20, 20, 24),
    "gold": (234, 179, 8)
}

COLOR_ALIASES = {
    "yellow": ["yellow", "peela", "pila", "gold"],
    "white": ["white", "safed", "svet"],
    "cyan": ["cyan", "sky", "aqua", "light blue"],
    "green": ["green", "hara"],
    "red": ["red", "laal", "lal"],
    "orange": ["orange", "narangi"],
    "pink": ["pink", "gulabi"],
    "blue": ["blue", "neela", "nila"],
    "purple": ["purple", "violet", "jamuni"],
    "black": ["black", "kala", "dark"],
    "gold": ["gold", "golden", "sunahra"]
}


def get_config_path(base_dir):
    return os.path.join(base_dir, "edit_config.json")


def load_edit_config(base_dir):
    """Loads per-workspace edit_config.json merged with studio defaults."""
    cfg = copy.deepcopy(DEFAULT_EDIT_CONFIG)
    cfg_path = get_config_path(base_dir)
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception:
            pass
    return cfg


def save_edit_config(base_dir, cfg):
    """Persists edit_config.json cleanly."""
    os.makedirs(base_dir, exist_ok=True)
    cfg_path = get_config_path(base_dir)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return cfg


def _detect_color(text, allowed):
    for color in allowed:
        for alias in COLOR_ALIASES.get(color, [color]):
            if re.search(rf"\b{re.escape(alias)}\b", text):
                return color
    return None


def _has_any(text, phrases):
    return any(p in text for p in phrases)


def apply_chat_command(user_msg, base_dir, meta_path):
    """
    Parses natural-language Hinglish/English editing instructions from chat,
    updates edit_config.json and metadata.json as needed, and returns:
    (reply_text, applied_changes_list, updated_config, meta_updated, trigger_render)
    """
    raw = (user_msg or "").strip()
    msg = raw.lower()
    cfg = load_edit_config(base_dir)
    changes = []
    meta_updated = False
    trigger_render = False

    meta = {"title": "", "description": "", "tags": [], "categoryId": "22", "privacyStatus": "public", "script": "", "prompts": []}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                meta.update(loaded)
        except Exception:
            pass

    # 1. Reset command
    if _has_any(msg, ["reset settings", "default settings", "reset edit", "sab reset", "reset all"]):
        cfg = copy.deepcopy(DEFAULT_EDIT_CONFIG)
        save_edit_config(base_dir, cfg)
        return (
            "🔄 All video edit settings have been reset to studio defaults (Yellow medium captions, Red hook banner, Cinematic grade, Normal pace).",
            ["Reset all edit settings to defaults"],
            cfg,
            False,
            False
        )

    # 2. Explicit script or title/banner text updates
    script_match = re.match(r"^(?:script|voiceover|text)\s*[:\-]\s*(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    if script_match:
        new_script = script_match.group(1).strip()
        meta["script"] = new_script
        meta_updated = True
        changes.append(f"Script updated ({len(new_script.split())} words)")

    title_match = re.match(r"^(?:title|banner|hook)\s*[:\-]\s*(.+)$", raw, flags=re.IGNORECASE)
    if title_match:
        new_title = title_match.group(1).strip().strip('"\'')
        meta["title"] = new_title
        cfg["hook_enabled"] = bool(new_title)
        meta_updated = True
        changes.append(f"Hook/Title set to '{new_title}'")

    # 3. Captions controls
    if _has_any(msg, ["caption", "subtitle", "subs", "text"]):
        if _has_any(msg, ["no caption", "hide caption", "remove caption", "caption off", "disable caption",
                          "caption hata", "hata do caption", "subtitle hata", "no subtitle", "without caption"]):
            cfg["captions_enabled"] = False
            changes.append("Captions turned OFF")
        elif _has_any(msg, ["show caption", "enable caption", "caption on", "add caption", "caption lagao", "caption chalu"]):
            cfg["captions_enabled"] = True
            changes.append("Captions turned ON")

        c_col = _detect_color(msg, ["yellow", "white", "cyan", "green", "red", "orange", "pink"])
        if c_col:
            cfg["caption_enabled"] = True
            cfg["captions_enabled"] = True
            cfg["caption_color"] = c_col
            changes.append(f"Caption color -> {c_col.upper()}")

        if _has_any(msg, ["large", "big", "bada", "badi", "mota", "huge"]):
            cfg["captions_enabled"] = True
            cfg["caption_size"] = "large"
            changes.append("Caption size -> LARGE")
        elif _has_any(msg, ["small", "chota", "chhota", "mini", "tiny"]):
            cfg["captions_enabled"] = True
            cfg["caption_size"] = "small"
            changes.append("Caption size -> SMALL")
        elif _has_any(msg, ["medium", "normal size"]):
            cfg["caption_size"] = "medium"
            changes.append("Caption size -> MEDIUM")

        if _has_any(msg, ["top", "upar", "upper"]):
            cfg["captions_enabled"] = True
            cfg["caption_position"] = "top"
            changes.append("Caption position -> TOP")
        elif _has_any(msg, ["center", "middle", "beech", "mid"]):
            cfg["captions_enabled"] = True
            cfg["caption_position"] = "center"
            changes.append("Caption position -> CENTER")
        elif _has_any(msg, ["bottom", "neeche", "niche", "lower"]):
            cfg["captions_enabled"] = True
            cfg["caption_position"] = "bottom"
            changes.append("Caption position -> BOTTOM")

    # 4. Hook banner controls
    if _has_any(msg, ["banner", "hook"]) and not title_match:
        if _has_any(msg, ["no banner", "hide banner", "remove banner", "banner off", "banner hata", "hook hata", "no hook", "remove hook"]):
            cfg["hook_enabled"] = False
            changes.append("Hook Banner turned OFF")
        elif _has_any(msg, ["show banner", "banner on", "enable banner", "banner lagao", "show hook"]):
            cfg["hook_enabled"] = True
            changes.append("Hook Banner turned ON")

        b_col = _detect_color(msg, ["red", "blue", "purple", "green", "black", "gold"])
        if b_col:
            cfg["hook_enabled"] = True
            cfg["hook_color"] = b_col
            changes.append(f"Hook Banner color -> {b_col.upper()}")

    # 5. Progress bar controls
    if "progress" in msg:
        if _has_any(msg, ["no progress", "hide progress", "remove progress", "progress off", "progress bar hata", "progress hata"]):
            cfg["progress_bar_enabled"] = False
            changes.append("Progress Bar turned OFF")
        elif _has_any(msg, ["show progress", "progress on", "progress lagao"]):
            cfg["progress_bar_enabled"] = True
            changes.append("Progress Bar turned ON")
        p_col = _detect_color(msg, ["red", "blue", "green", "gold", "white"])
        if p_col:
            cfg["progress_bar_enabled"] = True
            cfg["progress_bar_color"] = p_col
            changes.append(f"Progress Bar color -> {p_col.upper()}")

    # 6. BGM / Music controls
    if _has_any(msg, ["music", "bgm", "background audio", "gaana", "song"]):
        if _has_any(msg, ["no music", "no bgm", "mute music", "remove music", "music off", "bgm off", "music hata", "bgm hata", "band"]):
            cfg["bgm_enabled"] = False
            changes.append("Background Music muted/disabled")
        elif _has_any(msg, ["music on", "bgm on", "enable music", "add music", "music lagao"]):
            cfg["bgm_enabled"] = True
            changes.append("Background Music enabled")
        if _has_any(msg, ["low", "kam", "soft", "quiet", "halka", "dheema", "reduce", "down"]):
            cfg["bgm_enabled"] = True
            cfg["bgm_volume"] = 0.05
            changes.append("BGM Volume -> LOW (5%)")
        elif _has_any(msg, ["high", "loud", "zyada", "jyada", "badhao", "up", "tez"]):
            cfg["bgm_enabled"] = True
            cfg["bgm_volume"] = 0.25
            changes.append("BGM Volume -> HIGH (25%)")
        elif _has_any(msg, ["medium", "normal"]):
            cfg["bgm_enabled"] = True
            cfg["bgm_volume"] = 0.12
            changes.append("BGM Volume -> NORMAL (12%)")

    # 7. Voice speed
    if _has_any(msg, ["voice", "speech", "speaking", "awaaz"]):
        if _has_any(msg, ["fast", "tez", "speed up", "jaldi"]):
            cfg["voice_speed"] = "+22%"
            changes.append("AI Voice speed -> FAST (+22%)")
        elif _has_any(msg, ["slow", "dheema", "aaram"]):
            cfg["voice_speed"] = "+0%"
            changes.append("AI Voice speed -> CALM (+0%)")
        elif _has_any(msg, ["normal", "medium"]):
            cfg["voice_speed"] = "+12%"
            changes.append("AI Voice speed -> ENERGETIC (+12%)")

    # 8. Pacing / Cuts / Silence / Zoom
    if _has_any(msg, ["fast cut", "fast pace", "tez cut", "jaldi cut", "quick cut", "fast cuts"]):
        cfg["cut_pace"] = "fast"
        changes.append("Clip cut pacing -> FAST")
    elif _has_any(msg, ["slow cut", "slow pace", "dheema cut", "long clips", "slow cuts"]):
        cfg["cut_pace"] = "slow"
        changes.append("Clip cut pacing -> SLOW")
    elif _has_any(msg, ["normal cut", "normal pace"]):
        cfg["cut_pace"] = "normal"
        changes.append("Clip cut pacing -> NORMAL")

    if "zoom" in msg:
        if _has_any(msg, ["no zoom", "zoom off", "remove zoom", "zoom hata", "disable zoom"]):
            cfg["zoom_punch"] = False
            changes.append("Dynamic Punch-Zoom -> OFF")
        elif _has_any(msg, ["zoom on", "add zoom", "punch zoom", "enable zoom"]):
            cfg["zoom_punch"] = True
            changes.append("Dynamic Punch-Zoom -> ON")

    if _has_any(msg, ["no transition", "remove transition", "transition off", "transition hata", "hard cut"]):
        cfg["transitions_enabled"] = False
        changes.append("Dynamic Transitions (xfade) -> OFF (Hard Cuts)")
    elif _has_any(msg, ["add transition", "transitions on", "enable transition", "reel effect", "pro edit"]):
        cfg["transitions_enabled"] = True
        cfg["zoom_punch"] = True
        changes.append("Pro Transitions & Dynamic Effects -> ON")

    if _has_any(msg, ["serif", "editorial font", "classic font", "georgia"]):
        cfg["font_family"] = "editorial_serif"
        changes.append("Font Style -> EDITORIAL SERIF")
    elif _has_any(msg, ["impact", "condensed", "tall font", "viral font"]):
        cfg["font_family"] = "impact_bold"
        changes.append("Font Style -> IMPACT BOLD")
    elif _has_any(msg, ["heavy font", "block font", "thick font", "bold pop"]):
        cfg["font_family"] = "heavy_pop"
        changes.append("Font Style -> HEAVY POP")
    elif _has_any(msg, ["clean font", "modern font", "sans", "minimal font"]):
        cfg["font_family"] = "clean_sans"
        changes.append("Font Style -> CLEAN SANS")
    if _has_any(msg, ["no box", "outline only", "shadow only", "transparent box"]):
        cfg["text_box_style"] = "outline_shadow"
        changes.append("Caption Background -> OUTLINE & SHADOW")
    elif _has_any(msg, ["pill box", "black box", "dark box"]):
        cfg["text_box_style"] = "dark_pill"
        changes.append("Caption Background -> DARK PILL")

    if _has_any(msg, ["tight cut", "aggressive cut", "tighter"]):
        cfg["silence_threshold"] = "-24dB"
        changes.append("Jump-cut silence threshold -> TIGHT (-24dB)")
    elif _has_any(msg, ["gentle cut", "keep pause"]):
        cfg["silence_threshold"] = "-38dB"
        changes.append("Jump-cut silence threshold -> GENTLE (-38dB)")

    # 9. Color Grade / Filter
    if _has_any(msg, ["no filter", "natural look", "natural color", "filter hata", "no color"]):
        cfg["color_grade"] = "natural"
        changes.append("Color Grade -> NATURAL (Raw)")
    elif _has_any(msg, ["vivid", "vibrant", "bright", "colorful"]):
        cfg["color_grade"] = "vivid"
        changes.append("Color Grade -> VIVID")
    elif _has_any(msg, ["dark look", "moody", "dark vignette"]):
        cfg["color_grade"] = "dark"
        changes.append("Color Grade -> DARK MOODY")
    elif _has_any(msg, ["cinematic", "warm", "davinci"]):
        cfg["color_grade"] = "cinematic"
        changes.append("Color Grade -> CINEMATIC WARM")

    # 10. Quality
    if _has_any(msg, ["4k", "ultra hd", "2160"]):
        cfg["quality"] = "4k"
        meta["quality"] = "4k"
        meta_updated = True
        changes.append("Export Quality -> 4K Ultra HD")
    elif _has_any(msg, ["720", "turbo", "fast quality", "speed quality"]):
        cfg["quality"] = "720p"
        meta["quality"] = "720p"
        meta_updated = True
        changes.append("Export Quality -> 720p Turbo Fast")
    elif _has_any(msg, ["1080", "full hd"]):
        cfg["quality"] = "1080p"
        meta["quality"] = "1080p"
        meta_updated = True
        changes.append("Export Quality -> 1080p Full HD")
    elif _has_any(msg, ["auto quality"]):
        cfg["quality"] = "auto"
        meta["quality"] = "auto"
        meta_updated = True
        changes.append("Export Quality -> AUTO")

    # 10b. Pro Studio options (Aspect ratio, Presets, Watermark, CTA, Karaoke, SFX, Speed Ramp, Face Track)
    if _has_any(msg, ["hormozi", "viral preset"]):
        cfg.update(PRO_PRESETS["hormozi"])
        changes.append("Applied Preset -> HORMOZI VIRAL")
    elif _has_any(msg, ["cinematic preset", "travel preset", "cinematic style"]):
        cfg.update(PRO_PRESETS["cinematic"])
        changes.append("Applied Preset -> CINEMATIC TRAVEL")
    elif _has_any(msg, ["dark motivation", "motivational preset", "dark preset"]):
        cfg.update(PRO_PRESETS["dark_motivation"])
        changes.append("Applied Preset -> MOTIVATIONAL DARK")
    elif _has_any(msg, ["tech preset", "tech review", "clean preset"]):
        cfg.update(PRO_PRESETS["tech_clean"])
        changes.append("Applied Preset -> TECH & REVIEW")

    if _has_any(msg, ["16:9", "landscape", "youtube wide"]):
        cfg["aspect_ratio"] = "16:9"
        changes.append("Aspect Ratio -> 16:9 (Widescreen)")
    elif _has_any(msg, ["1:1", "square", "insta post"]):
        cfg["aspect_ratio"] = "1:1"
        changes.append("Aspect Ratio -> 1:1 (Square)")
    elif _has_any(msg, ["9:16", "vertical", "shorts ratio", "reel ratio"]):
        cfg["aspect_ratio"] = "9:16"
        changes.append("Aspect Ratio -> 9:16 (Vertical)")

    wm_match = re.search(r"(?:watermark|handle)\s*[:=]\s*([^\n]+)", raw, flags=re.I)
    if wm_match:
        cfg["watermark_text"] = wm_match.group(1).strip()[:28]
        changes.append(f"Watermark set to '{cfg['watermark_text']}'")
    elif _has_any(msg, ["no watermark", "remove watermark", "watermark hata"]):
        cfg["watermark_text"] = ""
        changes.append("Watermark -> OFF")

    cta_match = re.search(r"(?:cta|outro|end screen)\s*[:=]\s*([^\n]+)", raw, flags=re.I)
    if cta_match:
        cfg["cta_text"] = cta_match.group(1).strip()[:36]
        changes.append(f"End-Screen CTA set to '{cfg['cta_text']}'")

    if _has_any(msg, ["karaoke off", "no karaoke"]):
        cfg["karaoke_highlight"] = False
        changes.append("Word Karaoke Highlight -> OFF")
    elif _has_any(msg, ["karaoke on", "word highlight"]):
        cfg["karaoke_highlight"] = True
        changes.append("Word Karaoke Highlight -> ON")

    if _has_any(msg, ["no sfx", "sfx off", "remove whoosh"]):
        cfg["sfx_enabled"] = False
        changes.append("Transition Whoosh SFX -> OFF")
    elif _has_any(msg, ["sfx on", "whoosh on", "add sfx"]):
        cfg["sfx_enabled"] = True
        changes.append("Transition Whoosh SFX -> ON")

    if _has_any(msg, ["speed ramp", "slow mo", "slowmo"]):
        cfg["speed_ramp"] = not _has_any(msg, ["no speed ramp", "speed ramp off"])
        changes.append(f"Dynamic Speed Ramp -> {'ON' if cfg['speed_ramp'] else 'OFF'}")

    if _has_any(msg, ["face track off", "no face track"]):
        cfg["face_track_crop"] = False
        changes.append("Face Auto-Track Crop -> OFF")
    elif _has_any(msg, ["face track on", "track face"]):
        cfg["face_track_crop"] = True
        changes.append("Face Auto-Track Crop -> ON")

    # 11. Re-edit / Render trigger
    if _has_any(msg, ["re-edit", "reedit", "render again", "apply changes", "apply & re-edit",
                      "dubara edit", "dobara edit", "edit karo", "video banao", "generate now", "apply now"]):
        trigger_render = True

    # Persist updates
    cfg.pop("caption_enabled", None)
    if changes:
        save_edit_config(base_dir, cfg)
    if meta_updated:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    # Show current config query
    if not changes and not trigger_render and _has_any(msg, ["show setting", "current setting", "settings", "status", "kya setting"]):
        summary = (
            f"🎛️ Current Video Edit Settings:\n"
            f"• Captions: {'ON' if cfg['captions_enabled'] else 'OFF'} ({cfg['caption_color']}, {cfg['caption_size']}, {cfg['caption_position']})\n"
            f"• Hook Banner: {'ON' if cfg['hook_enabled'] else 'OFF'} ({cfg['hook_color']})\n"
            f"• Progress Bar: {'ON' if cfg['progress_bar_enabled'] else 'OFF'} ({cfg['progress_bar_color']})\n"
            f"• Color Grade: {cfg['color_grade'].upper()} | Zoom: {'ON' if cfg['zoom_punch'] else 'OFF'}\n"
            f"• BGM: {'ON (' + str(int(cfg['bgm_volume']*100)) + '%)' if cfg['bgm_enabled'] else 'OFF'} | Voice: {cfg['voice_speed']}\n"
            f"• Cut Pace: {cfg['cut_pace'].upper()} | Quality: {cfg['quality'].upper()}"
        )
        return summary, [], cfg, False, False

    # Construct reply
    if changes and trigger_render:
        bullet = "\n".join(f"• {c}" for c in changes)
        reply = f"✅ Applied your edits:\n{bullet}\n\n🎬 Re-rendering your video now with these settings!"
        return reply, changes, cfg, meta_updated, True
    elif changes:
        bullet = "\n".join(f"• {c}" for c in changes)
        reply = (
            f"✅ Settings updated as requested:\n{bullet}\n\n"
            f"Click **\"⚡ Apply & Re-Edit Video\"** below (or type **\"re-edit\"**) to render the updated video in your play area!"
        )
        return reply, changes, cfg, meta_updated, False
    elif trigger_render:
        return "🎬 Starting video re-edit with your current settings! You can watch it in the play area once finished.", [], cfg, False, True

    # Helpful conversational fallback if no direct command matched
    if _has_any(msg, ["caption", "sub", "subtitle", "timing"]):
        reply = "✍️ Try commands like: `Caption white & large`, `Caption center me karo`, or `No caption` to customize captions directly!"
    elif _has_any(msg, ["sound", "audio", "voice", "bgm", "music", "volume"]):
        reply = "🎙️ Try commands like: `Music low karo`, `No music`, or `Voice fast karo` to adjust audio mix!"
    elif _has_any(msg, ["quality", "4k", "1080p", "resolution"]):
        reply = "📺 Try `4K quality` or `1080p` to switch export resolution immediately!"
    elif _has_any(msg, ["slow", "time", "speed", "render", "fast"]):
        reply = "⚡ Try `Fast cuts`, `Slow cuts`, or `Re-edit` to adjust pacing and re-render!"
    else:
        reply = (
            "🤖 Main aapke commands se video edit kar sakta hoon! Examples:\n"
            "• `Caption white aur bada karo`\n"
            "• `No banner` ya `Title: My Awesome Vlog`\n"
            "• `Music low karo` ya `No music`\n"
            "• `Fast cuts`, `No zoom`, `Natural look`, `4K quality`\n"
            "• `Re-edit` (updated video turant render karne ke liye)"
        )
    return reply, [], cfg, False, False
