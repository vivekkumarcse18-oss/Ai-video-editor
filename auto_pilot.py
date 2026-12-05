from audio_master import master_voice, mix_voice_and_bgm
import os, glob, json, shutil, asyncio, subprocess, requests, edge_tts
from build_video import build_video, download_clip_from_url, download_instagram_reel, _normalize_social_url, analyze_video_type_and_plan
from upload_youtube import upload_video
from edit_config import load_edit_config

import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
BASE_DIR = os.environ.get("WORKSPACE_DIR", SCRIPT_DIR)
RAW_DIR = os.path.join(BASE_DIR, "Raw video")
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
os.makedirs(VIDEOS_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

async def generate_ai_voice(text, audio_out, subs_out, rate="+12%"):
    communicate = edge_tts.Communicate(text, "hi-IN-MadhurNeural", rate=rate, pitch="+2Hz", boundary="WordBoundary")
    words = []
    sentences = []
    with open(audio_out, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                st = chunk["offset"] / 10000000.0
                dur = chunk["duration"] / 10000000.0
                words.append({"word": chunk["text"], "start": st, "end": st + dur})
            elif chunk["type"] == "SentenceBoundary":
                st = chunk["offset"] / 10000000.0
                dur = chunk["duration"] / 10000000.0
                sentences.append({"text": chunk["text"], "start": st, "end": st + dur})
    if words:
        grouped = [
            {
                "text": " ".join(x["word"] for x in words[i:i+3]),
                "start": words[i]["start"],
                "end": words[min(i+2, len(words)-1)]["end"]
            }
            for i in range(0, len(words), 3)
        ]
    else:
        grouped = sentences
    json.dump(grouped, open(subs_out, "w", encoding="utf-8"), ensure_ascii=False)

_DEV_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "फ़": "f", "ड़": "r", "ढ़": "rh",
}
_DEV_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऋ": "ri",
}
_DEV_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ृ": "ri",
    "ं": "n", "ँ": "n", "ः": "h", "्": "",
}


def devanagari_to_hinglish(text):
    """Converts any Devanagari Hindi words output by Whisper into readable Roman Hinglish."""
    if not text or not any("\u0900" <= c <= "\u097F" for c in text):
        return text
    out = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
        elif ch in _DEV_CONSONANTS:
            base = _DEV_CONSONANTS[ch]
            nxt = text[i + 1] if (i + 1) < n else ""
            if nxt == "्":
                out.append(base)
                i += 1
            elif nxt in _DEV_MATRAS:
                out.append(base + _DEV_MATRAS[nxt])
                i += 1
            else:
                nxt_ch = nxt
                is_word_end = (i + 1 >= n) or nxt_ch.isspace() or nxt_ch in ".,!?;:-"
                out.append(base if is_word_end else (base + "a"))
        elif ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
        elif ch == "।":
            out.append(".")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def transcribe_my_voice(audio_out, subs_out):
    from faster_whisper import WhisperModel
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        audio_out,
        word_timestamps=True,
        beam_size=1,
        vad_filter=True,
        initial_prompt="Casual Hinglish Romanized Hindi speech: Aaj hum baat karne wale hain, yeh dekho bhai sabse best trick, video end tak dekhna."
    )
    words = []
    for seg in segments:
        for w in (seg.words or []):
            clean_w = devanagari_to_hinglish((w.word or "").strip())
            if clean_w:
                words.append({"word": clean_w, "start": w.start, "end": w.end})
    grouped = [
        {
            "text": " ".join(x["word"] for x in words[i:i+3]),
            "start": words[i]["start"],
            "end": words[min(i+2, len(words)-1)]["end"]
        }
        for i in range(0, len(words), 3)
    ]
    json.dump(grouped, open(subs_out, "w", encoding="utf-8"), ensure_ascii=False)

def download_yt_links(links_file):
    links = [l.strip() for l in open(links_file, "r", encoding="utf-8") if l.strip().startswith("http")]
    if not links:
        return False, ""
    for f in os.listdir(VIDEOS_DIR):
        os.remove(os.path.join(VIDEOS_DIR, f))
    downloaded = 0
    last_err = ""
    for i, url in enumerate(links, 1):
        print(f"Downloading YouTube video {i}/{len(links)}: {url}...")
        out_tpl = os.path.join(VIDEOS_DIR, f"{i:02d}.mp4")
        ok, err = download_clip_from_url(url, out_tpl, base_dir=BASE_DIR)
        if ok:
            downloaded += 1
        else:
            last_err = err
            print(f"Warning: could not download {url}: {err}")
    return downloaded > 0, last_err

def fetch_wikimedia_video(query):
    headers = {"User-Agent": "YTShortsBot/1.0 (contact@example.com)"}
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:video {query}",
        "gsrnamespace": 6,
        "gsrlimit": 5,
        "prop": "videoinfo",
        "viprop": "url",
        "format": "json"
    }
    r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=headers, timeout=20).json()
    pages = list(r.get("query", {}).get("pages", {}).values())
    for p in pages:
        u = p.get("videoinfo", [{}])[0].get("url")
        if u and u.lower().endswith((".mp4", ".webm")):
            vr = requests.get(u, headers=headers, timeout=40)
            if len(vr.content) > 50000:
                return vr.content
    return None

def download_moving_videos(queries):
    for f in os.listdir(VIDEOS_DIR):
        os.remove(os.path.join(VIDEOS_DIR, f))
    for i, q in enumerate(queries, 1):
        print(f"Fetching HD moving clip {i}/{len(queries)}: {q}...")
        short_q = " ".join([w for w in q.replace(",", "").split() if len(w) > 2][:3])
        try:
            vid_bytes = fetch_wikimedia_video(short_q)
            if vid_bytes:
                with open(os.path.join(VIDEOS_DIR, f"{i:02d}.mp4"), "wb") as f:
                    f.write(vid_bytes)
        except Exception:
            pass

def run_autopilot():
    meta_path = os.path.join(BASE_DIR, "metadata.json")
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    audio_out = os.path.join(AUDIO_DIR, "voiceover.mp3")
    subs_out = os.path.join(AUDIO_DIR, "subs.json")
    os.makedirs(AUDIO_DIR, exist_ok=True)
    my_voices = glob.glob(os.path.join(AUDIO_DIR, "my_voice.*"))
    links_file = os.path.join(RAW_DIR, "links.txt")
    script_text = (meta.get("script") or "").strip()
    raws = sorted([
        f for f in glob.glob(os.path.join(RAW_DIR, "*.*"))
        if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
    ])
    # Auto-fetch song & style from Reference/Instagram/YouTube audio link if pasted in Music & Ref tab
    for link_cand in [
        os.path.join(AUDIO_DIR, "insta_link.txt"),
        os.path.join(BASE_DIR, "References", "style_link.txt")
    ]:
        if os.path.exists(link_cand):
            raw_u = open(link_cand, "r", encoding="utf-8", errors="ignore").read().strip()
            u = next((ln.strip() for ln in raw_u.splitlines() if ln.strip().startswith("http")), "")
            if u:
                ref_vid = os.path.join(BASE_DIR, "References", "ref_sample.mp4")
                insta_mp3 = os.path.join(AUDIO_DIR, "insta_bgm.mp3")
                last_marker = os.path.join(BASE_DIR, "References", ".last_url")
                cached_u = open(last_marker, "r", encoding="utf-8").read().strip() if os.path.exists(last_marker) else ""
                norm_u = _normalize_social_url(u)
                need_fetch = not (os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500 and (cached_u == norm_u or cached_u == u))
                if need_fetch:
                    print(f"Fetching song & style from link: {u}...")
                    vid_ok, aud_ok, err = download_instagram_reel(u, ref_vid, out_audio_path=insta_mp3, base_dir=BASE_DIR)
                    if not aud_ok and not os.path.exists(os.path.join(AUDIO_DIR, "bgm.mp3")) and not my_voices and not script_text:
                        if not raws:
                            raise RuntimeError(f"Link se music fetch nahi ho paya ({err}). Kripya Song ka naam likh kar search karein ya .mp3/.mp4 upload karein!")
                        print(f"⚠️ Link se music blocked hai ({err}) — video type dekh kar Auto Pro BGM / clip audio use ho raha hai.")
                if os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500:
                    shutil.copy2(insta_mp3, os.path.join(AUDIO_DIR, "bgm.mp3"))
                break

    bgm_files = [
        f for f in sorted(glob.glob(os.path.join(AUDIO_DIR, "*.*")))
        if f.lower().endswith((".mp3", ".wav", ".m4a", ".aac"))
        and os.path.basename(f) not in ("voiceover.mp3", "raw_ai.mp3", "rhythm_beat.mp3")
    ]
    has_links = os.path.exists(links_file) and any(
        l.strip().startswith("http") for l in open(links_file, "r", encoding="utf-8", errors="ignore")
    )
    music_only_mode = False

    if my_voices:
        print("1. Using YOUR REAL VOICE + Auto-Generating Captions...")
        master_voice(my_voices[0], audio_out)
        transcribe_my_voice(audio_out, subs_out)
    elif script_text:
        print("1. Generating Energetic Voice + Captions...")
        raw_ai = os.path.join(AUDIO_DIR, "raw_ai.mp3")
        cfg = load_edit_config(BASE_DIR)
        asyncio.run(generate_ai_voice(script_text, raw_ai, subs_out, rate=cfg.get("voice_speed", "+12%")))
        master_voice(raw_ai, audio_out)
    elif bgm_files or raws or has_links:
        print("1. Music & Visual Highlights Shorts Mode detected (Beat-Sync + Auto Transitions)...")
        music_only_mode = True
        with open(subs_out, "w", encoding="utf-8") as sf:
            json.dump([], sf)
        if not bgm_files and raws:
            extracted_bgm = os.path.join(AUDIO_DIR, "bgm.mp3")
            res_ext = subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", raws[0], "-vn", "-c:a", "libmp3lame", "-b:a", "192k", extracted_bgm
            ], capture_output=True)
            if res_ext.returncode != 0 or not os.path.exists(extracted_bgm) or os.path.getsize(extracted_bgm) < 1000:
                from audio_master import generate_builtin_bgm
                plan = analyze_video_type_and_plan(raws, has_voice=False, meta=meta)
                mood = plan["recommended"].get("bgm_preset", "cinematic_tension")
                print(f"🧠 Pro AI Director -> {plan['label']} | Auto-synthesizing '{mood}' track...")
                generate_builtin_bgm(mood, extracted_bgm, dur=24.0)
    else:
        raise ValueError("No voiceover script or music provided! Please paste a script, upload music, or add a video clip.")

    yt_ok, yt_err = (False, "")
    if has_links:
        yt_ok, yt_err = download_yt_links(links_file)

    if yt_ok and raws:
        for i, r in enumerate(raws, 1):
            shutil.copy(r, os.path.join(VIDEOS_DIR, f"raw_{i:02d}.mp4"))
        print(f"2. Merged {len(raws)} local raw clip(s) + downloaded link clips!")
    elif yt_ok:
        print("2. Downloaded video link(s) from Raw video/links.txt!")
    elif raws:
        for f in os.listdir(VIDEOS_DIR):
            os.remove(os.path.join(VIDEOS_DIR, f))
        for i, r in enumerate(raws, 1):
            shutil.copy(r, os.path.join(VIDEOS_DIR, f"{i:02d}.mp4"))
        print(f"2. Using {len(raws)} local clips from Raw video folder!")
    else:
        print("2. Fetching Free Moving HD Video Clips...")
        prompts = meta.get("prompts") or ["miami sunset city", "modern architecture neon", "street lights night"]
        download_moving_videos(prompts)
        if not glob.glob(os.path.join(VIDEOS_DIR, "*.mp4")):
            reason = f" ({yt_err})" if yt_err else ""
            raise RuntimeError(f"YouTube download blocked on cloud server{reason}. Please upload an .mp4 clip directly in Step 2 -> Video Clips!")

    print("3. Rendering Pro Studio Master Edit (Highlights + Transitions + Effects)...")
    build_video(music_only=music_only_mode)
    print("DONE! Video Saved in Export/final_video.mp4!")

if __name__ == "__main__":
    run_autopilot()