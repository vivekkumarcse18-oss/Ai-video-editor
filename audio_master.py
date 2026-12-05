import os
import subprocess
import numpy as np

BUILTIN_BGM_LIBRARY = [
    {"id": "phonk_drift", "name": "Phonk Drift 808", "mood": "High Energy / Gaming / Gym", "bpm": 130},
    {"id": "cinematic_tension", "name": "Cinematic Tension", "mood": "Storytelling / Mystery / Facts", "bpm": 95},
    {"id": "lofi_chill", "name": "Lo-Fi Chill Groove", "mood": "Vlogs / Study / Lifestyle", "bpm": 85},
    {"id": "upbeat_tech", "name": "Upbeat Tech Synth", "mood": "AI / Tech Reviews / Tutorials", "bpm": 120},
    {"id": "sad_emotional", "name": "Emotional Piano Pad", "mood": "Quotes / Shayari / Motivation", "bpm": 75},
    {"id": "action_riser", "name": "Action Trap Drop", "mood": "Reels Transitions / Cars / Sports", "bpm": 140},
]


def generate_builtin_bgm(preset_id, out_path, dur=24.0, sr=44100):
    """
    Synthesizes a clean, royalty-free stereo musical backing track locally via NumPy + FFmpeg
    (< 0.25s, zero network dependency) for instant 1-click creator use.
    """
    pid = (preset_id or "cinematic_tension").strip().lower()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    n = int(sr * max(4.0, float(dur)))
    t = np.linspace(0.0, float(dur), n, endpoint=False)

    if pid == "phonk_drift":
        beat_len = 60.0 / 130.0
        bt = np.mod(t, beat_len) / beat_len
        kick = np.sin(2 * np.pi * (110 * np.exp(-bt * 8.0) + 42) * bt) * np.exp(-bt * 6.5) * 0.55
        cowbell = np.sin(2 * np.pi * 540 * t) * (np.sin(2 * np.pi * 810 * t) * 0.5 + 0.5) * np.exp(-np.mod(t, beat_len * 0.5) * 16.0) * 0.22
        sub = np.sin(2 * np.pi * 55.0 * t) * 0.30
        mono = np.tanh((kick + cowbell + sub) * 1.1) * 0.65
    elif pid == "lofi_chill":
        beat_len = 60.0 / 85.0
        bt = np.mod(t, beat_len)
        chords = (
            np.sin(2 * np.pi * 220.0 * t) + 0.7 * np.sin(2 * np.pi * 261.6 * t) +
            0.6 * np.sin(2 * np.pi * 329.6 * t) + 0.45 * np.sin(2 * np.pi * 392.0 * t)
        ) * 0.12
        thump = np.sin(2 * np.pi * 65.0 * bt) * np.exp(-bt * 9.0) * 0.35
        mono = (chords * (0.75 + 0.25 * np.sin(2 * np.pi * 0.5 * t)) + thump) * 0.75
    elif pid == "upbeat_tech":
        step = np.floor(t * 4.0).astype(int) % 4
        freqs = np.array([261.63, 329.63, 392.0, 523.25])[step]
        arp = np.sin(2 * np.pi * freqs * t) * np.exp(-np.mod(t, 0.25) * 6.0) * 0.28
        pulse = np.sin(2 * np.pi * 130.8 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t)) * 0.25
        kick = np.sin(2 * np.pi * 75.0 * np.mod(t, 0.5)) * np.exp(-np.mod(t, 0.5) * 10.0) * 0.38
        mono = (arp + pulse + kick) * 0.75
    elif pid == "sad_emotional":
        step = np.floor(t / 3.0).astype(int) % 4
        roots = np.array([220.0, 174.61, 261.63, 196.0])[step]
        pad = (np.sin(2 * np.pi * roots * t) + 0.65 * np.sin(2 * np.pi * roots * 1.5 * t) + 0.45 * np.sin(2 * np.pi * roots * 1.189 * t)) * 0.16
        env = 0.6 + 0.4 * np.sin(2 * np.pi * 0.33 * t)
        mono = pad * env
    elif pid == "action_riser":
        beat_len = 60.0 / 140.0
        bt = np.mod(t, beat_len)
        kick = np.sin(2 * np.pi * (120 * np.exp(-bt * 12.0) + 45) * bt) * np.exp(-bt * 7.5) * 0.52
        hat = np.random.normal(0, 1, n) * np.exp(-np.mod(t, beat_len * 0.5) * 28.0) * 0.12
        bass = np.sin(2 * np.pi * 65.4 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 2.33 * t)) * 0.30
        mono = np.tanh(kick + hat + bass) * 0.65
    else:  # cinematic_tension
        pulse = 0.55 + 0.45 * np.sin(2 * np.pi * 1.58 * t)
        drone = (np.sin(2 * np.pi * 55.0 * t) + 0.6 * np.sin(2 * np.pi * 82.41 * t) + 0.3 * np.sin(2 * np.pi * 110.0 * t)) * pulse * 0.24
        hit = np.sin(2 * np.pi * 60.0 * np.mod(t, 1.26)) * np.exp(-np.mod(t, 1.26) * 6.0) * 0.35
        mono = drone + hit

    # Slight stereo Haas wideness + normalize cleanly to 16-bit PCM -> MP3
    delay = int(0.008 * sr)
    right = np.roll(mono, delay)
    stereo = np.column_stack([mono, right])
    peak = max(1e-4, float(np.max(np.abs(stereo))))
    pcm = (np.clip(stereo / peak * 0.82, -1.0, 1.0) * 32767.0).astype(np.int16)

    res = subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sr), "-ac", "2", "-i", "-",
        "-c:a", "libmp3lame", "-b:a", "192k", out_path
    ], input=pcm.tobytes(), capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"BGM synthesis failed: {res.stderr.decode('utf-8', errors='ignore')}")
    return out_path

def master_voice(raw_voice, out_voice):
    af_chain = (
        "highpass=f=85,lowpass=f=14500,afftdn=nf=-25,"
        "equalizer=f=120:t=q:w=1.2:g=3.5,equalizer=f=320:t=q:w=1.5:g=-2.5,"
        "equalizer=f=3500:t=q:w=1.5:g=3.0,"
        "acompressor=threshold=-18dB:ratio=3.5:attack=15:release=180:makeup=3,"
        "loudnorm=I=-14:TP=-1.5:LRA=7"
    )
    subprocess.run(["ffmpeg", "-y", "-i", raw_voice, "-af", af_chain, "-ar", "44100", "-ac", "2", "-b:a", "192k", out_voice], check=True)

def mix_voice_and_bgm(voice_path, bgm_path, final_audio_out):
    fc = (
        "[1:a]volume=0.22,aloop=loop=-1:size=2e+09[bgm];"
        "[bgm][0:a]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=350[ducked];"
        "[0:a][ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=7[out]"
    )
    subprocess.run(["ffmpeg", "-y", "-i", voice_path, "-i", bgm_path, "-filter_complex", fc, "-map", "[out]", "-ar", "44100", "-ac", "2", "-b:a", "192k", final_audio_out], check=True)
