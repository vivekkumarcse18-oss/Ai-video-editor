import os, sys, glob, re, subprocess, shutil, tempfile, json
from build_video import (
    crop_and_pro_fx, get_export_resolution_and_bitrate, download_clip_from_url,
    download_instagram_reel, analyze_music_beats, select_smart_highlights,
    render_cuts_with_ffmpeg, probe_video_duration,
    detect_reference_text_style, apply_reference_text_style,
    apply_timeline_overrides, mix_with_transition_sfx,
    _normalize_social_url, filter_clean_video_segments, detect_clip_orientation_fix,
    analyze_video_type_and_plan, find_viral_music_offset,
    write_ass_subtitles, render_hook_banner_image, render_watermark_image, render_cta_banner_image
)
from edit_config import load_edit_config

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
BASE_DIR = os.environ.get("WORKSPACE_DIR", SCRIPT_DIR)
RAW_DIR = os.path.join(BASE_DIR, "Raw video")
EXPORT_DIR = os.path.join(BASE_DIR, "Export")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

def parse_silence_segments(video_path, noise_threshold="-30dB", min_silence=0.15):
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", video_path,
        "-vn",
        "-af", f"silencedetect=noise={noise_threshold}:d={min_silence}",
        "-f", "null", "-"
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="ignore")
    log = proc.stderr

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", log)
    if not dur_match:
        return [(0.0, 30.0)]
    hours, mins, secs = float(dur_match.group(1)), float(dur_match.group(2)), float(dur_match.group(3))
    total_duration = hours * 3600 + mins * 60 + secs

    starts = [float(m.group(1)) for m in re.finditer(r"silence_start:\s*(-?[\d\.]+)", log)]
    ends = [float(m.group(1)) for m in re.finditer(r"silence_end:\s*(-?[\d\.]+)", log)]

    speech_segments = []
    cursor = 0.0
    for i in range(len(starts)):
        s = max(0.0, starts[i])
        if (s - cursor) >= 0.12:
            speech_segments.append((cursor, s))
        if i < len(ends):
            cursor = ends[i]
        else:
            cursor = total_duration

    if (total_duration - cursor) >= 0.12:
        speech_segments.append((cursor, total_duration))

    if not speech_segments:
        speech_segments = [(0.0, min(total_duration, 60.0))]

    return speech_segments

def has_audio_stream(video_path):
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path],
            capture_output=True, text=True, timeout=10
        )
        return bool(res.stdout.strip())
    except Exception:
        return True

def run_vlog_pro():
    cfg = load_edit_config(BASE_DIR)
    target_w, target_h, bitrate, quality_label = get_export_resolution_and_bitrate(RAW_DIR)
    silence_thresh = cfg.get("silence_threshold", "-30dB")
    zoom_punch = cfg.get("zoom_punch", True)
    bgm_enabled = cfg.get("bgm_enabled", True)
    bgm_vol = float(cfg.get("bgm_volume", 0.12))
    color_grade = cfg.get("color_grade", "cinematic")
    print(f"🎬 Vlog Pro Export Mode: {quality_label} -> Canvas: {target_w}x{target_h} @ {bitrate}")
    print(f"🎛️ Edit Config: Silence={silence_thresh}, Zoom={zoom_punch}, BGM={bgm_enabled}({bgm_vol}), Grade={color_grade}")

    print("[1/4] Scanning Raw video folder for talking-head vlog clips...")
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
        vids = sorted([
            f for f in glob.glob(os.path.join(BASE_DIR, "videos", "*.*"))
            if f.lower().endswith((".mp4", ".mov", ".mkv"))
        ])
        if vids:
            print(f"No files in Raw video, falling back to {len(vids)} clips in videos/ folder.")
            raws = vids
        else:
            raise FileNotFoundError("Raw video folder mein apni clips (.mp4, .mov, .mkv) upload karein!")

    raws, trims_dict = apply_timeline_overrides(BASE_DIR, raws)
    print(f"Found {len(raws)} clip(s): {[os.path.basename(r) for r in raws]}")
    meta_obj = {}
    meta_p = os.path.join(BASE_DIR, "metadata.json")
    if os.path.exists(meta_p):
        try:
            meta_obj = json.load(open(meta_p, "r", encoding="utf-8"))
        except Exception:
            meta_obj = {}
    director_plan = analyze_video_type_and_plan(raws, has_voice=bool(glob.glob(os.path.join(AUDIO_DIR, "my_voice.*"))), meta=meta_obj)
    print(f"🧠 Pro AI Director -> {director_plan['label']} | {director_plan['why']}")
    if cfg.get("preset", "custom") == "custom" and not os.path.exists(os.path.join(BASE_DIR, "edit_config.json")):
        for k, v in director_plan["recommended"].items():
            if k in cfg:
                cfg[k] = v
        color_grade = cfg.get("color_grade", color_grade)
    print(f"[2/4] Detecting silence & smart highlights (noise: {silence_thresh}, min: 0.15s)...")

    # Auto-fetch song from Instagram Reel link if provided
    insta_mp3 = os.path.join(AUDIO_DIR, "insta_bgm.mp3")
    last_marker = os.path.join(BASE_DIR, "References", ".last_url")
    cached_u = open(last_marker, "r", encoding="utf-8").read().strip() if os.path.exists(last_marker) else ""
    for link_cand in [
        os.path.join(AUDIO_DIR, "insta_link.txt"),
        os.path.join(BASE_DIR, "References", "style_link.txt")
    ]:
        if os.path.exists(link_cand):
            raw_u = open(link_cand, "r", encoding="utf-8", errors="ignore").read().strip()
            u = next((ln.strip() for ln in raw_u.splitlines() if ln.strip().startswith("http")), "")
            if u:
                ref_vid = os.path.join(BASE_DIR, "References", "ref_sample.mp4")
                norm_u = _normalize_social_url(u)
                if not (os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500 and (cached_u == norm_u or cached_u == u)):
                    print(f"Fetching song from Instagram link: {u}...")
                    download_instagram_reel(u, ref_vid, out_audio_path=insta_mp3, base_dir=BASE_DIR)
                break

    bgm_path = insta_mp3 if (os.path.exists(insta_mp3) and os.path.getsize(insta_mp3) > 500) else os.path.join(AUDIO_DIR, "bgm.mp3")
    if not os.path.exists(bgm_path):
        for af in sorted(glob.glob(os.path.join(AUDIO_DIR, "*.*"))):
            if af.lower().endswith((".mp3", ".wav", ".m4a", ".aac")) and os.path.basename(af) not in ("voiceover.mp3", "raw_ai.mp3", "rhythm_beat.mp3"):
                bgm_path = af
                break
    has_bgm_file = os.path.exists(bgm_path) and os.path.getsize(bgm_path) > 500
    if not has_bgm_file and bgm_enabled:
        from audio_master import generate_builtin_bgm
        mood_id = director_plan["recommended"].get("bgm_preset", "lofi_chill")
        bgm_path = os.path.join(AUDIO_DIR, "bgm.mp3")
        generate_builtin_bgm(mood_id, bgm_path, dur=24.0)
        has_bgm_file = os.path.exists(bgm_path)
        print(f"🎵 Auto-Selected Matching Vlog Music ({mood_id})")

    clip_scan = []
    any_multicut_speech = False
    total_uncut_dur = 0.0
    for clip_path in raws:
        clip_has_audio = has_audio_stream(clip_path)
        segs = parse_silence_segments(clip_path, noise_threshold=silence_thresh) if clip_has_audio else [(0.0, probe_video_duration(clip_path))]
        segs = filter_clean_video_segments(clip_path, segs)
        if len(segs) >= 2:
            any_multicut_speech = True
        total_uncut_dur += sum(max(0.0, e - s) for s, e in segs)
        clip_scan.append((clip_path, clip_has_audio, segs))

    out_file = os.path.join(EXPORT_DIR, "pro_self_video.mp4")
    alt_file = os.path.join(EXPORT_DIR, "final_reel.mp4")

    my_voices = sorted(glob.glob(os.path.join(AUDIO_DIR, "my_voice.*")))
    has_my_voice = bool(my_voices)

    # If user uploaded long continuous/non-paused raw footage OR recorded a custom voiceover on top of clips,
    # automatically engage Pro Highlight Reel + Beat-Sync + xfade Transitions Editor!
    if has_my_voice or (not any_multicut_speech and total_uncut_dur > 12.0) or (not any_multicut_speech and has_bgm_file and total_uncut_dur > 6.0):
        print("🎯 Activating Pro Highlight Reel & Voice/Beat Transition Editor...")
        pace = cfg.get("cut_pace", "normal")
        min_c = 0.9 if pace == "fast" else (2.0 if pace == "slow" else 1.15)
        max_c = 1.7 if pace == "fast" else (3.6 if pace == "slow" else 2.3)
        voiceover_path = ""
        if has_my_voice:
            from audio_master import master_voice
            voiceover_path = os.path.join(AUDIO_DIR, "voiceover.mp3")
            master_voice(my_voices[0], voiceover_path)
            target_len = min(30.0, max(2.5, probe_video_duration(voiceover_path)))
            beat_src = voiceover_path
        else:
            cap_len = min(20.0, max(10.0, total_uncut_dur * 0.65)) if total_uncut_dur > 16.0 else max(5.0, total_uncut_dur * 0.85)
            if has_bgm_file:
                aud_dur = probe_video_duration(bgm_path)
                target_len = min(cap_len, aud_dur) if aud_dur >= 4.0 else cap_len
                beat_src = bgm_path
            else:
                target_len = cap_len
                beat_src = None
        beat_durs = analyze_music_beats(beat_src, target_len, min_cut=min_c, max_cut=max_c, max_cuts=8)
        cut_specs = select_smart_highlights(raws, beat_durs, cfg, trims=trims_dict)

        tmp_aud_dir = tempfile.mkdtemp(prefix="vlogaud_")
        try:
            mixed_aud = os.path.join(tmp_aud_dir, "vlog_bgm.m4a")
            sfx_aud = os.path.join(tmp_aud_dir, "vlog_sfx.m4a")
            if voiceover_path and os.path.exists(voiceover_path):
                if has_bgm_file and bgm_enabled:
                    subprocess.run([
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", voiceover_path, "-stream_loop", "-1", "-i", bgm_path,
                        "-filter_complex", f"[1:a]volume={bgm_vol:.3f}[b];[0:a][b]amix=inputs=2:duration=first:dropout_transition=1:normalize=0[outa]",
                        "-map", "[outa]", "-t", f"{target_len:.3f}",
                        "-c:a", "aac", "-b:a", "192k", mixed_aud
                    ], check=True)
                else:
                    shutil.copy2(voiceover_path, mixed_aud)
            elif has_bgm_file and bgm_enabled:
                vol_val = min(1.5, max(0.5, bgm_vol / 0.12 * 0.90))
                subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-stream_loop", "-1", "-i", bgm_path, "-t", f"{target_len:.3f}",
                    "-af", f"volume={vol_val:.3f},dynaudnorm=f=150:g=15",
                    "-c:a", "aac", "-b:a", "192k", mixed_aud
                ], check=True)
            elif clip_scan[0][1]:
                subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", raws[0], "-t", f"{target_len:.3f}", "-vn",
                    "-af", "dynaudnorm=f=150:g=15",
                    "-c:a", "aac", "-b:a", "192k", mixed_aud
                ], check=True)
            else:
                subprocess.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", f"anullsrc=channel_layout=stereo:sample_rate=44100:d={target_len:.3f}",
                    "-c:a", "aac", "-b:a", "128k", mixed_aud
                ], check=True)

            hook_title = ""
            meta_path = os.path.join(BASE_DIR, "metadata.json")
            if os.path.exists(meta_path):
                try:
                    hook_title = (json.load(open(meta_path, "r", encoding="utf-8")).get("title") or "").strip()
                except Exception:
                    hook_title = ""

            hl_cfg = dict(cfg)
            ref_vid_cand = os.path.join(BASE_DIR, "References", "ref_sample.mp4")
            if os.path.exists(ref_vid_cand):
                ref_txt = detect_reference_text_style(ref_vid_cand)
                if ref_txt.get("has_text"):
                    hl_cfg = apply_reference_text_style(hl_cfg, ref_txt)

            subs = []
            subs_path = os.path.join(AUDIO_DIR, "subs.json")
            if voiceover_path and os.path.exists(voiceover_path):
                try:
                    from auto_pilot import transcribe_my_voice
                    transcribe_my_voice(voiceover_path, subs_path)
                    subs = json.load(open(subs_path, "r", encoding="utf-8"))
                except Exception:
                    subs = []
            hl_cfg["captions_enabled"] = bool(cfg.get("captions_enabled", True) and subs)
            hl_cfg["hook_enabled"] = bool(cfg.get("hook_enabled", True) and hook_title)
            hl_cfg["transitions_enabled"] = bool(cfg.get("transitions_enabled", True))
            final_aud = mixed_aud
            if cfg.get("sfx_enabled", True) and len(cut_specs) > 1:
                final_aud = mix_with_transition_sfx(mixed_aud, cut_specs, target_len, sfx_aud)
            render_cuts_with_ffmpeg(
                cut_specs=cut_specs,
                audio_path=final_aud,
                out_path=out_file,
                total_dur=target_len,
                target_w=target_w,
                target_h=target_h,
                bitrate=bitrate,
                cfg=hl_cfg,
                subs=subs,
                hook_title=hook_title
            )
        finally:
            shutil.rmtree(tmp_aud_dir, ignore_errors=True)

        if os.path.exists(out_file):
            try:
                shutil.copy2(out_file, alt_file)
                shutil.copy2(out_file, os.path.join(EXPORT_DIR, "final_video.mp4"))
            except Exception:
                pass
            print(f"DONE! Pro Highlight Vlog/Reel exported to: {out_file}")
            return
        raise RuntimeError("Failed to generate pro_self_video.mp4")

    inputs = []
    filters = []
    cin = ""
    a_cin = ""
    total_segments = 0
    total_out_dur = 0.0
    in_idx = 0
    transitions_on = bool(cfg.get("transitions_enabled", True))
    fit_mode = (cfg.get("fit_mode") or "crop").strip().lower()

    for clip_path, clip_has_audio, raw_segs in clip_scan:
        clip_name = os.path.basename(clip_path)
        segs = []
        for ss, ee in raw_segs:
            if (ee - ss) > 3.6:
                cur_t = ss
                while cur_t < ee - 0.8:
                    nxt_t = min(ee, cur_t + 2.6)
                    if (ee - nxt_t) < 0.8:
                        nxt_t = ee
                    segs.append((cur_t, nxt_t))
                    cur_t = nxt_t
            else:
                segs.append((ss, ee))

        k = len(segs)
        print(f"   -> {clip_name}: Kept {k} active segments (audio={clip_has_audio})")

        v_in_idx = in_idx
        inputs.extend(["-i", clip_path])
        in_idx += 1

        if clip_has_audio:
            a_in_ref = f"[{v_in_idx}:a]"
        else:
            a_in_idx = in_idx
            inputs.extend(["-f", "lavfi", "-t", "300", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
            in_idx += 1
            a_in_ref = f"[{a_in_idx}:a]"

        rot_fx = "hflip,vflip," if detect_clip_orientation_fix(clip_path) == 180 else ""
        if fit_mode == "blur_fit":
            filters.append(f"[{v_in_idx}:v]{rot_fx}split=2[vbgr_{v_in_idx}][vfgr_{v_in_idx}]")
            filters.append(f"[vbgr_{v_in_idx}]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},boxblur=22:3,eq=brightness=-0.12[vbg_{v_in_idx}]")
            filters.append(f"[vfgr_{v_in_idx}]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease[vfg_{v_in_idx}]")
            vchain = f"[vbg_{v_in_idx}][vfg_{v_in_idx}]overlay=(W-w)/2:(H-h)/2,setsar=1,fps=30,format=yuv420p"
        else:
            vchain = f"[{v_in_idx}:v]{rot_fx}scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},setsar=1,fps=30,format=yuv420p"
        achain = f"{a_in_ref}aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"

        vl = [f"[v{v_in_idx}_{j}]" for j in range(k)]
        al = [f"[a{v_in_idx}_{j}]" for j in range(k)]

        if k == 1:
            vchain += vl[0]
            achain += al[0]
        else:
            vchain += f",split={k}" + "".join(vl)
            achain += f",asplit={k}" + "".join(al)

        filters.append(vchain)
        filters.append(achain)

        for j in range(k):
            ss, ee = segs[j]
            total_out_dur += max(0.1, float(ee) - float(ss))
            flash_fx = ",fade=t=in:st=0:d=0.07:color=white" if (transitions_on and total_segments > 0 and j % 2 == 1) else ""
            if zoom_punch and j % 3 == 1:
                vfilter = f"{vl[j]}trim=start={ss:.3f}:end={ee:.3f},setpts=PTS-STARTPTS,scale=trunc(iw*1.08/2)*2:trunc(ih*1.08/2)*2,crop={target_w}:{target_h},setsar=1{flash_fx}[sv{total_segments}]"
            elif zoom_punch and j % 3 == 2:
                vfilter = f"{vl[j]}trim=start={ss:.3f}:end={ee:.3f},setpts=PTS-STARTPTS,scale=trunc(iw*1.14/2)*2:trunc(ih*1.14/2)*2,crop={target_w}:{target_h},setsar=1{flash_fx}[sv{total_segments}]"
            else:
                vfilter = f"{vl[j]}trim=start={ss:.3f}:end={ee:.3f},setpts=PTS-STARTPTS{flash_fx}[sv{total_segments}]"

            afilter = f"{al[j]}atrim=start={ss:.3f}:end={ee:.3f},asetpts=PTS-STARTPTS[sa{total_segments}]"
            filters.append(vfilter)
            filters.append(afilter)
            cin += f"[sv{total_segments}][sa{total_segments}]"
            a_cin += f"[sa{total_segments}]"
            total_segments += 1

    if total_segments == 0:
        raise RuntimeError("No active speech segments detected in any clips.")

    print(f"[3/4] Concatenating {total_segments} dynamic cuts with {target_w}x{target_h} vertical formatting...")
    filters.append(f"{cin}concat=n={total_segments}:v=1:a=1[mergedv][mergeda]")

    # Generate Hinglish Auto-Captions for Talking-Head speech cuts
    temp_dir = tempfile.mkdtemp(prefix="vlogpro_")
    try:
        subs = []
        if cfg.get("captions_enabled", True) and any(cs[1] for cs in clip_scan):
            try:
                speech_wav = os.path.join(temp_dir, "cut_speech.wav")
                a_inputs, a_filters, a_concat = [], [], ""
                a_idx_cnt, a_seg_cnt = 0, 0
                for cp, ch_aud, r_segs in clip_scan:
                    if not ch_aud:
                        continue
                    a_inputs.extend(["-i", cp])
                    cur_s = []
                    for ss, ee in r_segs:
                        if (ee - ss) > 3.6:
                            ct = ss
                            while ct < ee - 0.8:
                                nt = min(ee, ct + 2.6)
                                if (ee - nt) < 0.8:
                                    nt = ee
                                cur_s.append((ct, nt))
                                ct = nt
                        else:
                            cur_s.append((ss, ee))
                    for ss, ee in cur_s:
                        a_filters.append(f"[{a_idx_cnt}:a]atrim=start={ss:.3f}:end={ee:.3f},asetpts=PTS-STARTPTS,aresample=16000,aformat=channel_layouts=mono[ca{a_seg_cnt}]")
                        a_concat += f"[ca{a_seg_cnt}]"
                        a_seg_cnt += 1
                    a_idx_cnt += 1
                if a_seg_cnt > 0:
                    a_filters.append(f"{a_concat}concat=n={a_seg_cnt}:v=0:a=1[speechout]")
                    r_sp = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *a_inputs, "-filter_complex", ";".join(a_filters), "-map", "[speechout]", speech_wav], capture_output=True)
                    if r_sp.returncode == 0 and os.path.exists(speech_wav):
                        from auto_pilot import transcribe_my_voice
                        subs_p = os.path.join(AUDIO_DIR, "subs.json")
                        transcribe_my_voice(speech_wav, subs_p)
                        subs = json.load(open(subs_p, "r", encoding="utf-8"))
                        print(f"✍️ Auto-Generated {len(subs)} Hinglish Captions for Talking-Head Vlog!")
            except Exception as cap_e:
                print(f"Caption transcription skipped cleanly: {cap_e}")

        has_bgm = bgm_enabled and os.path.exists(bgm_path)
        grade_vf = ""
        if color_grade == "vivid":
            grade_vf = ",eq=contrast=1.15:saturation=1.35"
        elif color_grade == "dark":
            grade_vf = ",eq=contrast=1.12:brightness=-0.06:saturation=0.90"
        elif color_grade == "cinematic":
            grade_vf = ",eq=contrast=1.08:saturation=1.15"

        any_clip_audio = any(cs[1] for cs in clip_scan)
        if has_bgm:
            m_off = find_viral_music_offset(bgm_path, total_out_dur) if cfg.get("viral_drop_sync", True) else 0.0
            if m_off > 0.2:
                inputs.extend(["-stream_loop", "-1", "-ss", f"{m_off:.3f}", "-i", bgm_path])
            else:
                inputs.extend(["-stream_loop", "-1", "-i", bgm_path])
            bgm_idx = in_idx
            in_idx += 1
            if any_clip_audio:
                print("[4/4] Ducking background music under speech audio...")
                filters.append(
                    f"[mergeda]asplit=2[ma_sc][ma_mix];"
                    f"[{bgm_idx}:a]volume={max(0.16, bgm_vol):.3f}[bgm];"
                    f"[bgm][ma_sc]sidechaincompress=threshold=0.03:ratio=5:attack=40:release=300[ducked];"
                    f"[ma_mix][ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,dynaudnorm=f=150:g=15[outa]"
                )
            else:
                print("[4/4] Mixing full background music onto silent video...")
                vol_val = min(1.5, max(0.5, bgm_vol / 0.12 * 0.90))
                filters.append(
                    f"[mergeda]anullsink;"
                    f"[{bgm_idx}:a]volume={vol_val:.3f},atrim=0:{total_out_dur:.3f},asetpts=PTS-STARTPTS,dynaudnorm=f=150:g=15[outa]"
                )
        else:
            print("[4/4] Normalizing speech audio cleanly with dynaudnorm...")
            filters.append("[mergeda]dynaudnorm=f=150:g=15[outa]")

        cur_v = "mergedv"
        if grade_vf:
            filters.append(f"[{cur_v}]{grade_vf.lstrip(',')}[vgrade]")
            cur_v = "vgrade"

        hook_title = (meta_obj.get("title") or "").strip()
        if cfg.get("hook_enabled", True) and hook_title:
            h_img = render_hook_banner_image(hook_title, target_w=target_w, bar_color=cfg.get("hook_color", "red"), font_family=cfg.get("font_family", "auto"))
            h_png = os.path.join(temp_dir, "hook.png")
            h_img.save(h_png)
            h_dur = min(float(cfg.get("hook_duration", 4.0)), max(1.0, total_out_dur))
            inputs.extend(["-i", h_png])
            filters.append(f"[{cur_v}][{in_idx}:v]overlay=x=(W-w)/2:y={int(target_h * 0.14)}:repeatlast=1:enable='between(t,0,{h_dur:.3f})'[vhook]")
            cur_v = "vhook"
            in_idx += 1

        if cfg.get("captions_enabled", True) and subs:
            ass_p = os.path.join(temp_dir, "subs.ass")
            write_ass_subtitles(subs, ass_p, target_w, target_h, cfg)
            filters.append(f"[{cur_v}]ass=subs.ass[vsub]")
            cur_v = "vsub"

        wm_txt = (cfg.get("watermark_text") or "").strip()
        if wm_txt:
            w_img = render_watermark_image(wm_txt, target_w=target_w)
            w_png = os.path.join(temp_dir, "wm.png")
            w_img.save(w_png)
            inputs.extend(["-i", w_png])
            pad_m = max(18, int(28 * (target_w / 1080.0)))
            filters.append(f"[{cur_v}][{in_idx}:v]overlay=x=W-w-{pad_m}:y={pad_m + 18}:repeatlast=1[vwm]")
            cur_v = "vwm"
            in_idx += 1

        cta_txt = (cfg.get("cta_text") or "").strip()
        if cta_txt and total_out_dur >= 2.2:
            c_img = render_cta_banner_image(cta_txt, target_w=target_w, accent_color=cfg.get("hook_color", "red"), font_family=cfg.get("font_family", "auto"))
            c_png = os.path.join(temp_dir, "cta.png")
            c_img.save(c_png)
            inputs.extend(["-i", c_png])
            cta_st = max(0.0, total_out_dur - 1.8)
            filters.append(f"[{cur_v}][{in_idx}:v]overlay=x=(W-w)/2:y={int(target_h * 0.78)}:repeatlast=1:enable='between(t,{cta_st:.3f},{total_out_dur:.3f})'[vcta]")
            cur_v = "vcta"
            in_idx += 1

        filter_complex = ";".join(filters)
        abs_out = os.path.abspath(out_file)
        buf_size = f"{int(bitrate.replace('k',''))*2}k"
        crf_val = "21" if target_w >= 2160 else ("24" if target_w <= 720 else "23")
        ff_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", f"[{cur_v}]", "-map", "[outa]",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-crf", crf_val, "-maxrate", bitrate, "-bufsize", buf_size,
            "-pix_fmt", "yuv420p", "-r", "30",
            "-c:a", "aac", "-b:a", "192k",
            "-threads", "0",
            "-movflags", "+faststart",
            abs_out
        ]

        print(f"Encoding master pro vlog at {target_w}x{target_h} ({bitrate})...")
        proc = subprocess.Popen(ff_cmd, cwd=temp_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        last_pct = -5
        if proc.stdout:
            for line in proc.stdout:
                line = line.strip()
                sec_done = None
                if line.startswith("out_time="):
                    hms = line.split("=", 1)[1].strip().split(":")
                    if len(hms) == 3:
                        try: sec_done = float(hms[0]) * 3600 + float(hms[1]) * 60 + float(hms[2])
                        except Exception: sec_done = None
                elif line.startswith("out_time_us="):
                    try: sec_done = float(line.split("=", 1)[1]) / 1_000_000.0
                    except Exception: sec_done = None
                if sec_done is not None and total_out_dur > 0:
                    pct = max(0, min(98, int((sec_done / total_out_dur) * 100)))
                    if pct >= last_pct + 8:
                        last_pct = pct
                        print(f"[PROGRESS] {pct}%", flush=True)
        err_out = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Vlog Pro FFmpeg failed (code {rc}): {err_out[-400:]}")
        print("[PROGRESS] 100%", flush=True)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    if os.path.exists(out_file):
        try:
            shutil.copy2(out_file, alt_file)
            shutil.copy2(out_file, os.path.join(EXPORT_DIR, "final_video.mp4"))
        except Exception:
            pass
        print(f"DONE! Pro Self-Vlog Editor exported to: {out_file}")
    else:
        raise RuntimeError("Failed to generate pro_self_video.mp4")

if __name__ == "__main__":
    run_vlog_pro()
