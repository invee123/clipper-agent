"""Deterministic signal extraction, dead-air jump-cutting, and smart motion/face tracking."""
import json
import os
import re
import subprocess
import wave

import numpy as np


HYPE_RE = re.compile(
    r"(?:\b(?:lmao|lmfao|wtf|omg|cooked|insane|crazy|dead|holy|w)\b|no way|ain'?t no way|clip|\U0001f525|\U0001f480|\U0001f62d|\U0001f602)",
    re.I,
)


def _est_tokens(text):
    return int(len(text) / 3.6) + 1


def _hms(sec):
    sec = int(round(max(0.0, sec)))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _extract_chat_text(renderer):
    runs = (renderer.get("message") or {}).get("runs") or []
    parts = []
    for r in runs:
        if "text" in r:
            parts.append(r["text"])
        elif "emoji" in r:
            em = r["emoji"]
            sh = em.get("shortcuts") or []
            parts.append(sh[0] if sh else (em.get("emojiId") or ""))
    return "".join(parts).strip()


def parse_live_chat(path, vod_dur=None, bin_s=5.0):
    """Parse yt-dlp live_chat.json NDJSON into binned velocity + hype z-scores."""
    counts = {}
    hypes = {}
    total = 0
    max_t = float(vod_dur) if vod_dur else None

    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            action = obj.get("replayChatItemAction")
            if not action:
                continue
            off_ms = action.get("videoOffsetTimeMsec")
            if off_ms is None:
                continue
            try:
                t = float(off_ms) / 1000.0
            except (TypeError, ValueError):
                continue
            if t < 0 or (max_t is not None and t > max_t):
                continue
            msg_text = ""
            for act in action.get("actions") or []:
                item = (act.get("addChatItemAction") or {}).get("item") or {}
                ren = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
                if ren:
                    msg_text = _extract_chat_text(ren)
                    if msg_text:
                        break
            if not msg_text:
                continue
            b = str(int(t // bin_s))
            counts[b] = counts.get(b, 0) + 1
            if HYPE_RE.search(msg_text):
                hypes[b] = hypes.get(b, 0) + 1
            total += 1

    if not counts:
        return {"bin_s": bin_s, "bins": {}, "total_msgs": 0}

    scores = np.array([counts[b] + 2 * hypes.get(b, 0) for b in counts], dtype=np.float64)
    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med)))
    scale = max(mad * 1.4826, 1.0)

    bins = {}
    for b, c in counts.items():
        h = hypes.get(b, 0)
        z = ((c + 2 * h) - med) / scale
        bins[b] = {"count": c, "hype": h, "z": round(float(z), 2)}
    return {"bin_s": bin_s, "bins": bins, "total_msgs": total}


def _score_audio_rms(rms_db, bin_s=1.0):
    """Compute headroom-aware loudness baseline, scale, and spike list from per-bin RMS dB values."""
    arr = np.array(rms_db, dtype=np.float64)
    active = arr[arr > -60.0]
    if len(active) == 0:
        active = arr if len(arr) else np.array([-60.0])
    med = float(np.median(active))
    mad = float(np.median(np.abs(active - med)))
    sym_scale = max(mad * 1.4826, 2.0)
    p95 = float(np.percentile(active, 95))
    up_scale = max((p95 - med) / 1.645, 1.5)
    # Use the tighter upper-tail scale when mastered/compressed audio sits near ceiling.
    scale = min(sym_scale, up_scale)

    spikes = []
    for idx, db in enumerate(rms_db):
        z = (db - med) / scale
        if z >= 1.8 and db > -40.0:
            spikes.append({"t": round(idx * bin_s, 2), "db": round(db, 1), "z": round(float(z), 2)})

    return {
        "bin_s": bin_s,
        "rms_db": [round(float(x), 1) for x in rms_db],
        "median_db": round(med, 1),
        "mad_db": round(mad, 2),
        "scale_db": round(scale, 2),
        "spikes": spikes,
    }


def extract_audio_energy(audio_path, bin_s=1.0):
    """Compute per-bin RMS dB and loud-spike z-scores via streaming 8 kHz mono PCM."""
    sr = 8000
    chunk_samples = max(1, int(round(sr * bin_s)))
    chunk_bytes = chunk_samples * 2
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", audio_path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    rms_db = []
    try:
        while True:
            buf = proc.stdout.read(chunk_bytes)
            if not buf:
                break
            n = len(buf) // 2
            if n == 0:
                continue
            samples = np.frombuffer(buf[: n * 2], dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples * samples)))
            db = float(20.0 * np.log10(rms + 1e-6))
            rms_db.append(db)
    finally:
        if proc.stdout:
            proc.stdout.close()
        _, stderr_b = proc.communicate()

    if proc.returncode != 0 and not rms_db:
        err = (stderr_b or b"").decode("utf-8", errors="ignore")[-300:]
        raise RuntimeError(f"audio energy extraction failed: {err}")

    return _score_audio_rms(rms_db, bin_s=bin_s)


def _max_audio_z(audio_prof, t0, t1):
    if not audio_prof or not audio_prof.get("rms_db"):
        return 0.0
    bin_s = float(audio_prof.get("bin_s") or 1.0)
    med = float(audio_prof.get("median_db", -30.0))
    mad = float(audio_prof.get("mad_db", 2.0))
    scale = float(audio_prof["scale_db"]) if audio_prof.get("scale_db") is not None else max(mad * 1.4826, 2.0)
    rms = audio_prof["rms_db"]
    i0 = max(0, int(t0 // bin_s))
    i1 = min(len(rms), int(t1 // bin_s) + 1)
    best = 0.0
    for i in range(i0, i1):
        db = rms[i]
        if db <= -40.0:
            continue
        z = (db - med) / scale
        if z > best:
            best = z
    return best


def _max_chat_z(chat_data, t0, t1):
    if not chat_data or not chat_data.get("bins"):
        return 0.0
    bin_s = float(chat_data.get("bin_s") or 5.0)
    bins = chat_data["bins"]
    i0 = max(0, int(t0 // bin_s))
    i1 = max(i0 + 1, int(t1 // bin_s) + 1)
    best = 0.0
    for i in range(i0, i1):
        entry = bins.get(str(i))
        if entry and entry.get("z", 0.0) > best:
            best = float(entry["z"])
    return best


def annotate_transcript_lines(lines, audio_prof=None, chat_data=None):
    """Return a copy of transcript lines tagged with [SCREAM/PEAK], [LOUD], and [CHAT SPIKE]."""
    out = []
    for t, txt, is_music in lines:
        tags = []
        az = _max_audio_z(audio_prof, t, t + 6.0)
        if az >= 2.8:
            tags.append("[SCREAM/PEAK]")
        elif az >= 1.8:
            tags.append("[LOUD]")
        cz = _max_chat_z(chat_data, t - 2.0, t + 8.0)
        if cz >= 2.5:
            tags.append(f"[CHAT SPIKE x{cz:.1f}]")
        ann = (" ".join(tags) + " " + txt) if tags else txt
        out.append((t, ann, is_music))
    return out


_CUE_RE = re.compile(r"(?:!|\b(?:bro|no way|wtf|oh my|holy)\b|\[ __ \])", re.I)


def build_hotspot_windows(
    lines,
    tcs,
    audio_prof=None,
    chat_data=None,
    chapters=None,
    vod_dur=None,
    max_windows=20,
    window_s=240.0,
    max_prompt_tokens=20000,
):
    """Score 10s buckets across signals and return top merged hotspot windows, or None if weak."""
    if not lines:
        return None
    end_t = float(vod_dur) if vod_dur else float(lines[-1][0] + 10.0)
    bucket_s = 10.0
    n_buckets = max(1, int(end_t // bucket_s) + 1)
    scores = np.zeros(n_buckets, dtype=np.float64)

    # Audio spikes (weight 1.0)
    if audio_prof:
        for sp in audio_prof.get("spikes") or []:
            idx = min(n_buckets - 1, max(0, int(sp["t"] // bucket_s)))
            scores[idx] = max(scores[idx], float(sp.get("z", 0.0)) * 1.0)

    # Live chat spikes (weight 1.5)
    if chat_data:
        cb_s = float(chat_data.get("bin_s") or 5.0)
        for bk, entry in (chat_data.get("bins") or {}).items():
            z = float(entry.get("z", 0.0))
            if z >= 1.5:
                t = int(bk) * cb_s
                idx = min(n_buckets - 1, max(0, int(t // bucket_s)))
                scores[idx] += z * 1.5

    # Timestamped viewer comments + likes (weight 1.2)
    for c in tcs or []:
        idx = min(n_buckets - 1, max(0, int(c["t"] // bucket_s)))
        scores[idx] += (1.0 + min(c.get("likes", 0), 50) / 25.0) * 1.2

    # Transcript cues (weight 0.4)
    for t, txt, is_music in lines:
        if is_music:
            continue
        hits = len(_CUE_RE.findall(txt))
        if hits:
            idx = min(n_buckets - 1, max(0, int(t // bucket_s)))
            scores[idx] += min(hits, 3) * 0.4

    # Chapter boundaries (weight 0.35)
    for ch in chapters or []:
        st = float(ch.get("start") or 0.0)
        if st > 0:
            idx = min(n_buckets - 1, max(0, int(st // bucket_s)))
            scores[idx] += 0.35

    has_strong_signal = bool(np.max(scores) >= 1.5)
    if not has_strong_signal:
        return None

    # Smooth slightly with [0.25, 0.5, 0.25] so adjacent buckets reinforce peaks
    if n_buckets >= 3:
        sm = np.convolve(scores, [0.25, 0.5, 0.25], mode="same")
    else:
        sm = scores.copy()

    # Greedy peak picking separated by >= window_s * 0.7
    min_sep_bins = max(1, int((window_s * 0.7) // bucket_s))
    order = np.argsort(-sm)
    peaks = []
    for idx in order:
        if sm[idx] < 0.8:
            break
        if any(abs(int(idx) - p[0]) < min_sep_bins for p in peaks):
            continue
        peaks.append((int(idx), float(sm[idx])))
        if len(peaks) >= max_windows:
            break

    if not peaks:
        return None

    # Create and merge overlapping windows chronologically
    raw_wins = []
    for idx, sc in peaks:
        pt = idx * bucket_s + bucket_s * 0.5
        s0 = max(0.0, pt - window_s * 0.45)
        e0 = min(end_t, pt + window_s * 0.55)
        raw_wins.append([s0, e0, sc])
    raw_wins.sort(key=lambda w: w[0])

    merged = []
    for s0, e0, sc in raw_wins:
        if merged and s0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e0)
            merged[-1][2] += sc
        else:
            merged.append([s0, e0, sc])

    budget = max(2000, int(max_prompt_tokens) - 3500)
    chunks = []
    for s0, e0, sc in merged:
        w_lines = []
        tok = 0
        for t, txt, _ in lines:
            if s0 <= t <= e0:
                row = f"[{_hms(t)}] {txt}"
                rt = _est_tokens(row)
                if w_lines and tok + rt > budget:
                    break
                w_lines.append(row)
                tok += rt
        if not w_lines:
            continue
        inside_tcs = [c for c in (tcs or []) if s0 <= c["t"] <= e0]
        inside_ch = [ch["title"] for ch in (chapters or []) if ch.get("title") and s0 - 30 <= float(ch.get("start", 0)) <= e0]
        chunks.append(
            {
                "start": s0,
                "end": e0,
                "lines": w_lines,
                "heat": round(float(sc), 2),
                "comments": sorted(inside_tcs, key=lambda c: -c["likes"])[:25],
                "chapters": inside_ch,
            }
        )
    return chunks if chunks else None


def clip_word_energy(wav_path, words, peak_win_s=2.5):
    """Compute per-word loudness flags and peak energy window from a 16 kHz mono WAV."""
    if not wav_path or not os.path.exists(wav_path):
        return {}
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if not raw or sr <= 0:
        return {}
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    total_dur = len(samples) / float(sr)

    # Frame-level active dB baseline (0.1s frames)
    step = max(1, int(0.1 * sr))
    frame_dbs = []
    for i in range(0, len(samples), step):
        seg = samples[i : i + step]
        if len(seg) == 0:
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        db = float(20.0 * np.log10(rms + 1e-6))
        if db > -55.0:
            frame_dbs.append(db)
    if not frame_dbs:
        frame_dbs = [-40.0]
    arr = np.array(frame_dbs, dtype=np.float64)
    med_db = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med_db)))
    thresh = max(med_db + 4.5, med_db + 1.3 * mad * 1.4826)

    for w in words:
        i0 = max(0, int(round(float(w.get("s", 0.0)) * sr)))
        i1 = min(len(samples), max(i0 + 1, int(round(float(w.get("e", 0.0)) * sr))))
        seg = samples[i0:i1]
        if len(seg) == 0:
            w["loud"] = False
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        db = float(20.0 * np.log10(rms + 1e-6))
        w["loud"] = bool(db > thresh and db > -35.0)

    # Sliding peak window over 0.25s steps
    win_samples = max(1, int(round(peak_win_s * sr)))
    hop = max(1, int(round(0.25 * sr)))
    best_db = -120.0
    best_s = 0.0
    if len(samples) <= win_samples:
        rms = float(np.sqrt(np.mean(samples * samples)))
        best_db = float(20.0 * np.log10(rms + 1e-6))
        best_e = total_dur
    else:
        for i0 in range(0, len(samples) - win_samples + 1, hop):
            seg = samples[i0 : i0 + win_samples]
            rms = float(np.sqrt(np.mean(seg * seg)))
            db = float(20.0 * np.log10(rms + 1e-6))
            if db > best_db:
                best_db = db
                best_s = i0 / float(sr)
        best_e = min(total_dur, best_s + peak_win_s)

    return {
        "peak_start": round(float(best_s), 2),
        "peak_end": round(float(best_e), 2),
        "peak_db": round(float(best_db), 1),
        "median_db": round(float(med_db), 1),
    }


def _probe_format_dur(fp):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", fp],
        capture_output=True,
        text=True,
    )
    try:
        return float((r.stdout or "").strip())
    except ValueError:
        return 0.0


def tighten_silence(
    cut_path,
    min_silence_s=0.65,
    noise_db=-32,
    keep_pad_s=0.12,
    min_result_s=10.0,
    min_saved_s=1.2,
    log=print,
):
    """Detect dead-air silences in cut_path and jump-cut them out atomically."""
    dur = _probe_format_dur(cut_path)
    if dur < min_result_s + min_saved_s:
        return False, 0.0, 1

    r = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", cut_path, "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_s}", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    silences = []
    cur_start = None
    for line in (r.stderr or "").splitlines():
        m_s = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_s:
            cur_start = float(m_s.group(1))
            continue
        m_e = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_e:
            s0 = cur_start if cur_start is not None else 0.0
            e0 = float(m_e.group(1))
            silences.append((s0, e0))
            cur_start = None
    if cur_start is not None:
        silences.append((cur_start, dur))

    if not silences:
        return False, 0.0, 1

    # Invert silences to active intervals, keeping keep_pad_s around speech edges
    active = []
    cursor = 0.0
    for ss, se in silences:
        a_end = min(dur, ss + keep_pad_s)
        if a_end - cursor > 0.25:
            active.append([cursor, a_end])
        cursor = max(0.0, se - keep_pad_s)
    if dur - cursor > 0.25:
        active.append([cursor, dur])

    # Merge touching/overlapping intervals
    merged = []
    for s0, e0 in active:
        if merged and s0 <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], e0)
        else:
            merged.append([s0, e0])

    new_dur = sum(e0 - s0 for s0, e0 in merged)
    saved = dur - new_dur
    if len(merged) <= 1 or saved < min_saved_s or new_dur < min_result_s:
        return False, 0.0, len(merged)

    fc = []
    parts = []
    for i, (s0, e0) in enumerate(merged):
        d = e0 - s0
        fc.append(f"[0:v]trim=start={s0:.3f}:end={e0:.3f},setpts=PTS-STARTPTS,fps=30[v{i}];")
        fc.append(
            f"[0:a]atrim=start={s0:.3f}:end={e0:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d=0.03,afade=t=out:st={max(0.0, d - 0.04):.3f}:d=0.04[a{i}];"
        )
        parts.append(f"[v{i}][a{i}]")
    fc.append("".join(parts) + f"concat=n={len(merged)}:v=1:a=1[v][a]")

    tmp_cut = cut_path[:-4] + ".tight.mkv" if cut_path.endswith(".mkv") else cut_path + ".tight.mkv"
    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", cut_path,
                "-filter_complex", "".join(fc), "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-crf", "14", "-preset", "veryfast",
                "-c:a", "pcm_s16le", "-ar", "48000", tmp_cut,
            ],
            check=True,
        )
        os.replace(tmp_cut, cut_path)
    except Exception:
        if os.path.exists(tmp_cut):
            os.remove(tmp_cut)
        raise

    log(f"    jump-cut silence: {dur:.1f}s -> {new_dur:.1f}s (saved {saved:.1f}s across {len(merged)} segments)")
    return True, round(saved, 2), len(merged)


def smart_track_points(video_path, dur, yunet_path=None, step=0.25):
    """Sample frames for YuNet faces first, falling back to motion + edge saliency center-of-mass."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 1920, 1080
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        sw = 480
        sh = max(2, int(round(sw * H / W)))
        k = W / float(sw)

        det = None
        if yunet_path and os.path.exists(yunet_path):
            det = cv2.FaceDetectorYN.create(yunet_path, "", (sw, sh), 0.6)

        xs = np.linspace(0.0, 1.0, sw, dtype=np.float64)
        center_prior = 0.6 + 0.4 * np.exp(-(((xs - 0.5) / 0.35) ** 2))
        prev_gray = None
        points = []
        i = 0
        nxt = 0.0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t = i / fps
            i += 1
            if t < nxt - 1e-6:
                continue
            if t > dur + 0.05:
                break
            nxt += step
            sm = cv2.resize(fr, (sw, sh))
            cx = None
            if det is not None:
                _, faces = det.detect(sm)
                if faces is not None and len(faces):
                    best = max(faces, key=lambda f: f[2] * f[3])
                    if float(best[-1]) >= 0.65:
                        cx = float((best[0] + best[2] / 2.0) * k)
            gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
            if cx is None:
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                edge_col = np.sum(np.abs(gx) + np.abs(gy), axis=0).astype(np.float64)
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    motion_col = np.sum(diff, axis=0).astype(np.float64)
                else:
                    motion_col = np.zeros(sw, dtype=np.float64)
                edge_norm = edge_col / (float(np.max(edge_col)) + 1e-6)
                mot_norm = motion_col / (float(np.max(motion_col)) + 1e-6)
                profile = (0.65 * mot_norm + 0.35 * edge_norm) * center_prior
                total_w = float(np.sum(profile))
                if total_w > 1e-6:
                    # Emphasize strongest columns slightly to avoid drifting to uniform edges
                    sharp = profile * profile
                    sw_tot = float(np.sum(sharp))
                    cx_sm = float(np.sum(np.arange(sw) * sharp) / sw_tot) if sw_tot > 1e-6 else sw / 2.0
                    cx = cx_sm * k
                else:
                    cx = W / 2.0
            prev_gray = gray
            points.append((round(t, 2), int(round(max(0.0, min(float(W), cx))))))
        return points, W, H
    finally:
        cap.release()
