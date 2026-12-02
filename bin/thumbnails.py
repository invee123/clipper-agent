#!/usr/bin/env python3
"""YouTube Shorts thumbnail extraction, OpenCV/YuNet + Vision LLM scoring, and safe-zone Anton editing."""
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

import llm as llmmod
import render as R
import signals

OUT_W, OUT_H = R.OUT_W, R.OUT_H

THUMB_MODES = ("edited", "best_frame", "off")
TEXT_POSITIONS = ("auto", "top", "middle", "bottom")
ACCENT_COLORS = ("yellow", "white", "red", "cyan")

# ASS BGR hex colors (&H00BBGGRR&)
ASS_COLORS = {
    "yellow": "&H0000E6FF&",
    "white": "&H00FFFFFF&",
    "red": "&H00303BFF&",
    "cyan": "&H00FFE500&",
}

# Safe vertical text bands on 1080x1920 (avoiding top Shorts UI & bottom caption/title chrome)
SAFE_BANDS = {
    "top": (220, 460, 330),
    "middle": (800, 1060, 930),
    "bottom": (1260, 1500, 1380),
}

DEFAULT_THUMBNAIL_CFG = {
    "enabled": True,
    "mode": "edited",
    "upload_to_youtube": True,
    "num_candidates": 8,
    "use_vision": True,
    "text_overlay": True,
    "text_max_words": 4,
    "color_pop": True,
    "vignette": True,
    "processing_wait_s": 120,
    "processing_poll_s": 6,
    "jpeg_quality": 92,
}

THUMB_SCHEMA = {
    "type": "object",
    "properties": {
        "best_index": {"type": "integer"},
        "headline": {"type": "string"},
        "text_position": {"type": "string", "enum": ["top", "middle", "bottom"]},
        "accent_color": {"type": "string", "enum": ["yellow", "white", "red", "cyan"]},
        "reason": {"type": "string"},
    },
    "required": ["best_index", "headline", "text_position", "accent_color", "reason"],
    "additionalProperties": False,
}

_STOP_FILLERS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "from", "with", "this", "that", "it",
    "he", "she", "they", "we", "you", "his", "her", "their", "was", "were", "is", "are", "just", "then",
}


def resolve_thumbnail_cfg(cfg):
    """Merge DEFAULT_THUMBNAIL_CFG with cfg['thumbnail'] and clamp numeric bounds."""
    raw = cfg.get("thumbnail") if isinstance(cfg, dict) and isinstance(cfg.get("thumbnail"), dict) else {}
    merged = dict(DEFAULT_THUMBNAIL_CFG)
    for k, v in raw.items():
        if not str(k).startswith("_") and v is not None:
            merged[k] = v

    merged["enabled"] = bool(merged.get("enabled", True))
    mode = str(merged.get("mode") or "edited").strip().lower()
    merged["mode"] = mode if mode in THUMB_MODES else "edited"
    merged["upload_to_youtube"] = bool(merged.get("upload_to_youtube", True))
    try:
        merged["num_candidates"] = max(3, min(12, int(merged.get("num_candidates", 8))))
    except (TypeError, ValueError):
        merged["num_candidates"] = 8
    merged["use_vision"] = bool(merged.get("use_vision", True))
    merged["text_overlay"] = bool(merged.get("text_overlay", True))
    try:
        merged["text_max_words"] = max(2, min(5, int(merged.get("text_max_words", 4))))
    except (TypeError, ValueError):
        merged["text_max_words"] = 4
    merged["color_pop"] = bool(merged.get("color_pop", True))
    merged["vignette"] = bool(merged.get("vignette", True))
    try:
        merged["processing_wait_s"] = max(0, int(merged.get("processing_wait_s", 120)))
    except (TypeError, ValueError):
        merged["processing_wait_s"] = 120
    try:
        merged["processing_poll_s"] = max(2, int(merged.get("processing_poll_s", 6)))
    except (TypeError, ValueError):
        merged["processing_poll_s"] = 6
    try:
        merged["jpeg_quality"] = max(60, min(98, int(merged.get("jpeg_quality", 92))))
    except (TypeError, ValueError):
        merged["jpeg_quality"] = 92
    return merged


def _probe_duration(path):
    """Probe video duration reliably using R.probe_dur with ffprobe format fallback."""
    dur = 0.0
    try:
        dur = float(R.probe_dur(path, "v:0") or 0.0)
    except Exception:
        dur = 0.0
    if dur > 0.0:
        return dur
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        return max(0.0, float(out or 0.0))
    except Exception:
        return 0.0


def _audio_peak_time(wav_path):
    """Return timestamp (seconds) of highest RMS energy in wav_path, or None."""
    if not wav_path or not os.path.exists(wav_path):
        return None
    try:
        prof = signals.extract_audio_energy(wav_path, bin_s=0.5)
        rms_db = prof.get("rms_db") or []
        if not rms_db:
            return None
        bin_s = float(prof.get("bin_s") or 0.5)
        # Skip the first 0.5s if possible so fade-ins/clicks don't dominate, unless short
        start_idx = 1 if len(rms_db) > 3 else 0
        best_idx = start_idx + int(np.argmax(rms_db[start_idx:]))
        return round(best_idx * bin_s + bin_s * 0.5, 2)
    except Exception:
        return None


def choose_candidate_timestamps(
    dur,
    num_candidates=8,
    wav_path=None,
    has_flash=False,
    from_rendered_mp4=False,
    hook_seconds=3.0,
):
    """Choose sorted, deduplicated candidate timestamps (seconds) across a clip."""
    num_candidates = max(3, min(12, int(num_candidates or 8)))
    dur = float(dur or 0.0)
    if dur <= 0.6:
        return [round(max(0.0, dur * 0.5), 2)]

    lo = min(0.25, dur * 0.1)
    hi = max(lo + 0.1, dur - min(0.25, dur * 0.1))
    if from_rendered_mp4 and dur > float(hook_seconds or 0.0) + 3.0:
        lo = max(lo, float(hook_seconds) + 0.3)

    min_sep = max(0.45, (hi - lo) / max(1.0, num_candidates * 2.2))
    chosen = []

    def _add(t):
        t_clamped = round(max(lo, min(hi, float(t))), 2)
        if all(abs(t_clamped - c) >= min_sep for c in chosen):
            chosen.append(t_clamped)

    peak_t = _audio_peak_time(wav_path)
    if peak_t is not None:
        _add(peak_t)
        if len(chosen) < num_candidates:
            _add(peak_t + 0.35)

    if has_flash and not from_rendered_mp4 and len(chosen) < num_candidates:
        _add(0.45)

    span_lo = max(lo, dur * 0.12)
    span_hi = min(hi, dur * 0.90)
    if span_hi <= span_lo:
        span_lo, span_hi = lo, hi

    grid_n = max(num_candidates, 4)
    for val in np.linspace(span_lo, span_hi, grid_n):
        if len(chosen) >= num_candidates:
            break
        _add(float(val))

    # If deduplication kept slightly fewer than num_candidates on short clips, relax min_sep
    if len(chosen) < num_candidates and (hi - lo) > 0.5:
        for val in np.linspace(lo, hi, num_candidates * 2):
            if len(chosen) >= num_candidates:
                break
            t_r = round(float(val), 2)
            if all(abs(t_r - c) >= 0.25 for c in chosen):
                chosen.append(t_r)

    chosen.sort()
    return chosen[:num_candidates]


def _load_track_points(clips_dir, clip_n, layout_name):
    """Load tracking points [(t, cx), ...] from smart.json or face.txt if present."""
    if not clips_dir or not clip_n:
        return []
    if layout_name == "smart":
        sp = os.path.join(clips_dir, f"{clip_n}.smart.json")
        if os.path.exists(sp):
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                return [(float(p[0]), float(p[1])) for p in raw if isinstance(p, (list, tuple)) and len(p) >= 2]
            except Exception:
                pass
    fp = os.path.join(clips_dir, f"{clip_n}.face.txt")
    if os.path.exists(fp):
        pts = []
        try:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 5 and parts[1] != "None" and float(parts[4]) >= 0.7:
                        pts.append((float(parts[0]), float(parts[1])))
        except Exception:
            pass
        return pts
    return []


def _interp_track_x(pts, t, cw, W, cut_path=None, yunet=None):
    """Interpolate crop left-x at timestamp t from tracking points or YuNet fallback."""
    if pts:
        arr = np.array(pts, dtype=np.float64)
        arr = arr[arr[:, 0].argsort()]
        cx = float(np.interp(t, arr[:, 0], arr[:, 1]))
        return int(round(max(0.0, min(float(W - cw), cx - cw / 2.0))))
    if cut_path and yunet and os.path.exists(yunet):
        try:
            cap = cv2.VideoCapture(cut_path)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t * 1000.0))
                ok, fr = cap.read()
                cap.release()
                if ok and fr is not None:
                    h, w = fr.shape[:2]
                    sw = min(640, w)
                    sh = max(2, int(round(sw * h / float(w))))
                    sm = cv2.resize(fr, (sw, sh))
                    det = cv2.FaceDetectorYN.create(yunet, "", (sw, sh), 0.6)
                    _, faces = det.detect(sm)
                    if faces is not None and len(faces):
                        best = max(faces, key=lambda f: f[2] * f[3])
                        cx = float((best[0] + best[2] / 2.0) * (w / float(sw)))
                        return int(round(max(0.0, min(float(W - cw), cx - cw / 2.0))))
        except Exception:
            pass
    return max(0, (W - cw) // 2)


def _clean_frame_filter(layout, t, W, H, rcfg, track_pts, cut_path=None, yunet=None):
    """Build single-frame ffmpeg filter graph replicating render.py geometry without burned captions."""
    lay_name = (layout or {}).get("layout") or "crop"
    cam = (layout or {}).get("cam")
    hook_h = int(rcfg.get("hook_bar_h", 0) or 0)

    if lay_name == "split" and cam:
        (cx, cy, cw, ch), cam_h, (gx, gy, gw, gh), game_y, game_h = R.split_geometry(
            cam, (layout or {}).get("game"), W, H, hook_h, (layout or {}).get("game_center_x")
        )
        sharpen = ",unsharp=5:5:0.8:5:5:0.0" if rcfg.get("sharpen_small_cam", True) and cw < 640 else ""
        fc = (
            f"[0:v]split=2[cam][game];"
            f"[cam]crop={cw}:{ch}:{cx}:{cy},scale=1080:{cam_h}:flags=lanczos{sharpen},setsar=1[camf];"
            f"[game]crop={gw}:{gh}:{gx}:{gy},scale=1080:{game_h}:flags=lanczos,setsar=1[gamef];"
            f"[camf]pad=1080:1920:0:{hook_h}:black[padded];"
            f"[padded][gamef]overlay=0:{game_y},setsar=1[v]"
        )
        return fc, True

    if lay_name == "avatar" and cam:
        ax, ay, aw, ah = [int(v) for v in cam]
        ax = max(0, min(ax, W - aw))
        ay = max(0, min(ay, H - ah))
        gw = min(W, R.even(H * 9 / 16))
        centre = (layout or {}).get("game_center_x") or W / 2.0
        gx = int(max(0, min(centre - gw / 2.0, W - gw)))
        if gx < ax + aw and gx + gw > ax:
            gx = ax + aw if ax + aw + gw <= W else max(0, ax - gw)
        tw = int(rcfg.get("avatar_w", 420) or 420)
        th = R.even(tw * ah / aw)
        if th > 700:
            th = 700
            tw = R.even(th * aw / ah)
        bd = 6
        py = OUT_H - th - 2 * bd - 90
        px = 36
        fc = (
            f"[0:v]split=2[g][a];"
            f"[g]crop={gw}:{H}:{gx}:0,scale=1080:1920:flags=lanczos,setsar=1[bg];"
            f"[a]crop={aw}:{ah}:{ax}:{ay},scale={tw}:{th}:flags=lanczos,pad={tw + 2 * bd}:{th + 2 * bd}:{bd}:{bd}:white,setsar=1[av];"
            f"[bg][av]overlay={px}:{py},setsar=1[v]"
        )
        return fc, True

    if lay_name == "blur":
        fw = OUT_W
        fh = R.even(OUT_W * H / W)
        fx = 0
        if fh > OUT_H:
            fh = OUT_H
            fw = R.even(OUT_H * W / H)
            fx = R.even((OUT_W - fw) / 2.0)
        top = R.even((OUT_H - fh) / 2.0)
        sigma = rcfg.get("blur_sigma", 12)
        dim = rcfg.get("blur_dim", -0.12)
        fc = (
            f"[0:v]split=2[bgsrc][fg];"
            f"[bgsrc]scale=270:480:force_original_aspect_ratio=increase:flags=bilinear,crop=270:480,gblur=sigma={sigma}:steps=2,"
            f"scale=1080:1920:flags=bicubic,eq=brightness={dim}:saturation=1.1,setsar=1[bg];"
            f"[fg]scale={fw}:{fh}:flags=lanczos,setsar=1[fgs];"
            f"[bg][fgs]overlay={fx}:{top},setsar=1[v]"
        )
        return fc, True

    cw = min(W, R.even(H * 9 / 16))
    if lay_name in ("smart", "face"):
        x = _interp_track_x(track_pts, t, cw, W, cut_path=cut_path, yunet=yunet)
    else:
        x = max(0, (W - cw) // 2)
    return f"crop={cw}:{H}:{x}:0,scale=1080:1920:flags=lanczos,setsar=1", False


def _extract_single_frame(src, t, out_path, vf_or_fc, is_fc=False):
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, float(t)):.2f}", "-i", src]
    if is_fc:
        cmd += ["-filter_complex", vf_or_fc, "-map", "[v]"]
    elif vf_or_fc:
        cmd += ["-vf", vf_or_fc]
    cmd += ["-frames:v", "1", "-q:v", "2", out_path]
    subprocess.run(cmd, check=True, timeout=60)


def extract_candidate_frames(
    out_dir,
    video_path=None,
    cut_path=None,
    layout=None,
    clips_dir=None,
    clip_n=None,
    cfg=None,
    yunet=None,
    num_candidates=8,
    has_flash=False,
    force=False,
    log=print,
):
    """Extract candidate 1080x1920 frames (preferring clean cut_path without burned captions).

    Returns (candidates_list, source_kind) where source_kind is 'clean' or 'mp4'.
    """
    cfg = cfg or {}
    rcfg = cfg.get("render") if isinstance(cfg.get("render"), dict) else {}
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "candidates.json")

    use_clean = bool(cut_path and os.path.exists(cut_path) and layout and layout.get("layout"))
    src_path = cut_path if use_clean else video_path
    if not src_path or not os.path.exists(src_path):
        raise FileNotFoundError(f"No video source available for thumbnail extraction ({cut_path or video_path})")
    source_kind = "clean" if use_clean else "mp4"

    if not force and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            cands = cached.get("candidates") if isinstance(cached, dict) else None
            if (
                isinstance(cands, list)
                and len(cands) == int(num_candidates)
                and cached.get("source") == source_kind
                and cached.get("src_path") == src_path
                and all(os.path.exists(c.get("path", "")) for c in cands)
            ):
                return cands, source_kind, cached.get("audio_peak_t")
        except Exception:
            pass

    # Clean stale candidate JPEGs before regenerating
    for fn in os.listdir(out_dir):
        if re.match(r"^cand_\d+\.jpg$", fn) or fn == "sheet.jpg":
            try:
                os.remove(os.path.join(out_dir, fn))
            except OSError:
                pass

    dur = _probe_duration(src_path)
    wav_path = os.path.join(clips_dir, f"{clip_n}.wav") if (clips_dir and clip_n) else None
    if wav_path and not os.path.exists(wav_path):
        wav_path = None
    audio_peak_t = _audio_peak_time(wav_path)

    hook_seconds = float(rcfg.get("hook_seconds", 3.0) or 0.0)
    ts_list = choose_candidate_timestamps(
        dur,
        num_candidates=num_candidates,
        wav_path=wav_path,
        has_flash=has_flash,
        from_rendered_mp4=(not use_clean),
        hook_seconds=hook_seconds,
    )

    candidates = []
    if use_clean:
        W, H = R.probe_wh(cut_path)
        lay_name = layout.get("layout")
        track_pts = _load_track_points(clips_dir, clip_n, lay_name) if lay_name in ("smart", "face") else []
        for idx, t in enumerate(ts_list):
            fp = os.path.join(out_dir, f"cand_{idx}.jpg")
            filt, is_fc = _clean_frame_filter(layout, t, W, H, rcfg, track_pts, cut_path=cut_path, yunet=yunet)
            _extract_single_frame(cut_path, t, fp, filt, is_fc=is_fc)
            candidates.append({"idx": idx, "t": t, "path": fp, "source": "clean"})
    else:
        vf = f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease,pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        for idx, t in enumerate(ts_list):
            fp = os.path.join(out_dir, f"cand_{idx}.jpg")
            _extract_single_frame(src_path, t, fp, vf, is_fc=False)
            candidates.append({"idx": idx, "t": t, "path": fp, "source": "mp4"})

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": source_kind,
                "src_path": src_path,
                "dur": dur,
                "audio_peak_t": audio_peak_t,
                "candidates": candidates,
            },
            f,
            indent=1,
        )
    return candidates, source_kind, audio_peak_t


def _mouth_expressiveness(gray, face_row):
    """Estimate facial expressiveness from YuNet landmarks (mouth openness/edge activity)."""
    x, y, w, h = [float(face_row[i]) for i in range(4)]
    if w <= 12 or h <= 12:
        return 0.0
    # YuNet landmarks: [re_x, re_y, le_x, le_y, nose_x, nose_y, rm_x, rm_y, lm_x, lm_y] at indices 4..13
    mouth_span = 0.0
    if len(face_row) >= 14:
        rm_x, rm_y, lm_x, lm_y = float(face_row[10]), float(face_row[11]), float(face_row[12]), float(face_row[13])
        mouth_span = float(np.hypot(lm_x - rm_x, lm_y - rm_y)) / max(w, 1.0)
    mx0 = max(0, int(x + w * 0.15))
    mx1 = min(gray.shape[1], int(x + w * 0.85))
    my0 = max(0, int(y + h * 0.45))
    my1 = min(gray.shape[0], int(y + h * 0.95))
    if mx1 <= mx0 + 4 or my1 <= my0 + 4:
        return min(1.0, mouth_span * 1.5)
    roi = gray[my0:my1, mx0:mx1]
    mouth_var = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    var_norm = min(1.0, mouth_var / 600.0)
    span_norm = min(1.0, max(0.0, (mouth_span - 0.25) / 0.30))
    return round(0.55 * span_norm + 0.45 * var_norm, 3)


def score_candidate_frames(candidates, yunet=None, audio_peak_t=None):
    """Score extracted candidate frames deterministically with OpenCV + YuNet."""
    det = None
    if yunet and os.path.exists(yunet):
        try:
            det = cv2.FaceDetectorYN.create(yunet, "", (540, 960), 0.6)
        except Exception:
            det = None

    raw_metrics = []
    for c in candidates:
        im = cv2.imread(c["path"])
        if im is None:
            raw_metrics.append({"valid": False})
            continue
        h, w = im.shape[:2]
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        luma_mean = float(np.mean(gray))
        luma_std = float(np.std(gray))
        sat_mean = float(np.mean(hsv[:, :, 1]))

        y0, y1 = int(h * 0.10), int(h * 0.90)
        x0, x1 = int(w * 0.10), int(w * 0.90)
        sharp = float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())
        is_bad = (luma_mean < 18.0 or luma_mean > 245.0 or luma_std < 12.0)

        faces_out = []
        expr = 0.0
        if det is not None:
            sm = cv2.resize(im, (540, 960))
            det.setInputSize((540, 960))
            _, detected = det.detect(sm)
            if detected is not None and len(detected):
                sx = w / 540.0
                sy = h / 960.0
                sm_gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
                best_row = max(detected, key=lambda f: f[2] * f[3])
                expr = _mouth_expressiveness(sm_gray, best_row)
                for f in detected:
                    faces_out.append([
                        int(round(f[0] * sx)),
                        int(round(f[1] * sy)),
                        int(round(f[2] * sx)),
                        int(round(f[3] * sy)),
                        round(float(f[-1]), 2),
                    ])

        is_peak = bool(audio_peak_t is not None and abs(float(c.get("t", 0.0)) - float(audio_peak_t)) <= 1.2)
        raw_metrics.append({
            "valid": True,
            "luma_mean": round(luma_mean, 1),
            "luma_std": round(luma_std, 1),
            "sat_mean": round(sat_mean, 1),
            "sharpness": round(sharp, 1),
            "is_bad": is_bad,
            "faces": faces_out,
            "expressiveness": expr,
            "is_peak": is_peak,
        })

    sharp_vals = [m["sharpness"] for m in raw_metrics if m.get("valid") and not m.get("is_bad")]
    max_sharp = max(sharp_vals) if sharp_vals else 1.0
    if max_sharp <= 0:
        max_sharp = 1.0

    for c, m in zip(candidates, raw_metrics):
        if not m.get("valid"):
            c.update({"luma_mean": 0.0, "luma_std": 0.0, "sharpness": 0.0, "faces": [],
                      "expressiveness": 0.0, "is_bad": True, "is_peak": False, "heuristic_score": 0.0})
            continue
        sharp_norm = min(1.0, m["sharpness"] / max_sharp)
        sharp_pts = 32.0 * sharp_norm

        face_pts = 0.0
        conf_faces = [f for f in m["faces"] if f[4] >= 0.65]
        if conf_faces:
            bf = max(conf_faces, key=lambda f: f[2] * f[3])
            area_frac = (bf[2] * bf[3]) / float(OUT_W * OUT_H)
            size_score = min(1.0, area_frac / 0.12)  # ~12% of vertical frame is ideal close reaction
            cx = bf[0] + bf[2] / 2.0
            center_bonus = max(0.0, 1.0 - abs(cx - OUT_W / 2.0) / (OUT_W * 0.5))
            face_pts = 32.0 * (0.50 * bf[4] + 0.35 * size_score + 0.15 * center_bonus)

        expr_pts = 12.0 * m["expressiveness"] if conf_faces else 0.0
        # Exposure centered near 115 + vibrant saturation
        exp_dist = abs(m["luma_mean"] - 115.0) / 115.0
        exp_score = max(0.0, 1.0 - exp_dist)
        sat_score = min(1.0, m["sat_mean"] / 110.0)
        color_pts = 14.0 * (0.55 * exp_score + 0.45 * sat_score)
        peak_pts = 10.0 if m["is_peak"] else 0.0

        total = sharp_pts + face_pts + expr_pts + color_pts + peak_pts
        if m["is_bad"]:
            total -= 50.0
        total = round(max(0.0, min(100.0, total)), 1)

        c.update({
            "luma_mean": m["luma_mean"],
            "luma_std": m["luma_std"],
            "sharpness": m["sharpness"],
            "faces": m["faces"],
            "expressiveness": m["expressiveness"],
            "is_bad": m["is_bad"],
            "is_peak": m["is_peak"],
            "heuristic_score": total,
        })
    return candidates


def build_contact_sheet(candidates, sheet_path):
    """Build a labeled 270x480-per-tile JPEG contact sheet with [0]..[N-1] badges."""
    items = list(candidates[:12])
    if not items:
        raise ValueError("No candidates to build contact sheet")
    n = len(items)
    cols = min(4, n) if n <= 4 else (4 if n <= 8 else 4)
    rows = int(np.ceil(n / float(cols)))
    tw, th = 270, 480
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)

    for idx, c in enumerate(items):
        r = idx // cols
        col = idx % cols
        im = cv2.imread(c["path"])
        if im is None:
            tile = np.zeros((th, tw, 3), dtype=np.uint8)
        else:
            tile = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        label = f"[{idx}]"
        cv2.rectangle(tile, (6, 6), (62, 40), (0, 0, 0), -1)
        cv2.rectangle(tile, (6, 6), (62, 40), (255, 255, 255), 1)
        cv2.putText(tile, label, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 230, 255), 2, cv2.LINE_AA)
        y0, x0 = r * th, col * tw
        canvas[y0:y0 + th, x0:x0 + tw] = tile

    parent = os.path.dirname(os.path.abspath(sheet_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    cv2.imwrite(sheet_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return sheet_path


def _sanitize_headline(raw, max_words=4):
    """Normalize headline to 1-max_words punchy uppercase words, profanity-masked, <= 26 chars."""
    txt = re.sub(r"[{}\\]", "", str(raw or "")).strip()
    txt = R.mask(txt)
    txt = re.sub(r"[^\w\s$!?'*-]", " ", txt)
    words = [w for w in txt.split() if w]
    if not words:
        return ""
    words = words[:max(2, int(max_words or 4))]
    joined = " ".join(words).upper()
    while len(joined) > 26 and len(words) > 2:
        words.pop()
        joined = " ".join(words).upper()
    if len(joined) > 26:
        joined = joined[:26].rsplit(" ", 1)[0].strip() or joined[:26]
    return joined


def derive_thumbnail_headline(title, hook="", max_words=4):
    """Deterministically derive a punchy 2-4 word ALL-CAPS thumbnail headline from hook or title."""
    max_words = max(2, min(5, int(max_words or 4)))
    clean_hook = _sanitize_headline(hook, max_words=max_words)
    hook_words = clean_hook.split()
    generic_hooks = {"NO WAY", "WAIT FOR IT", "WATCH THIS", "WHAT HAPPENED", "HE DID WHAT"}
    if 2 <= len(hook_words) <= max_words and clean_hook not in generic_hooks:
        return clean_hook

    raw_title = R.mask(re.sub(r"[{}\\]", "", str(title or "")).strip())
    raw_words = re.findall(r"[$*A-Za-z0-9']+|[!?]+", raw_title)
    words = [w for w in raw_words if not re.fullmatch(r"[!?]+", w)]
    if not words:
        return clean_hook or "WATCH THIS"

    # Prefer dramatic window near numbers/$ or end of title, stripping leading filler words
    filtered = [w for w in words if w.lower() not in _STOP_FILLERS]
    pool = filtered if len(filtered) >= 2 else words
    pick_words = pool[-max_words:] if len(pool) > max_words else pool
    # Prefer a window containing a dollar/number token if present in pool
    for i, w in enumerate(pool):
        if "$" in w or any(ch.isdigit() for ch in w):
            start = max(0, min(i - 1, len(pool) - max_words))
            pick_words = pool[start:start + max_words]
            break
    out = _sanitize_headline(" ".join(pick_words), max_words=max_words)
    return out or "WATCH THIS"


def _overlap_area(box_a, box_b):
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    return iw * ih


def pick_safe_text_position(faces, requested="auto"):
    """Choose top/middle/bottom safe band minimizing overlap with YuNet faces."""
    req = str(requested or "auto").strip().lower()
    conf_boxes = [
        (f[0], f[1], f[0] + f[2], f[1] + f[3])
        for f in (faces or [])
        if len(f) >= 5 and f[4] >= 0.65
    ]

    def band_overlap(pos):
        y0, y1, _ = SAFE_BANDS[pos]
        band_box = (80, y0, OUT_W - 80, y1)
        return sum(_overlap_area(band_box, fb) for fb in conf_boxes)

    if req in SAFE_BANDS:
        ov = band_overlap(req)
        if not conf_boxes or ov < 12000:
            return req

    order = ("top", "bottom", "middle")
    best_pos = min(order, key=lambda p: (band_overlap(p), order.index(p)))
    return best_pos


def select_best_candidate(
    candidates,
    title="",
    hook="",
    desc="",
    llm_client=None,
    tcfg=None,
    sheet_path=None,
    log=print,
):
    """Pick the best candidate index + headline + safe text placement + accent color."""
    if not candidates:
        raise ValueError("No candidate frames to select from")
    tcfg = tcfg or DEFAULT_THUMBNAIL_CFG
    max_words = int(tcfg.get("text_max_words", 4))

    ranked = sorted(range(len(candidates)), key=lambda i: (-float(candidates[i].get("heuristic_score", 0.0)), i))
    best_idx = ranked[0]
    fallback_headline = derive_thumbnail_headline(title, hook, max_words=max_words)
    best_faces = candidates[best_idx].get("faces") or []
    best_pos = pick_safe_text_position(best_faces, requested="auto")
    accent = "yellow"
    reason = "Selected top OpenCV/YuNet score"

    use_vision = bool(tcfg.get("use_vision", True))
    if use_vision and llm_client is not None and not getattr(llm_client, "mock", False) and len(candidates) >= 1:
        if not sheet_path:
            sheet_path = os.path.join(os.path.dirname(candidates[0]["path"]), "sheet.jpg")
        try:
            build_contact_sheet(candidates, sheet_path)
            lines = []
            for idx, c in enumerate(candidates[:12]):
                fcount = len([f for f in (c.get("faces") or []) if f[4] >= 0.65])
                pk = " AUDIO_PEAK" if c.get("is_peak") else ""
                bad = " DARK/FLAT" if c.get("is_bad") else ""
                lines.append(
                    f"[{idx}] t={c.get('t', 0):.1f}s score={c.get('heuristic_score', 0):.0f} "
                    f"faces={fcount} sharp={c.get('sharpness', 0):.0f}{pk}{bad}"
                )
            prompt = (
                f"Pick the single best YouTube Shorts thumbnail frame from this labeled contact sheet ([0]..[{len(candidates[:12]) - 1}]).\n"
                f"Clip title: {title}\n"
                f"Clip hook: {hook}\n"
                f"Description: {(desc or '')[:220]}\n"
                f"Frame metrics:\n" + "\n".join(lines) + "\n\n"
                "Rules:\n"
                "- Choose the frame with the clearest expressive face/reaction or most dramatic visual action (avoid dark, blurry, or menu frames).\n"
                f"- headline: punchy 2-{max_words} word ALL-CAPS hook for the thumbnail (<= 24 chars, no hashtags, must match the clip).\n"
                "- text_position: 'top', 'middle', or 'bottom' — pick the zone that does NOT cover the main face or focal subject.\n"
                "- accent_color: 'yellow', 'white', 'red', or 'cyan' for the highlight word.\n"
                'Reply with ONLY JSON: {"best_index":0,"headline":"TWO TO FOUR WORDS","text_position":"top","accent_color":"yellow","reason":"short reason"}'
            )

            def _validate(obj):
                if not isinstance(obj, dict):
                    raise ValueError("expected JSON object")
                bi = int(obj["best_index"])
                if not (0 <= bi < len(candidates[:12])):
                    raise ValueError(f"best_index {bi} out of range")
                hl = _sanitize_headline(obj.get("headline"), max_words=max_words) or fallback_headline
                tp = str(obj.get("text_position") or "auto").strip().lower()
                if tp not in ("top", "middle", "bottom"):
                    tp = "auto"
                ac = str(obj.get("accent_color") or "yellow").strip().lower()
                if ac not in ACCENT_COLORS:
                    ac = "yellow"
                rs = str(obj.get("reason") or "Selected by vision model")[:180]
                return {"best_index": bi, "headline": hl, "text_position": tp, "accent_color": ac, "reason": rs}

            picked = llm_client.chat_json(
                "pick_thumbnail",
                "You are a YouTube Shorts thumbnail director. Answer only with JSON.",
                [{"type": "text", "text": prompt}, llmmod.image_part(sheet_path)],
                _validate,
                schema=THUMB_SCHEMA,
                max_tokens=450,
                reasoning_effort="none",
            )
            best_idx = picked["best_index"]
            fallback_headline = picked["headline"]
            best_pos = pick_safe_text_position(candidates[best_idx].get("faces") or [], requested=picked["text_position"])
            accent = picked["accent_color"]
            reason = picked["reason"]
        except Exception as ex:
            log(f"    thumbnail vision selection fallback ({ex}); using top OpenCV/YuNet candidate [{best_idx}]")

    return {
        "best_index": best_idx,
        "headline": fallback_headline,
        "text_position": best_pos,
        "accent_color": accent,
        "reason": reason,
    }


def _apply_color_pop(bgr, mode="edited"):
    """Apply LAB CLAHE + HSV vibrance + contrast pop + subtle unsharp mask."""
    is_edited = (mode == "edited")
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8 if is_edited else 1.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    blend = 0.45 if is_edited else 0.20
    l_new = np.clip((1.0 - blend) * l_ch.astype(np.float32) + blend * l_eq.astype(np.float32), 0, 255).astype(np.uint8)
    popped = cv2.cvtColor(cv2.merge([l_new, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(popped, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_gain = 1.14 if is_edited else 1.06
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_gain, 0, 255)
    popped = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if is_edited:
        popped = cv2.convertScaleAbs(popped, alpha=1.06, beta=2)

    blur = cv2.GaussianBlur(popped, (0, 0), sigmaX=1.2)
    amt = 0.35 if is_edited else 0.18
    sharp = cv2.addWeighted(popped, 1.0 + amt, blur, -amt, 0)
    return sharp


def _apply_vignette(bgr, band_pos="top"):
    """Apply subtle radial vignette and local readability gradient behind the text band."""
    h, w = bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    nx = (xx - w / 2.0) / (w / 2.0)
    ny = (yy - h / 2.0) / (h / 2.0)
    r2 = np.clip(nx * nx + ny * ny, 0.0, 2.0)
    radial = 1.0 - 0.18 * np.clip((r2 - 0.35) / 1.25, 0.0, 1.0)

    mask = radial.astype(np.float32)
    if band_pos in SAFE_BANDS:
        y0, y1, cy = SAFE_BANDS[band_pos]
        half_span = max(140.0, (y1 - y0) * 0.95)
        ys = np.arange(h, dtype=np.float32).reshape(h, 1)
        band_dark = 0.45 * np.exp(-(((ys - float(cy)) / half_span) ** 2))
        mask = mask * (1.0 - band_dark)

    out = np.clip(bgr.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
    return out


def _wrap_headline_lines(headline):
    """Split 1-5 word headline into 1 or 2 balanced lines for 1080px-wide Shorts safe zone."""
    words = headline.split()
    if len(words) <= 2 and len(headline) <= 13:
        return [headline]
    if len(words) == 2:
        return [words[0], words[1]]
    best_split = 1
    best_diff = 10 ** 6
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        diff = abs(len(l1) - len(l2))
        if diff < best_diff:
            best_diff = diff
            best_split = i
    return [" ".join(words[:best_split]), " ".join(words[best_split:])]


def _format_ass_headline(headline, accent_color="yellow"):
    """Format headline with balanced 2-line wrap and accent color on impact/number word."""
    lines = _wrap_headline_lines(headline)
    acc_hex = ASS_COLORS.get(accent_color, ASS_COLORS["yellow"])
    all_words = headline.split()
    target_idx = len(all_words) - 1
    for i, w in enumerate(all_words):
        if "$" in w or any(ch.isdigit() for ch in w):
            target_idx = i
            break

    word_cursor = 0
    ass_lines = []
    for line in lines:
        parts = []
        for w in line.split():
            esc_w = R.esc(w)
            if word_cursor == target_idx and len(all_words) >= 2:
                parts.append(rf"{{\c{acc_hex}}}{esc_w}{{\c&H00FFFFFF&}}")
            else:
                parts.append(esc_w)
            word_cursor += 1
        ass_lines.append(" ".join(parts))

    max_line_len = max(len(x) for x in lines)
    if len(all_words) <= 2 and max_line_len <= 10:
        fsize = 118
    elif max_line_len > 14:
        fsize = 90
    else:
        fsize = 104
    return r"\N".join(ass_lines), fsize


def _ensure_jpeg_under_limit(path, max_bytes=1_800_000, start_quality=92):
    """Ensure JPEG file size is safely under YouTube's 2 MB limit."""
    if not os.path.exists(path):
        return
    if os.path.getsize(path) <= max_bytes:
        return
    im = cv2.imread(path)
    if im is None:
        return
    for q in (min(start_quality - 5, 86), 80, 74, 68):
        cv2.imwrite(path, im, [int(cv2.IMWRITE_JPEG_QUALITY), max(60, q)])
        if os.path.getsize(path) <= max_bytes:
            return


def render_thumbnail_image(
    candidate_path,
    out_path,
    mode="edited",
    headline="",
    text_position="top",
    accent_color="yellow",
    color_pop=True,
    vignette=True,
    text_overlay=True,
    fonts_dir=None,
    font_name="Anton",
    jpeg_quality=92,
):
    """Render final 1080x1920 JPEG thumbnail from candidate frame."""
    im = cv2.imread(candidate_path)
    if im is None:
        raise RuntimeError(f"Failed to read candidate frame: {candidate_path}")
    if im.shape[1] != OUT_W or im.shape[0] != OUT_H:
        im = cv2.resize(im, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)

    if color_pop:
        im = _apply_color_pop(im, mode=mode)

    pos = text_position if text_position in SAFE_BANDS else "top"
    if mode == "edited" and vignette:
        im = _apply_vignette(im, band_pos=pos)

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    clean_hl = _sanitize_headline(headline, max_words=5)
    want_text = (mode == "edited" and bool(text_overlay) and bool(clean_hl))

    if not want_text:
        cv2.imwrite(out_path, im, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        _ensure_jpeg_under_limit(out_path, start_quality=int(jpeg_quality))
        return out_path

    if not fonts_dir:
        fonts_dir = R.find_fonts_dir("auto", font_name)

    ass_text, fsize = _format_ass_headline(clean_hl, accent_color=accent_color)
    anchor_y = SAFE_BANDS[pos][2]
    tmp_dir = tempfile.mkdtemp(prefix="thumb_render_")
    try:
        graded_png = os.path.join(tmp_dir, "graded.png")
        ass_path = os.path.join(tmp_dir, "thumb.ass")
        cv2.imwrite(graded_png, im)
        ass_body = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Thumb,{font_name},{fsize},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,-1,0,0,0,100,100,2,0,1,12,5,5,90,90,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:05.00,Thumb,,0,0,0,,{{\\pos(540,{anchor_y})}}{ass_text}
"""
        with open(ass_path, "w", encoding="utf-8") as f:
            f.write(ass_body)

        r = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", graded_png,
                "-vf", f"ass=thumb.ass:fontsdir={R.fesc(fonts_dir)}",
                "-frames:v", "1", "-q:v", "2", out_path,
            ],
            capture_output=True, text=True, cwd=tmp_dir,
        )
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg thumbnail text burn failed: {r.stderr[-1000:]}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    _ensure_jpeg_under_limit(out_path, start_quality=int(jpeg_quality))
    return out_path


def generate_clip_thumbnail(
    out_path,
    cand_dir,
    video_path=None,
    cut_path=None,
    layout=None,
    clips_dir=None,
    clip_n=None,
    title="",
    hook="",
    desc="",
    cfg=None,
    yunet=None,
    fonts_dir=None,
    llm_client=None,
    has_flash=False,
    force_extract=False,
    overrides=None,
    log=print,
):
    """End-to-end thumbnail generation for one clip; returns structured metadata dict."""
    cfg = cfg or {}
    tcfg = resolve_thumbnail_cfg(cfg)
    ov = dict(overrides or {})

    mode = str(ov.get("mode") or tcfg["mode"]).strip().lower()
    if mode not in ("edited", "best_frame"):
        mode = "edited"
    use_vision = bool(ov["use_vision"]) if "use_vision" in ov and ov["use_vision"] is not None else tcfg["use_vision"]
    color_pop = bool(ov["color_pop"]) if "color_pop" in ov and ov["color_pop"] is not None else tcfg["color_pop"]
    vignette = bool(ov["vignette"]) if "vignette" in ov and ov["vignette"] is not None else tcfg["vignette"]
    text_overlay = bool(ov["text_overlay"]) if "text_overlay" in ov and ov["text_overlay"] is not None else tcfg["text_overlay"]

    candidates, source_kind, audio_peak_t = extract_candidate_frames(
        out_dir=cand_dir,
        video_path=video_path,
        cut_path=cut_path,
        layout=layout,
        clips_dir=clips_dir,
        clip_n=clip_n,
        cfg=cfg,
        yunet=yunet,
        num_candidates=tcfg["num_candidates"],
        has_flash=has_flash,
        force=force_extract,
        log=log,
    )

    if force_extract or any("heuristic_score" not in c for c in candidates):
        score_candidate_frames(candidates, yunet=yunet, audio_peak_t=audio_peak_t)
        manifest_path = os.path.join(cand_dir, "candidates.json")
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                manifest["candidates"] = candidates
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=1)
            except Exception:
                pass

    explicit_idx = ov.get("candidate_idx")
    if explicit_idx is not None:
        idx = int(explicit_idx)
        if not (0 <= idx < len(candidates)):
            raise ValueError(f"candidate_idx {idx} out of range (0..{len(candidates) - 1})")
        cand = candidates[idx]
        raw_hl = ov.get("headline")
        headline = _sanitize_headline(raw_hl, max_words=tcfg["text_max_words"]) if raw_hl is not None else derive_thumbnail_headline(title, hook, max_words=tcfg["text_max_words"])
        req_pos = ov.get("text_position") or "auto"
        pos = pick_safe_text_position(cand.get("faces") or [], requested=req_pos)
        accent = str(ov.get("accent_color") or "yellow").strip().lower()
        if accent not in ACCENT_COLORS:
            accent = "yellow"
        reason = "User selected frame"
    else:
        sel = select_best_candidate(
            candidates,
            title=title,
            hook=hook,
            desc=desc,
            llm_client=llm_client,
            tcfg={**tcfg, "use_vision": use_vision},
            sheet_path=os.path.join(cand_dir, "sheet.jpg"),
            log=log,
        )
        idx = sel["best_index"]
        cand = candidates[idx]
        headline = _sanitize_headline(ov["headline"], max_words=tcfg["text_max_words"]) if ov.get("headline") else sel["headline"]
        pos = pick_safe_text_position(cand.get("faces") or [], requested=ov["text_position"]) if ov.get("text_position") else sel["text_position"]
        accent = ov["accent_color"] if ov.get("accent_color") in ACCENT_COLORS else sel["accent_color"]
        reason = sel["reason"]

    if mode == "best_frame" or not text_overlay:
        final_hl = ""
    else:
        final_hl = headline

    render_thumbnail_image(
        candidate_path=cand["path"],
        out_path=out_path,
        mode=mode,
        headline=final_hl,
        text_position=pos,
        accent_color=accent,
        color_pop=color_pop,
        vignette=vignette,
        text_overlay=text_overlay,
        fonts_dir=fonts_dir,
        font_name=cfg.get("font_name", "Anton"),
        jpeg_quality=tcfg["jpeg_quality"],
    )

    return {
        "out": out_path,
        "mode": mode,
        "source": source_kind,
        "selected_idx": idx,
        "t": cand.get("t"),
        "headline": final_hl,
        "text_position": pos,
        "accent_color": accent,
        "reason": reason,
        "candidates_dir": cand_dir,
        "candidate_count": len(candidates),
        "file_size": os.path.getsize(out_path) if os.path.exists(out_path) else 0,
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _safe_cache_slug(item_id):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(item_id or "item")).strip("_") or "item"


def queue_item_cache_dir(work_root, item_id):
    return os.path.join(work_root, "state", "queued_clips", ".thumbs_cache", _safe_cache_slug(item_id))


def _resolve_run_context_for_item(work_root, item):
    """Best-effort lookup of clean cut, layout, hook, and flash info from work/<run_id>/run.json."""
    run_id = item.get("run_id")
    clip_n = str(item.get("clip_n") or "").zfill(2)
    if not run_id or not clip_n:
        return {}
    run_dir = os.path.join(work_root, "work", str(run_id))
    run_json = os.path.join(run_dir, "run.json")
    if not os.path.exists(run_json):
        return {}
    try:
        with open(run_json, "r", encoding="utf-8") as f:
            rj = json.load(f)
        picks = rj.get("picks") if isinstance(rj, dict) else None
        if not isinstance(picks, list):
            return {}
        pick = next((p for p in picks if isinstance(p, dict) and str(p.get("n") or "").zfill(2) == clip_n), None)
        if not pick:
            return {}
        clips_dir = os.path.join(run_dir, "clips")
        cut_path = os.path.join(clips_dir, f"{clip_n}.cut.mkv")
        return {
            "cut_path": cut_path if os.path.exists(cut_path) else None,
            "layout": pick.get("layout"),
            "clips_dir": clips_dir if os.path.isdir(clips_dir) else None,
            "clip_n": clip_n,
            "hook": pick.get("hook") or "",
            "has_flash": pick.get("flash") is not None,
        }
    except Exception:
        return {}


def resolve_yunet_path(work_root):
    p1 = os.path.join(work_root, "models", "face_detection_yunet_2023mar.onnx")
    if os.path.exists(p1):
        return p1
    p2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "face_detection_yunet_2023mar.onnx")
    return p2 if os.path.exists(p2) else p1


def get_queue_item_candidates(item, cfg, work_root, force_extract=False, log=print):
    """Ensure candidate frames exist and are scored for a queue item; return (candidates, source_kind)."""
    import youtube_queue as YQ

    mp4_path = YQ.resolve_item_mp4(item)
    if not mp4_path:
        raise FileNotFoundError(f"MP4 file not found for queue item {item.get('id')}")

    rctx = _resolve_run_context_for_item(work_root, item)
    cand_dir = queue_item_cache_dir(work_root, item.get("id"))
    yunet = resolve_yunet_path(work_root)
    tcfg = resolve_thumbnail_cfg(cfg)

    candidates, source_kind, audio_peak_t = extract_candidate_frames(
        out_dir=cand_dir,
        video_path=mp4_path,
        cut_path=rctx.get("cut_path"),
        layout=rctx.get("layout"),
        clips_dir=rctx.get("clips_dir"),
        clip_n=rctx.get("clip_n"),
        cfg=cfg,
        yunet=yunet,
        num_candidates=tcfg["num_candidates"],
        has_flash=bool(rctx.get("has_flash")),
        force=force_extract,
        log=log,
    )
    if force_extract or any("heuristic_score" not in c for c in candidates):
        score_candidate_frames(candidates, yunet=yunet, audio_peak_t=audio_peak_t)
        manifest_path = os.path.join(cand_dir, "candidates.json")
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                manifest["candidates"] = candidates
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=1)
            except Exception:
                pass
    return candidates, source_kind


def generate_for_queue_item(
    item,
    cfg,
    work_root,
    output_root=None,
    llm_client=None,
    force_extract=False,
    overrides=None,
    log=print,
):
    """Generate/re-render thumbnail .jpg alongside a queued clip's MP4; returns metadata dict."""
    import youtube_queue as YQ

    mp4_path = YQ.resolve_item_mp4(item)
    if not mp4_path:
        raise FileNotFoundError(f"MP4 file not found for queue item {item.get('id')}")

    stem, _ = os.path.splitext(mp4_path)
    out_path = stem + ".jpg"
    rctx = _resolve_run_context_for_item(work_root, item)
    cand_dir = queue_item_cache_dir(work_root, item.get("id"))
    yunet = resolve_yunet_path(work_root)
    fonts_dir = R.find_fonts_dir(cfg.get("fonts_dir", "auto"), cfg.get("font_name", "Anton"))

    meta = generate_clip_thumbnail(
        out_path=out_path,
        cand_dir=cand_dir,
        video_path=mp4_path,
        cut_path=rctx.get("cut_path"),
        layout=rctx.get("layout"),
        clips_dir=rctx.get("clips_dir"),
        clip_n=rctx.get("clip_n"),
        title=item.get("title_note") or item.get("title") or "",
        hook=rctx.get("hook") or "",
        desc=item.get("desc") or "",
        cfg=cfg,
        yunet=yunet,
        fonts_dir=fonts_dir,
        llm_client=llm_client,
        has_flash=bool(rctx.get("has_flash")),
        force_extract=force_extract,
        overrides=overrides,
        log=log,
    )

    fb_mp4 = item.get("fallback_path")
    fb_thumb = None
    if fb_mp4 and os.path.exists(fb_mp4):
        fb_stem, _ = os.path.splitext(fb_mp4)
        fb_cand = fb_stem + ".jpg"
        if os.path.abspath(fb_cand) != os.path.abspath(out_path):
            try:
                shutil.copy2(out_path, fb_cand)
                fb_thumb = fb_cand
            except OSError:
                fb_thumb = None

    item["thumb_path"] = out_path
    if fb_thumb:
        item["thumb_fallback_path"] = fb_thumb
    item["thumbnail"] = {
        "mode": meta["mode"],
        "source": meta["source"],
        "selected_idx": meta["selected_idx"],
        "t": meta["t"],
        "headline": meta["headline"],
        "text_position": meta["text_position"],
        "accent_color": meta["accent_color"],
        "reason": meta["reason"],
        "file_size": meta["file_size"],
        "updated_at": meta["updated_at"],
    }
    return meta
