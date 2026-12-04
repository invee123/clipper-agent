#!/usr/bin/env python3
"""YouTube Shorts thumbnail extraction, OpenCV/YuNet + Vision LLM art direction, and compositing."""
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
COMPOSITIONS = ("auto", "pip_card", "hero_face", "full_scene")
TEXT_POSITIONS = ("auto", "top", "middle", "bottom")
ACCENT_COLORS = ("yellow", "white", "red", "cyan")

# ASS BGR hex colors (&H00BBGGRR&)
ASS_COLORS = {
    "yellow": "&H0000E6FF&",
    "white": "&H00FFFFFF&",
    "red": "&H00303BFF&",
    "cyan": "&H00FFE500&",
}

# Safe vertical text anchors on 1080x1920
SAFE_BANDS = {
    "top": (160, 480, 320),
    "middle": (780, 1080, 930),
    "bottom": (1220, 1560, 1390),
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
        "composition": {"type": "string", "enum": ["pip_card", "hero_face", "full_scene"]},
        "focal_x": {"type": "integer"},
        "headline": {"type": "string"},
        "text_position": {"type": "string", "enum": ["bottom", "top"]},
        "accent_color": {"type": "string", "enum": ["yellow", "white", "red", "cyan"]},
        "reason": {"type": "string"},
    },
    "required": ["best_index", "composition", "focal_x", "headline", "text_position", "accent_color", "reason"],
    "additionalProperties": False,
}

THUMB_QA_SCHEMA = {
    "type": "object",
    "properties": {
        "pass": {"type": "boolean"},
        "defect": {
            "type": "string",
            "enum": ["none", "double_text", "blurry", "headless_or_cropped", "back_or_empty", "text_over_face"],
        },
        "fix": {
            "type": "string",
            "enum": ["none", "repick_frame", "move_text_top", "move_text_bottom"],
        },
        "reason": {"type": "string"},
    },
    "required": ["pass", "defect", "fix", "reason"],
    "additionalProperties": False,
}

_STOP_FILLERS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "from", "with", "this", "that", "it",
    "he", "she", "they", "we", "you", "his", "her", "their", "was", "were", "is", "are", "just", "then",
}

_DANGLING_TAIL = {
    "A", "AN", "THE", "IN", "ON", "AT", "TO", "OF", "FOR", "WITH", "AND", "OR",
    "BY", "MY", "HIS", "HER", "ITS", "FROM", "IS", "ARE", "WAS", "WERE",
}

GENERIC_HEADLINES = {
    "NO WAY", "WAIT FOR IT", "WATCH THIS", "WHAT HAPPENED", "HE DID WHAT",
    "NOT READY", "SO CRAZY", "OMG",
}

MANIFEST_VERSION = 5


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

    if len(chosen) < num_candidates and (hi - lo) > 0.5:
        for val in np.linspace(lo, hi, num_candidates * 2):
            if len(chosen) >= num_candidates:
                break
            t_r = round(float(val), 2)
            if all(abs(t_r - c) >= 0.25 for c in chosen):
                chosen.append(t_r)

    chosen.sort()
    return chosen[:num_candidates]


def _extract_single_frame(src, t, out_path, vf=None):
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, float(t)):.2f}", "-i", src]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-frames:v", "1", "-q:v", "2", out_path]
    subprocess.run(cmd, check=True, timeout=60)


def _point_in_box(px, py, box, tol=18):
    if not box or len(box) < 4:
        return False
    bx, by, bw, bh = box[:4]
    return (bx - tol) <= px <= (bx + bw + tol) and (by - tol) <= py <= (by + bh + tol)


def _detect_overlay_bounds(raw_bgr, face):
    """Detect straight rectangular webcam overlay boundaries (x, y, w, h) around face on raw_bgr."""
    H, W = raw_bgr.shape[:2]
    fx, fy, fw, fh = [float(v) for v in face[:4]]
    fcx = fx + fw / 2.0
    fcy = fy + fh / 2.0

    # Channel-max Sobel catches sharp OBS overlay borders even across iso-luminance color cuts
    dx = np.max(np.abs(cv2.Sobel(raw_bgr, cv2.CV_32F, 1, 0, ksize=3)), axis=2)
    dy = np.max(np.abs(cv2.Sobel(raw_bgr, cv2.CV_32F, 0, 1, ksize=3)), axis=2)

    def _pick_seam(grad_mat, is_vertical, search_lo, search_hi, inward_dir):
        if search_hi - search_lo < 4:
            return None
        if is_vertical:
            sl = grad_mat[:, search_lo:search_hi]
            fracs = np.mean(sl > 28.0, axis=0)
            meds = np.median(sl, axis=0)
        else:
            sl = grad_mat[search_lo:search_hi, :]
            fracs = np.mean(sl > 28.0, axis=1)
            meds = np.median(sl, axis=1)
        valid = np.where((fracs >= 0.74) & (meds >= 32.0))[0]
        if valid.size == 0:
            return None
        # Anchor on the innermost seam closest to the face so distant gameplay lines are never chosen
        if inward_dir > 0:
            best_rel = int(np.max(valid))
            cluster = valid[np.abs(valid - best_rel) <= 2]
            return int(search_lo + int(np.max(cluster))) + 2
        best_rel = int(np.min(valid))
        cluster = valid[np.abs(valid - best_rel) <= 2]
        return int(search_lo + int(np.min(cluster))) - 2

    vy0 = max(0, int(round(fy - 0.10 * fh)))
    vy1 = min(H, int(round(fy + 1.15 * fh)))
    if vy1 - vy0 < 24:
        return None
    dx_v = dx[vy0:vy1, :]

    left_lo = max(3, int(round(fcx - max(fw * 5.0, W * 0.65))))
    left_hi = max(left_lo, int(round(fx - 0.10 * fw)))
    right_lo = min(W - 3, int(round(fx + fw * 1.10)))
    right_hi = min(W - 3, int(round(fcx + max(fw * 5.0, W * 0.65))))

    det_x0 = _pick_seam(dx_v, True, left_lo, left_hi, +1)
    det_x1 = _pick_seam(dx_v, True, right_lo, right_hi, -1)

    bx0 = max(0, det_x0) if det_x0 is not None else 0
    bx1 = min(W, det_x1) if det_x1 is not None else W
    if bx1 - bx0 < max(48, int(round(fw * 1.2))):
        bx0, bx1 = 0, W
        det_x0 = det_x1 = None

    # Rectangular webcam overlays are always bounded horizontally on at least one side
    if det_x0 is None and det_x1 is None:
        return None

    hx0 = max(bx0 + 6, int(round(fx - 0.85 * fw)))
    hx1 = min(bx1 - 6, int(round(fx + fw * 1.85)))
    if hx1 - hx0 < 24:
        hx0 = max(0, int(round(fx)))
        hx1 = min(W, int(round(fx + fw)))
    dy_h = dy[:, hx0:hx1]

    top_lo = max(3, int(round(fcy - max(fh * 4.5, H * 0.72))))
    top_hi = max(top_lo, int(round(fy - 0.25 * fh)))
    bot_lo = min(H - 3, int(round(fy + fh * 1.10)))
    bot_hi = min(H - 3, int(round(fcy + max(fh * 4.5, H * 0.72))))

    det_y0 = _pick_seam(dy_h, False, top_lo, top_hi, +1)
    det_y1 = _pick_seam(dy_h, False, bot_lo, bot_hi, -1)

    by0 = max(0, det_y0) if det_y0 is not None else 0
    by1 = min(H, det_y1) if det_y1 is not None else H
    if by1 - by0 < max(48, int(round(fh * 1.2))):
        by0, by1 = 0, H
        det_y0 = det_y1 = None

    if det_x0 is None and det_x1 is None and det_y0 is None and det_y1 is None:
        return None
    return (int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0))


def _tight_face_crop(raw_bgr, face, hint_cam=None, cam_box=None):
    """Crop a clean square-ish head-and-shoulders portrait around face without border bleed."""
    H, W = raw_bgr.shape[:2]
    fx, fy, fw, fh = [float(v) for v in face[:4]]
    fcx = fx + fw / 2.0
    fcy = fy + fh / 2.0

    box = cam_box if cam_box is not None else _detect_overlay_bounds(raw_bgr, face)
    if box is None and _point_in_box(fcx, fcy, hint_cam, tol=20):
        # Ignore stale layout.cam boxes that chop through the top of the forehead/hair
        if float(hint_cam[1]) <= fy - fh * 0.25:
            box = hint_cam

    if box is not None:
        hx, hy, hw, hh = [int(v) for v in box[:4]]
        hx = max(0, min(W - 16, hx))
        hy = max(0, min(H - 16, hy))
        hw = max(16, min(W - hx, hw))
        hh = max(16, min(H - hy, hh))
        side = min(hw, hh, max(int(round(fw * 2.4)), int(round(fh * 2.2)), 180))
        x0 = int(round(max(hx, min(hx + hw - side, fcx - side / 2.0))))
        ideal_y0 = fcy + fh * 0.04 - side / 2.0
        max_y0_headroom = fy - fh * 0.36
        y0 = int(round(max(hy, min(hy + hh - side, min(ideal_y0, max_y0_headroom)))))
        return raw_bgr[y0:y0 + side, x0:x0 + side].copy()

    side = min(W, H, max(int(round(fw * 2.4)), int(round(fh * 2.2)), 180))
    x0 = int(round(max(0.0, min(float(W - side), fcx - side / 2.0))))
    ideal_y0 = fcy + fh * 0.04 - side / 2.0
    max_y0_headroom = fy - fh * 0.36
    y0 = int(round(max(0.0, min(float(H - side), min(ideal_y0, max_y0_headroom)))))
    return raw_bgr[y0:y0 + side, x0:x0 + side].copy()


def _pick_default_focal_x(raw_bgr, faces=None, layout=None):
    """Pick a good horizontal focal percentage (0..100) for gameplay/scene away from corner webcam."""
    H, W = raw_bgr.shape[:2]
    conf_faces = [f for f in (faces or []) if len(f) >= 5 and f[4] >= 0.65]
    exclude_box = None
    if layout and layout.get("layout") == "avatar" and layout.get("cam"):
        exclude_box = layout["cam"]
    elif conf_faces:
        bf = max(conf_faces, key=lambda f: f[2] * f[3])
        if bf[2] < 0.16 * W:
            exclude_box = [max(0, bf[0] - bf[2]), max(0, bf[1] - bf[3]), bf[2] * 3, bf[3] * 3]

    if exclude_box is None and conf_faces:
        bf = max(conf_faces, key=lambda f: f[2] * f[3])
        return int(round(max(15.0, min(85.0, (bf[0] + bf[2] / 2.0) * 100.0 / float(W)))))

    # Edge saliency center-of-mass excluding any corner webcam box
    sw = 320
    sh = max(2, int(round(sw * H / float(W))))
    gray = cv2.cvtColor(cv2.resize(raw_bgr, (sw, sh)), cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.abs(gx) + np.abs(gy)
    if exclude_box:
        sx = sw / float(W)
        sy = sh / float(H)
        ex0 = max(0, int(exclude_box[0] * sx))
        ey0 = max(0, int(exclude_box[1] * sy))
        ex1 = min(sw, int((exclude_box[0] + exclude_box[2]) * sx))
        ey1 = min(sh, int((exclude_box[1] + exclude_box[3]) * sy))
        mag[ey0:ey1, ex0:ex1] *= 0.05
    col_energy = np.sum(mag, axis=0).astype(np.float64)
    xs = np.linspace(0.0, 1.0, sw)
    center_prior = 0.65 + 0.35 * np.exp(-(((xs - 0.52) / 0.35) ** 2))
    prof = (col_energy ** 1.4) * center_prior
    tot = float(np.sum(prof))
    if tot > 1e-6:
        fx = float(np.sum(np.arange(sw) * prof) / tot) * 100.0 / float(sw)
    else:
        fx = 55.0
    if exclude_box:
        ex_mid = (exclude_box[0] + exclude_box[2] / 2.0) / float(W)
        if ex_mid < 0.35:
            fx = max(56.0, fx)
        elif ex_mid > 0.65:
            fx = min(44.0, fx)
    return int(round(max(22.0, min(78.0, fx))))


def _alpha_paste_rounded_card(canvas, card_bgr, x, y, radius=32, border=8):
    """Overlay card_bgr onto canvas with rounded corners, crisp white border, and soft drop shadow."""
    ch, cw = card_bgr.shape[:2]
    H, W = canvas.shape[:2]
    total_w = cw + 2 * border
    total_h = ch + 2 * border

    # Rounded mask at 2x resolution for anti-aliased edges
    ss = 2
    mask_hi = np.zeros((total_h * ss, total_w * ss), dtype=np.uint8)
    r_hi = max(4, (radius + border) * ss)
    w_hi, h_hi = total_w * ss, total_h * ss
    cv2.rectangle(mask_hi, (r_hi, 0), (w_hi - r_hi, h_hi), 255, -1)
    cv2.rectangle(mask_hi, (0, r_hi), (w_hi, h_hi - r_hi), 255, -1)
    for cx, cy in ((r_hi, r_hi), (w_hi - r_hi, r_hi), (r_hi, h_hi - r_hi), (w_hi - r_hi, h_hi - r_hi)):
        cv2.circle(mask_hi, (cx, cy), r_hi, 255, -1)
    outer_mask = cv2.resize(mask_hi, (total_w, total_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Inner card mask
    inner_hi = np.zeros((ch * ss, cw * ss), dtype=np.uint8)
    ri_hi = max(2, radius * ss)
    wi_hi, hi_hi = cw * ss, ch * ss
    cv2.rectangle(inner_hi, (ri_hi, 0), (wi_hi - ri_hi, hi_hi), 255, -1)
    cv2.rectangle(inner_hi, (0, ri_hi), (wi_hi, hi_hi - ri_hi), 255, -1)
    for cx, cy in ((ri_hi, ri_hi), (wi_hi - ri_hi, ri_hi), (ri_hi, hi_hi - ri_hi), (wi_hi - ri_hi, hi_hi - ri_hi)):
        cv2.circle(inner_hi, (cx, cy), ri_hi, 255, -1)
    inner_mask = cv2.resize(inner_hi, (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Soft drop shadow on canvas
    pad = 40
    sh_buf = np.zeros((total_h + 2 * pad, total_w + 2 * pad), dtype=np.float32)
    sh_buf[pad:pad + total_h, pad:pad + total_w] = outer_mask
    sh_blur = cv2.GaussianBlur(sh_buf, (41, 41), 16) * 0.55

    sy0 = max(0, y + 10 - pad)
    sx0 = max(0, x - pad)
    sy1 = min(H, y + 10 - pad + sh_blur.shape[0])
    sx1 = min(W, x - pad + sh_blur.shape[1])
    by0 = sy0 - (y + 10 - pad)
    bx0 = sx0 - (x - pad)
    by1 = by0 + (sy1 - sy0)
    bx1 = bx0 + (sx1 - sx0)
    if sy1 > sy0 and sx1 > sx0:
        sa = sh_blur[by0:by1, bx0:bx1, None]
        canvas[sy0:sy1, sx0:sx1] = np.clip(
            canvas[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 - sa), 0, 255
        ).astype(np.uint8)

    # White rounded border frame + inner reaction image
    framed = np.full((total_h, total_w, 3), 248, dtype=np.uint8)
    im_a = inner_mask[:, :, None]
    framed[border:border + ch, border:border + cw] = np.clip(
        card_bgr.astype(np.float32) * im_a + framed[border:border + ch, border:border + cw].astype(np.float32) * (1.0 - im_a),
        0, 255,
    ).astype(np.uint8)

    # Paste onto canvas
    cy0, cx0 = max(0, y), max(0, x)
    cy1, cx1 = min(H, y + total_h), min(W, x + total_w)
    fy0, fx0 = cy0 - y, cx0 - x
    fy1, fx1 = fy0 + (cy1 - cy0), fx0 + (cx1 - cx0)
    if cy1 > cy0 and cx1 > cx0:
        oa = outer_mask[fy0:fy1, fx0:fx1, None]
        roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
        fg = framed[fy0:fy1, fx0:fx1].astype(np.float32)
        canvas[cy0:cy1, cx0:cx1] = np.clip(fg * oa + roi * (1.0 - oa), 0, 255).astype(np.uint8)
    return canvas


def _strip_is_visually_rich(strip_bgr):
    """Return True if a horizontal gameplay strip has rich visual detail rather than flat grass/wall."""
    if strip_bgr is None or strip_bgr.size == 0 or strip_bgr.shape[0] < 16 or strip_bgr.shape[1] < 16:
        return False
    sm = cv2.resize(strip_bgr, (160, 160), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    luma_std = float(np.std(gray))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    flat_frac = float(np.mean((np.abs(gx) + np.abs(gy)) < 12.0))
    return bool(luma_std >= 32.0 or (luma_std >= 24.0 and flat_frac <= 0.78))


def compose_vertical_frame(raw_bgr, faces=None, composition="auto", focal_x=None, layout=None):
    """Compose a clean 1080x1920 vertical thumbnail frame from a raw 16:9 BGR image."""
    H, W = raw_bgr.shape[:2]
    if H > W and abs(W / float(H) - (OUT_W / float(OUT_H))) < 0.08:
        return cv2.resize(raw_bgr, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)

    conf_faces = [f for f in (faces or []) if len(f) >= 5 and f[4] >= 0.65]
    best_face = max(conf_faces, key=lambda f: f[2] * f[3]) if conf_faces else None
    is_avatar = bool(layout and layout.get("layout") == "avatar" and layout.get("cam"))
    hint_cam = (layout or {}).get("cam")
    cam_box = None
    if best_face is not None and not is_avatar:
        cam_box = _detect_overlay_bounds(raw_bgr, best_face)
        if cam_box is None and _point_in_box(best_face[0] + best_face[2] / 2.0, best_face[1] + best_face[3] / 2.0, hint_cam, tol=20):
            if float(hint_cam[1]) <= float(best_face[1]) - float(best_face[3]) * 0.25:
                cam_box = hint_cam

    cw_bg = min(W, max(2, R.even(H * 9 / 16)))
    has_rich_gameplay = False
    if cam_box is not None:
        ex, _ey, ew, _eh = [float(v) for v in cam_box[:4]]
        left_end = max(0, int(round(ex)) - 4)
        right_start = min(W, int(round(ex + ew)) + 4)
        cand_strips = []
        if left_end >= cw_bg:
            cand_strips.append(raw_bgr[:, :left_end])
        if W - right_start >= cw_bg:
            cand_strips.append(raw_bgr[:, right_start:])
        has_rich_gameplay = any(_strip_is_visually_rich(s) for s in cand_strips)

    has_large_cam = bool(
        best_face is not None
        and not is_avatar
        and (
            float(best_face[2]) >= 0.14 * W
            or (
                cam_box is not None
                and 0.36 * W <= float(cam_box[2]) <= 0.85 * W
            )
        )
    )

    comp = str(composition or "auto").strip().lower()
    if comp not in COMPOSITIONS:
        comp = "auto"

    if comp == "auto":
        if is_avatar:
            comp = "pip_card"
        elif best_face is not None:
            comp = "hero_face" if (float(best_face[2]) >= 0.14 * W or (has_large_cam and not has_rich_gameplay)) else "pip_card"
        else:
            comp = "full_scene"
    elif comp == "pip_card":
        if best_face is not None and not is_avatar and (float(best_face[2]) >= 0.16 * W or (has_large_cam and not has_rich_gameplay)):
            # Large webcam with flat/empty background leaves no rich gameplay; use hero_face
            comp = "hero_face"

    if comp == "hero_face":
        if best_face is not None and (float(best_face[2]) >= 0.08 * W or cam_box is not None):
            fx, fy, fw, fh = [float(v) for v in best_face[:4]]
            fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
            if cam_box is not None and (cam_box[2] < W * 0.92 or cam_box[3] < H * 0.92):
                hx, hy, hw, hh = [int(v) for v in cam_box[:4]]
                hx = max(0, min(W - 16, hx))
                hy = max(0, min(H - 16, hy))
                hw = max(16, min(W - hx, hw))
                hh = max(16, min(H - hy, hh))
                ch = min(hh, H)
                cw = min(hw, max(2, R.even(ch * 9 / 16)))
                ch = min(ch, max(2, R.even(cw * 16 / 9)))
                if cw >= 180 and ch >= 320:
                    x0 = int(round(max(hx, min(hx + hw - cw, fcx - cw / 2.0))))
                    ideal_y0 = fcy + fh * 0.12 - ch / 2.0
                    max_y0 = fy - fh * 0.35
                    y0 = int(round(max(hy, min(hy + hh - ch, min(ideal_y0, max_y0)))))
                    crop = raw_bgr[y0:y0 + ch, x0:x0 + cw]
                    return cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
            if fw >= 0.08 * W:
                ch = min(H, max(int(round(fh * 4.0)), 640))
                cw = min(W, max(2, R.even(ch * 9 / 16)))
                ch = min(H, max(2, R.even(cw * 16 / 9)))
                x0 = int(round(max(0.0, min(float(W - cw), fcx - cw / 2.0))))
                ideal_y0 = fcy + fh * 0.15 - ch / 2.0
                max_y0 = fy - fh * 0.35
                y0 = int(round(max(0.0, min(float(H - ch), min(ideal_y0, max_y0)))))
                crop = raw_bgr[y0:y0 + ch, x0:x0 + cw]
                return cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
        # Fallback if face too tiny or absent
        comp = "pip_card" if (best_face is not None or is_avatar) else "full_scene"

    fx_pct = int(focal_x) if focal_x is not None else _pick_default_focal_x(raw_bgr, faces=faces, layout=layout)
    fx_pct = max(15, min(85, fx_pct))
    cw = min(W, max(2, R.even(H * 9 / 16)))
    cx_px = W * (fx_pct / 100.0)
    gx0 = int(round(max(0.0, min(float(W - cw), cx_px - cw / 2.0))))

    # For non-stream full_scene, clamp crop window so a visible face isn't sliced off at the edge
    is_stream_layout = bool(layout and layout.get("layout") in ("split", "avatar") and layout.get("cam"))
    if comp == "full_scene" and not is_avatar and not is_stream_layout and best_face is not None:
        fx, _fy, fw, _fh = [float(v) for v in best_face[:4]]
        fcx = fx + fw / 2.0
        slices_face = (gx0 < fx + fw and gx0 + cw > fx) and not (gx0 <= fx and gx0 + cw >= fx + fw)
        near_face = abs(fcx - (gx0 + cw / 2.0)) <= (cw / 2.0 + 0.26 * W)
        if slices_face or near_face:
            pad_l = max(0.0, fx - 0.35 * fw)
            pad_r = min(float(W), fx + 1.35 * fw)
            lo_gx = max(0.0, pad_r - cw)
            hi_gx = min(float(W - cw), pad_l)
            if lo_gx <= hi_gx:
                gx0 = int(round(max(lo_gx, min(hi_gx, gx0))))
            else:
                gx0 = int(round(max(0.0, min(float(W - cw), fcx - cw / 2.0))))
            fx_pct = int(round((gx0 + cw / 2.0) * 100.0 / float(W)))

    # Only exclude corner/side webcam from background when rendering a separate PiP card
    if comp == "pip_card":
        exclude_box = hint_cam if is_avatar else cam_box
        if exclude_box is None and best_face is not None and not is_avatar and float(best_face[2]) < 0.095 * W:
            fx, fy, fw, fh = [float(v) for v in best_face[:4]]
            exclude_box = [max(0.0, fx - fw), max(0.0, fy - fh), fw * 3.0, fh * 3.0]
        if exclude_box is not None:
            ex, _ey, ew, _eh = [float(v) for v in exclude_box[:4]]
            left_hi = int(round(ex)) - 4 - cw
            right_lo = int(round(ex + ew)) + 4
            right_hi = W - cw
            intervals = []
            if left_hi >= 0:
                intervals.append((0, left_hi))
            if right_lo <= right_hi:
                intervals.append((right_lo, right_hi))
            if intervals:
                gx0 = int(min(
                    (max(lo, min(hi, gx0)) for lo, hi in intervals),
                    key=lambda cand: abs(cand - gx0),
                ))
                fx_pct = int(round((gx0 + cw / 2.0) * 100.0 / float(W)))

    bg = cv2.resize(raw_bgr[:, gx0:gx0 + cw], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)

    if comp == "pip_card" and (best_face is not None or is_avatar):
        if is_avatar:
            ax, ay, aw, ah = [int(v) for v in hint_cam[:4]]
            ax = max(0, min(W - 16, ax))
            ay = max(0, min(H - 16, ay))
            aw = max(16, min(W - ax, aw))
            ah = max(16, min(H - ay, ah))
            card_src = raw_bgr[ay:ay + ah, ax:ax + aw].copy()
            card_w = 390
            card_h = R.even(card_w * ah / float(aw))
            if card_h > 480:
                card_h = 480
                card_w = R.even(card_h * aw / float(ah))
        else:
            card_src = _tight_face_crop(raw_bgr, best_face, hint_cam=hint_cam, cam_box=cam_box)
            card_w, card_h = 420, 420
        card_resized = cv2.resize(card_src, (card_w, card_h), interpolation=cv2.INTER_LANCZOS4)
        # Place reaction card cleanly in top-right (or top-left if focal action sits right)
        card_x = 44 if fx_pct >= 68 else (OUT_W - card_w - 16 - 44)
        card_y = 92
        bg = _alpha_paste_rounded_card(bg, card_resized, card_x, card_y, radius=32, border=8)

    return bg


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
    """Extract candidate frames (raw 16:9 when cut_path exists, plus 1080x1920 vertical previews).

    Returns (candidates_list, source_kind, audio_peak_t) where source_kind is 'clean' or 'mp4'.
    """
    cfg = cfg or {}
    rcfg = cfg.get("render") if isinstance(cfg.get("render"), dict) else {}
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "candidates.json")

    use_clean = bool(cut_path and os.path.exists(cut_path))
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
                and cached.get("v") == MANIFEST_VERSION
                and len(cands) == int(num_candidates)
                and cached.get("source") == source_kind
                and cached.get("src_path") == src_path
                and all(os.path.exists(c.get("path", "")) for c in cands)
                and (not use_clean or all(os.path.exists(c.get("raw_path", "")) for c in cands))
            ):
                return cands, source_kind, cached.get("audio_peak_t")
        except Exception:
            pass

    for fn in os.listdir(out_dir):
        if re.match(r"^(?:cand|raw)_\d+\.jpg$", fn) or fn == "sheet.jpg":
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
        for idx, t in enumerate(ts_list):
            raw_fp = os.path.join(out_dir, f"raw_{idx}.jpg")
            cand_fp = os.path.join(out_dir, f"cand_{idx}.jpg")
            _extract_single_frame(cut_path, t, raw_fp, vf=None)
            candidates.append({"idx": idx, "t": t, "raw_path": raw_fp, "path": cand_fp, "source": "clean"})
        score_candidate_frames(candidates, yunet=yunet, audio_peak_t=audio_peak_t)
        for c in candidates:
            raw_im = cv2.imread(c["raw_path"])
            if raw_im is not None:
                vert = compose_vertical_frame(raw_im, faces=c.get("faces"), composition="auto", layout=layout)
                cv2.imwrite(c["path"], vert, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    else:
        vf = f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease,pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        for idx, t in enumerate(ts_list):
            fp = os.path.join(out_dir, f"cand_{idx}.jpg")
            _extract_single_frame(src_path, t, fp, vf=vf)
            candidates.append({"idx": idx, "t": t, "path": fp, "source": "mp4"})
        score_candidate_frames(candidates, yunet=yunet, audio_peak_t=audio_peak_t)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "v": MANIFEST_VERSION,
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


def detect_source_text(img_bgr):
    """Detect burned-in captions/subtitles in top or bottom bands; returns (zone, count) or (None, 0)."""
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return None, 0
    h, w = img_bgr.shape[:2]
    if h < 32 or w < 32:
        return None, 0

    sw = 640
    sh = max(2, int(round(sw * h / float(w))))
    sm = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)

    bright = (
        ((gray >= 215) & (hsv[:, :, 1] <= 75))
        | ((hsv[:, :, 2] >= 205) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 40))
    )
    dark = gray <= 60
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    near_dark = cv2.dilate(dark.astype(np.uint8), kernel) > 0
    glyph = (bright & near_dark).astype(np.uint8)

    x0 = int(sw * 0.08)
    x1 = int(sw * 0.92)
    for zone, y0, y1 in (("bottom", int(sh * 0.62), int(sh * 0.98)), ("top", int(sh * 0.02), int(sh * 0.34))):
        if y1 <= y0 + 10 or x1 <= x0 + 20:
            continue
        band = glyph[y0:y1, x0:x1]
        num, _labels, stats, centroids = cv2.connectedComponentsWithStats(band, connectivity=8)
        letters = []
        for i in range(1, num):
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if 4 <= bw <= 60 and 10 <= bh <= 90 and area >= 22:
                ar = bw / float(bh)
                if 0.12 <= ar <= 2.2:
                    letters.append((float(centroids[i][0]), float(centroids[i][1])))
        best_row = 0
        for _cx, cy in letters:
            row = [pt for pt in letters if abs(pt[1] - cy) <= 22.0]
            if len(row) >= 5:
                xs = [pt[0] for pt in row]
                if max(xs) - min(xs) >= 55.0:
                    best_row = max(best_row, len(row))
        if best_row >= 5:
            return zone, best_row
    return None, 0


def score_candidate_frames(candidates, yunet=None, audio_peak_t=None):
    """Score extracted candidate frames deterministically with OpenCV + YuNet, rejecting dark/menu frames."""
    det = None
    if yunet and os.path.exists(yunet):
        try:
            det = cv2.FaceDetectorYN.create(yunet, "", (640, 360), 0.6)
        except Exception:
            det = None

    raw_metrics = []
    for c in candidates:
        inspect_path = c.get("raw_path") or c["path"]
        im = cv2.imread(inspect_path)
        if im is None:
            raw_metrics.append({"valid": False})
            continue
        h, w = im.shape[:2]
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        luma_mean = float(np.mean(gray))
        luma_std = float(np.std(gray))
        sat_mean = float(np.mean(hsv[:, :, 1]))
        dark_frac = float(np.mean(gray < 28))
        bright_frac = float(np.mean(gray > 240))

        # Flatness metric catches UI/text menus ("Success!", "Skill Tree")
        sm_gray_grad = cv2.resize(gray, (320, max(2, int(round(320 * h / float(w))))))
        gx = cv2.Sobel(sm_gray_grad, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm_gray_grad, cv2.CV_32F, 0, 1, ksize=3)
        flat_frac = float(np.mean((np.abs(gx) + np.abs(gy)) < 8.0))

        y0, y1 = int(h * 0.10), int(h * 0.90)
        x0, x1 = int(w * 0.10), int(w * 0.90)
        sharp = float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())

        is_bad = (
            luma_mean < 24.0
            or luma_mean > 242.0
            or luma_std < 14.0
            or dark_frac > 0.45
            or bright_frac > 0.65
            or (flat_frac > 0.88 and sat_mean < 45.0)
        )
        src_zone, _src_cnt = detect_source_text(im)

        faces_out = []
        expr = 0.0
        face_sharp = 0.0
        if det is not None:
            sw = 640 if w >= h else 540
            sh = max(2, int(round(sw * h / float(w))))
            sm = cv2.resize(im, (sw, sh))
            det.setInputSize((sw, sh))
            _, detected = det.detect(sm)
            if detected is not None and len(detected):
                sx = w / float(sw)
                sy = h / float(sh)
                sm_gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
                best_row = max(detected, key=lambda f: f[2] * f[3])
                expr = _mouth_expressiveness(sm_gray, best_row)
                fx0 = max(0, int(best_row[0]))
                fy0 = max(0, int(best_row[1]))
                fx1 = min(sw, int(best_row[0] + best_row[2]))
                fy1 = min(sh, int(best_row[1] + best_row[3]))
                if fx1 > fx0 + 4 and fy1 > fy0 + 4:
                    face_sharp = float(cv2.Laplacian(sm_gray[fy0:fy1, fx0:fx1], cv2.CV_64F).var())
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
            "raw_w": w,
            "raw_h": h,
            "luma_mean": round(luma_mean, 1),
            "luma_std": round(luma_std, 1),
            "sat_mean": round(sat_mean, 1),
            "dark_frac": round(dark_frac, 3),
            "flat_frac": round(flat_frac, 3),
            "sharpness": round(sharp, 1),
            "face_sharpness": round(face_sharp, 1),
            "is_bad": is_bad,
            "source_text_zone": src_zone,
            "has_source_text": bool(src_zone),
            "faces": faces_out,
            "expressiveness": expr,
            "is_peak": is_peak,
        })

    sharp_vals = [m["sharpness"] for m in raw_metrics if m.get("valid") and not m.get("is_bad")]
    max_sharp = max(sharp_vals) if sharp_vals else 1.0
    if max_sharp <= 0:
        max_sharp = 1.0

    fsharp_vals = [m["face_sharpness"] for m in raw_metrics if m.get("valid") and not m.get("is_bad") and m.get("face_sharpness", 0) > 0]
    max_fsharp = max(fsharp_vals) if fsharp_vals else 1.0

    for c, m in zip(candidates, raw_metrics):
        if not m.get("valid"):
            c.update({"luma_mean": 0.0, "luma_std": 0.0, "sharpness": 0.0, "faces": [],
                      "expressiveness": 0.0, "is_bad": True, "is_blurry": False,
                      "source_text_zone": None, "has_source_text": False,
                      "best_face_x_pct": None, "best_face_w_pct": 0.0,
                      "is_peak": False, "heuristic_score": 0.0})
            continue
        sharp_norm = min(1.0, m["sharpness"] / max_sharp)
        fsharp_norm = min(1.0, m["face_sharpness"] / max_fsharp) if m["face_sharpness"] > 0 else sharp_norm
        sharp_pts = 24.0 * (0.65 * fsharp_norm + 0.35 * sharp_norm)

        face_pts = 0.0
        best_face_x_pct = None
        best_face_w_pct = 0.0
        conf_faces = [f for f in m["faces"] if f[4] >= 0.65]
        raw_area = float(max(1, m["raw_w"] * m["raw_h"]))
        if conf_faces:
            bf = max(conf_faces, key=lambda f: f[2] * f[3])
            area_frac = (bf[2] * bf[3]) / raw_area
            size_score = min(1.0, area_frac / 0.04)
            face_pts = 32.0 * (0.55 * bf[4] + 0.45 * size_score)
            best_face_x_pct = int(round((bf[0] + bf[2] / 2.0) * 100.0 / float(max(1, m["raw_w"]))))
            best_face_w_pct = round(bf[2] * 100.0 / float(max(1, m["raw_w"])), 1)

        if m["is_bad"]:
            is_blurry = False
        elif conf_faces:
            is_blurry = bool(m["face_sharpness"] < 22.0 and m["sharpness"] < 35.0)
        else:
            is_blurry = bool(
                m["sharpness"] < 38.0
                or (max_sharp >= 120.0 and m["sharpness"] < min(55.0, 0.15 * max_sharp))
            )

        expr_pts = 16.0 * m["expressiveness"] if conf_faces else 0.0
        exp_dist = abs(m["luma_mean"] - 122.0) / 122.0
        exp_score = max(0.0, 1.0 - exp_dist)
        sat_score = min(1.0, m["sat_mean"] / 100.0)
        rich_score = max(0.0, 1.0 - max(0.0, m["flat_frac"] - 0.35) / 0.65)
        color_pts = 18.0 * (0.35 * exp_score + 0.35 * sat_score + 0.30 * rich_score)
        peak_pts = 10.0 if m["is_peak"] else 0.0

        total = sharp_pts + face_pts + expr_pts + color_pts + peak_pts
        if m["is_bad"]:
            total -= 55.0
        if m["has_source_text"]:
            total -= 24.0
        if is_blurry:
            total -= 10.0
        total = round(max(0.0, min(100.0, total)), 1)

        c.update({
            "raw_w": m["raw_w"],
            "raw_h": m["raw_h"],
            "luma_mean": m["luma_mean"],
            "luma_std": m["luma_std"],
            "dark_frac": m["dark_frac"],
            "flat_frac": m["flat_frac"],
            "sharpness": m["sharpness"],
            "face_sharpness": m["face_sharpness"],
            "is_bad": m["is_bad"],
            "is_blurry": is_blurry,
            "source_text_zone": m["source_text_zone"],
            "has_source_text": m["has_source_text"],
            "faces": m["faces"],
            "best_face_x_pct": best_face_x_pct,
            "best_face_w_pct": best_face_w_pct,
            "expressiveness": m["expressiveness"],
            "is_peak": m["is_peak"],
            "heuristic_score": total,
        })
    return candidates


def build_contact_sheet(candidates, sheet_path):
    """Build a labeled contact sheet JPEG with [0]..[N-1] badges (16:9 tiles for raw frames, 9:16 for MP4)."""
    items = list(candidates[:12])
    if not items:
        raise ValueError("No candidates to build contact sheet")
    n = len(items)
    use_raw = any(c.get("raw_path") and os.path.exists(c.get("raw_path", "")) for c in items)
    if use_raw:
        tw, th = 384, 216
        cols = min(4, n) if n <= 4 else 4
    else:
        tw, th = 270, 480
        cols = min(4, n) if n <= 4 else 4
    rows = int(np.ceil(n / float(cols)))
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)

    for idx, c in enumerate(items):
        r = idx // cols
        col = idx % cols
        img_p = c.get("raw_path") if (use_raw and c.get("raw_path") and os.path.exists(c["raw_path"])) else c["path"]
        im = cv2.imread(img_p)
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


def _mask_thumb_profanity(text):
    """Mask profanity including standalone 'ass' so headlines stay clean on covers."""
    s = R.mask(text)
    s = re.sub(r"\bass\b", "a**", s, flags=re.I)
    return s


def _sanitize_headline(raw, max_words=4):
    """Normalize headline to complete 1-max_words punchy uppercase words, stripping dangling tails."""
    txt = re.sub(r"[{}\\]", "", str(raw or "")).strip()
    txt = _mask_thumb_profanity(txt)
    txt = re.sub(r"[^\w\s$!?'*-]", " ", txt)
    words = [w for w in txt.split() if w]
    if not words:
        return ""
    words = words[:max(2, int(max_words or 4))]
    while len(words) > 2 and words[-1].upper().strip("!?.,'\"") in _DANGLING_TAIL:
        words.pop()
    joined = " ".join(words).upper()
    while len(joined) > 24 and len(words) > 2:
        words.pop()
        while len(words) > 2 and words[-1].upper().strip("!?.,'\"") in _DANGLING_TAIL:
            words.pop()
        joined = " ".join(words).upper()
    if len(joined) > 24:
        joined = joined[:24].rsplit(" ", 1)[0].strip() or joined[:24]
    return joined


def _norm_echo_word(w):
    """Normalize a word for title/headline overlap checks (simple suffix + plural folding)."""
    s = re.sub(r"'s$", "", str(w or "").lower()).replace("'", "")
    if s.endswith("ies") and len(s) > 4:
        return s[:-3] + "y"
    if s.endswith("s") and not s.endswith("ss") and len(s) > 3:
        return s[:-1]
    if s.endswith("ed") and len(s) > 4:
        b = s[:-2]
        return b[:-1] if len(b) > 2 and b[-1] == b[-2] else b
    if s.endswith("ing") and len(s) > 5:
        b = s[:-3]
        return b[:-1] if len(b) > 2 and b[-1] == b[-2] else b
    return s


def headline_echoes_title(headline, title):
    """Return True if >=80% of headline's non-filler content words already appear in title."""
    hl_raw = re.sub(r"[^a-z0-9' ]", " ", (headline or "").lower()).split()
    tl_raw = re.sub(r"[^a-z0-9' ]", " ", (title or "").lower()).split()
    hwords = [_norm_echo_word(w) for w in hl_raw]
    twords = {_norm_echo_word(w) for w in tl_raw}
    hcontent = [w for w in hwords if w not in _STOP_FILLERS and (len(w) > 1 or w.isdigit())]
    tcontent = {w for w in twords if w not in _STOP_FILLERS and (len(w) > 1 or w.isdigit())}
    if not hcontent or not tcontent:
        return False
    overlap = sum(1 for w in hcontent if w in tcontent)
    return (overlap / float(len(hcontent))) >= 0.8


def derive_thumbnail_headline(title, hook="", max_words=4, thumb_options=None):
    """Deterministically derive a punchy complete ALL-CAPS thumbnail headline from thumb_options, hook, or title."""
    max_words = max(2, min(5, int(max_words or 4)))
    for opt in (thumb_options or []):
        cand = _sanitize_headline(opt, max_words=max_words)
        if cand and len(cand) <= 20 and cand not in GENERIC_HEADLINES and not headline_echoes_title(cand, title):
            return cand

    clean_hook = _sanitize_headline(hook, max_words=max_words)
    hook_words = clean_hook.split()
    if 2 <= len(hook_words) <= max_words and clean_hook not in GENERIC_HEADLINES:
        return clean_hook

    raw_title = _mask_thumb_profanity(re.sub(r"[{}\\]", "", str(title or "")).strip())
    raw_words = re.findall(r"[$*A-Za-z0-9']+|[!?]+", raw_title)
    words = [w for w in raw_words if not re.fullmatch(r"[!?]+", w)]
    if not words:
        return clean_hook or "WATCH THIS"

    filtered = [w for w in words if w.lower() not in _STOP_FILLERS]
    pool = filtered if len(filtered) >= 2 else words
    pick_words = pool[-min(3, max_words):] if len(pool) > max_words else pool
    for i, w in enumerate(pool):
        if "$" in w or any(ch.isdigit() for ch in w):
            start = max(0, min(i - 1, len(pool) - min(3, max_words)))
            pick_words = pool[start:start + min(3, max_words)]
            break
    out = _sanitize_headline(" ".join(pick_words), max_words=max_words)
    return out or "WATCH THIS"


def _overlap_area(box_a, box_b):
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    return iw * ih


def pick_safe_text_position(faces, requested="auto", avoid_zone=None):
    """Choose top/middle/bottom safe band minimizing overlap with YuNet faces on 1080x1920."""
    req = str(requested or "auto").strip().lower()
    avoid = str(avoid_zone or "").strip().lower()
    if avoid not in SAFE_BANDS:
        avoid = None

    conf_boxes = [
        (f[0], f[1], f[0] + f[2], f[1] + f[3])
        for f in (faces or [])
        if len(f) >= 5 and f[4] >= 0.65
    ]

    def band_overlap(pos):
        y0, y1, _ = SAFE_BANDS[pos]
        band_box = (60, y0, OUT_W - 60, y1)
        ov = sum(_overlap_area(band_box, fb) for fb in conf_boxes)
        if avoid and pos == avoid:
            ov += 1_000_000
        return ov

    if req in SAFE_BANDS and req != avoid:
        ov = band_overlap(req)
        if not conf_boxes or ov < 12000:
            return req

    order = ("bottom", "top", "middle")
    return min(order, key=lambda p: (band_overlap(p), order.index(p)))


def select_best_candidate(
    candidates,
    title="",
    hook="",
    desc="",
    llm_client=None,
    tcfg=None,
    sheet_path=None,
    layout=None,
    exclude_indices=None,
    qa_feedback=None,
    story="",
    thumb_options=None,
    llm_cfg=None,
    log=print,
):
    """Pick the best candidate index + composition + focal_x + headline + safe text placement."""
    if not candidates:
        raise ValueError("No candidate frames to select from")
    tcfg = tcfg or DEFAULT_THUMBNAIL_CFG
    max_words = int(tcfg.get("text_max_words", 4))

    max_n = min(12, len(candidates))
    exclude_set = {int(i) for i in (exclude_indices or ()) if 0 <= int(i) < max_n}
    allow_exclude = len(exclude_set) < len(candidates)

    ranked = sorted(
        range(len(candidates)),
        key=lambda i: (1 if (allow_exclude and i in exclude_set) else 0, -float(candidates[i].get("heuristic_score", 0.0)), i),
    )
    best_idx = ranked[0]
    fallback_headline = derive_thumbnail_headline(title, hook, max_words=max_words, thumb_options=thumb_options)
    clean_opts = []
    seen_opts = set()
    for raw_o in (thumb_options or []):
        so = _sanitize_headline(raw_o, max_words=min(3, max_words))
        if so and len(so) <= 20 and so not in GENERIC_HEADLINES and not headline_echoes_title(so, title):
            if so.lower() not in seen_opts:
                seen_opts.add(so.lower())
                clean_opts.append(so)
    best_cand = candidates[best_idx]
    best_faces = best_cand.get("faces") or []
    best_comp = "auto"
    best_focal_x = best_cand.get("best_face_x_pct")
    avoid_z = best_cand.get("source_text_zone")
    best_pos = (
        pick_safe_text_position(best_faces, requested="bottom", avoid_zone=avoid_z)
        if best_cand.get("source") == "clean"
        else pick_safe_text_position(best_faces, requested="auto", avoid_zone=avoid_z)
    )
    accent = "yellow"
    reason = "Selected top OpenCV/YuNet frame"

    is_stream_cam = bool(layout and layout.get("layout") in ("split", "avatar") and layout.get("cam"))

    use_vision = bool(tcfg.get("use_vision", True))
    if use_vision and llm_client is not None and not getattr(llm_client, "mock", False) and len(candidates) >= 1:
        if not sheet_path:
            sheet_path = os.path.join(os.path.dirname(candidates[0]["path"]), "sheet.jpg")
        try:
            build_contact_sheet(candidates, sheet_path)
            lines = []
            for idx, c in enumerate(candidates[:12]):
                hints = []
                fx_pct = c.get("best_face_x_pct")
                if fx_pct is not None:
                    hints.append(f"face @ x={fx_pct}%")
                elif c.get("faces") and any(f[4] >= 0.65 for f in c["faces"]):
                    hints.append("face")
                else:
                    hints.append("NO FACE")
                if c.get("has_source_text"):
                    hints.append(f"SOURCE TEXT ({c.get('source_text_zone') or 'edge'})")
                if c.get("is_blurry"):
                    hints.append("BLURRY")
                if c.get("is_peak"):
                    hints.append("audio peak")
                if c.get("is_bad"):
                    hints.append("DARK/MENU")
                if idx in exclude_set:
                    hints.append("REJECTED")
                lines.append(f"[{idx}] t={c.get('t', 0):.1f}s ({', '.join(hints)})")

            qa_note = f"\nPrevious pick failed QA: {qa_feedback}. Pick a DIFFERENT clean frame.\n" if qa_feedback else ""
            common_bans = (
                "- STRICT BANS (unless every frame has them): NEVER pick frames tagged SOURCE TEXT (burned-in captions collide with our headline), "
                "BLURRY, DARK/MENU, or REJECTED.\n"
                "- NEVER pick headless torsos, backs of people's heads, belt/waist close-ups, or empty walls/doors when a frame with a clear person/face or key subject exists.\n"
            )
            if is_stream_cam:
                comp_rules = (
                    "- GAMEPLAY & VISUAL CLARITY BEAT AUDIO: Prefer a sharp, colorful gameplay frame with unmistakable game subjects/props + corner reaction over zoomed static talking heads or empty grass/trees.\n"
                    "- composition:\n"
                    "  * 'pip_card': full-screen vertical gameplay with a clean rounded reaction face card in the corner — PICK THIS whenever at least half the frame shows recognizable gameplay alongside a webcam.\n"
                    "  * 'hero_face': dramatic close-up reaction portrait — RESERVE THIS ONLY when the best frame is a big emotional reaction and the rest of the frame is mostly empty background.\n"
                    "  * 'full_scene': pure full-screen gameplay/action (when no face or action matters most).\n"
                    "- focal_x: integer 0..100 horizontal % strictly on the GAMEPLAY side away from any corner webcam or chat.\n"
                )
            else:
                comp_rules = (
                    "- VISUAL CLARITY & SUBJECT FRAMING: Pick a sharp, iconic frame showing BOTH a clear human face/expression AND the main subject/action (car, stunt, object), OR a tight expressive face reaction.\n"
                    "- IMPORTANT 9:16 CROP RULE: The final vertical thumbnail only keeps ~32% of the horizontal width centered on focal_x! Place focal_x directly on the main person/face (use 'face @ x=XX%' as a guide) or center of action so nobody is sliced in half.\n"
                    "- composition: use 'hero_face' for close-up reactions or portraits, or 'full_scene' for full-height action/vehicle+person shots (do NOT use 'pip_card' for non-stream videos).\n"
                    "- focal_x: integer 0..100 horizontal % centered on the main person/subject.\n"
                )

            story_line = f"Story/Payoff: {str(story).strip()[:220]}\n" if str(story or "").strip() else ""
            opts_line = f"Suggested punchy headline options: {', '.join(clean_opts)}\n" if clean_opts else ""
            hl_choice_hint = (
                "  * Pick the suggested option that best fits the selected frame's expression/action, or write an even sharper 1-3 word punchline for that exact frame.\n"
                if clean_opts else ""
            )

            prompt = (
                f"You are a viral YouTube Shorts thumbnail art director. Pick the single best frame from this labeled contact sheet ([0]..[{max_n - 1}]).\n"
                f"Clip title: {title}\n"
                f"Clip hook: {hook}\n"
                f"Context: {(desc or '')[:220]}\n"
                f"{story_line}"
                f"{opts_line}"
                f"{qa_note}"
                f"Frames:\n" + "\n".join(lines) + "\n\n"
                "Selection rules:\n"
                f"{common_bans}"
                f"{comp_rules}"
                "- headline (1 + 1 = 3 Thumbnail Text Rule): 1-3 punchy ALL-CAPS words (<= 18 chars, COMPLETE phrase — never cut off mid-phrase like 'IN A', no hashtags, no profanity).\n"
                "  * Must COMPLEMENT the title and image — add stakes, emotion, or ironic contrast (e.g. 'BARE HANDS?!', 'TOP DOWN?!', 'ZERO REFUND', 'TRAP BUTTON', 'INSTANT REGRET', 'COOKED', 'WHO IS THAT?!').\n"
                "  * NEVER literally label what is visibly obvious ('GUY ON CAR', 'TREE DRIVER', 'WRONG PAPER') and NEVER repeat words from the title.\n"
                f"{hl_choice_hint}"
                "- text_position: 'bottom' (preferred) or 'top' (pick 'top' if the subject/action sits low).\n"
                "- accent_color: 'yellow', 'red', 'cyan', or 'white' for the punchline word.\n"
                'Reply with ONLY JSON: {"best_index":0,"composition":"full_scene","focal_x":55,"headline":"BARE HANDS?!","text_position":"bottom","accent_color":"red","reason":"short reason"}'
            )

            def _validate(obj):
                if not isinstance(obj, dict):
                    raise ValueError("expected JSON object")
                bi = int(obj["best_index"])
                if not (0 <= bi < max_n):
                    raise ValueError(f"best_index {bi} out of range")
                if allow_exclude and len(exclude_set) < max_n and bi in exclude_set:
                    raise ValueError(f"best_index {bi} was rejected by QA; pick another frame")
                comp = str(obj.get("composition") or "auto").strip().lower()
                if comp not in ("pip_card", "hero_face", "full_scene"):
                    comp = "auto"
                if not is_stream_cam and comp == "pip_card":
                    comp = "full_scene"
                fx = int(obj.get("focal_x", 50))
                fx = max(10, min(90, fx))
                raw_hl_in = _sanitize_headline(obj.get("headline"), max_words=max_words)
                if raw_hl_in:
                    if raw_hl_in in GENERIC_HEADLINES:
                        raise ValueError(f"headline {raw_hl_in!r} is too generic; write a clip-specific 1-3 word stakes/reaction punchline")
                    if title and headline_echoes_title(raw_hl_in, title):
                        raise ValueError(f"headline {raw_hl_in!r} repeats the title; write a complementary 1-3 word stakes/irony/reaction punchline")
                hl = raw_hl_in or fallback_headline
                tp = str(obj.get("text_position") or "bottom").strip().lower()
                if tp not in ("top", "bottom"):
                    tp = "bottom"
                ac = str(obj.get("accent_color") or "yellow").strip().lower()
                if ac not in ACCENT_COLORS:
                    ac = "yellow"
                rs = str(obj.get("reason") or "Selected by vision model")[:180]
                return {
                    "best_index": bi,
                    "composition": comp,
                    "focal_x": fx,
                    "headline": hl,
                    "text_position": tp,
                    "accent_color": ac,
                    "reason": rs,
                }

            thumb_kwargs = {
                "schema": THUMB_SCHEMA,
                "max_tokens": 4000,
                "reasoning_effort": (llm_cfg or {}).get("thumb_reasoning_effort", "low") if llm_cfg is not None else "none",
            }
            if isinstance(llm_client, llmmod.LLM):
                thumb_kwargs["temperature"] = float((llm_cfg or {}).get("thumb_temperature", 0.65))
            picked = llm_client.chat_json(
                "pick_thumbnail",
                "You are a viral YouTube Shorts thumbnail art director. Answer only with JSON.",
                [{"type": "text", "text": prompt}, llmmod.image_part(sheet_path)],
                _validate,
                **thumb_kwargs,
            )
            best_idx = picked["best_index"]
            best_comp = picked["composition"]
            best_focal_x = picked["focal_x"]
            fallback_headline = picked["headline"]
            accent = picked["accent_color"]
            reason = picked["reason"]
            picked_avoid = candidates[best_idx].get("source_text_zone")
            if candidates[best_idx].get("source") == "clean":
                best_pos = picked["text_position"]
                if picked_avoid and best_pos == picked_avoid:
                    best_pos = pick_safe_text_position(
                        candidates[best_idx].get("faces") or [],
                        requested=best_pos,
                        avoid_zone=picked_avoid,
                    )
            else:
                best_pos = pick_safe_text_position(
                    candidates[best_idx].get("faces") or [],
                    requested=picked["text_position"],
                    avoid_zone=picked_avoid,
                )
        except Exception as ex:
            log(f"    thumbnail vision selection fallback ({ex}); using top OpenCV/YuNet candidate [{best_idx}]")

    return {
        "best_index": best_idx,
        "composition": best_comp,
        "focal_x": best_focal_x,
        "headline": fallback_headline,
        "text_position": best_pos,
        "accent_color": accent,
        "reason": reason,
    }


def _apply_color_pop(bgr, mode="edited"):
    """Apply clean LAB CLAHE + HSV vibrance + crisp unsharp mask while keeping blacks rich."""
    is_edited = (mode == "edited")
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5 if is_edited else 1.15, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    blend = 0.30 if is_edited else 0.15
    l_new = np.clip((1.0 - blend) * l_ch.astype(np.float32) + blend * l_eq.astype(np.float32), 0, 255).astype(np.uint8)
    popped = cv2.cvtColor(cv2.merge([l_new, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(popped, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_gain = 1.16 if is_edited else 1.07
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_gain, 0, 255)
    popped = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if is_edited:
        popped = cv2.convertScaleAbs(popped, alpha=1.05, beta=1)

    blur = cv2.GaussianBlur(popped, (0, 0), sigmaX=1.2)
    amt = 0.30 if is_edited else 0.15
    return cv2.addWeighted(popped, 1.0 + amt, blur, -amt, 0)


def _apply_vignette(bgr, band_pos="bottom"):
    """Apply subtle corner vignette + smooth cinematic edge gradient behind text zone."""
    h, w = bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    nx = (xx - w / 2.0) / (w / 2.0)
    ny = (yy - h / 2.0) / (h / 2.0)
    r2 = np.clip(nx * nx + ny * ny, 0.0, 2.0)
    radial = (1.0 - 0.12 * np.clip((r2 - 0.45) / 1.25, 0.0, 1.0)).astype(np.float32)

    ys = np.arange(h, dtype=np.float32).reshape(h, 1)
    edge_grad = np.zeros((h, 1), dtype=np.float32)
    if band_pos == "bottom":
        # Transparent above y=1120, smooth quadratic fade to 76% dark tint at bottom
        t = np.clip((ys - 1120.0) / max(1.0, float(h - 1120)), 0.0, 1.0)
        edge_grad = 0.76 * (t * t)
    elif band_pos == "top":
        t = np.clip((620.0 - ys) / 620.0, 0.0, 1.0)
        edge_grad = 0.72 * (t * t)
    elif band_pos == "middle":
        edge_grad = 0.40 * np.exp(-(((ys - 930.0) / 240.0) ** 2))

    mask = radial * (1.0 - edge_grad)
    return np.clip(bgr.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)


def _wrap_headline_lines(headline):
    """Split 1-5 word headline into 1 or 2 balanced lines for massive Shorts display typography."""
    words = headline.split()
    if len(words) <= 1:
        return words
    if len(words) == 2 and len(headline) <= 10:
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
    """Format massive width-fitted 2-layer Anton headline (returns fg_ass, bg_shadow_ass, fsize)."""
    lines = _wrap_headline_lines(headline)
    acc_hex = ASS_COLORS.get(accent_color, ASS_COLORS["yellow"])
    all_words = headline.split()
    max_line_len = max((len(x) for x in lines), default=6)
    fsize = max(135, min(235, int(890.0 / (max(4, max_line_len) * 0.43))))

    # When 2 lines, highlight the entire second line (or impact/number word if single line)
    fg_lines = []
    bg_lines = []
    if len(lines) == 2:
        fg_lines.append(R.esc(lines[0]))
        fg_lines.append(rf"{{\c{acc_hex}}}{R.esc(lines[1])}{{\c&H00FFFFFF&}}")
        bg_lines = [R.esc(lines[0]), R.esc(lines[1])]
    else:
        target_idx = len(all_words) - 1
        for i, w in enumerate(all_words):
            if "$" in w or any(ch.isdigit() for ch in w):
                target_idx = i
                break
        parts = []
        for idx, w in enumerate(all_words):
            ew = R.esc(w)
            if idx == target_idx:
                parts.append(rf"{{\c{acc_hex}}}{ew}{{\c&H00FFFFFF&}}")
            else:
                parts.append(ew)
        fg_lines.append(" ".join(parts))
        bg_lines.append(" ".join(R.esc(w) for w in all_words))

    return r"\N".join(fg_lines), r"\N".join(bg_lines), fsize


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
    text_position="bottom",
    accent_color="yellow",
    color_pop=True,
    vignette=True,
    text_overlay=True,
    fonts_dir=None,
    font_name="Anton",
    jpeg_quality=92,
):
    """Render final 1080x1920 JPEG thumbnail from a vertical candidate frame."""
    im = cv2.imread(candidate_path)
    if im is None:
        raise RuntimeError(f"Failed to read candidate frame: {candidate_path}")
    if im.shape[1] != OUT_W or im.shape[0] != OUT_H:
        im = cv2.resize(im, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)

    if color_pop:
        im = _apply_color_pop(im, mode=mode)

    pos = text_position if text_position in SAFE_BANDS else "bottom"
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

    fg_text, bg_text, fsize = _format_ass_headline(clean_hl, accent_color=accent_color)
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
Style: Shadow,{font_name},{fsize},&H00000000,&H00000000,&H00000000,&H00000000,-1,0,0,0,100,100,3,0,1,20,0,5,60,60,0,1
Style: Thumb,{font_name},{fsize},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,3,0,1,15,0,5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:05.00,Shadow,,0,0,0,,{{\\pos(540,{anchor_y + 10})\\blur12\\1a&H90&\\3a&H55&}}{bg_text}
Dialogue: 1,0:00:00.00,0:00:05.00,Thumb,,0,0,0,,{{\\pos(540,{anchor_y})}}{fg_text}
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


def _detect_faces_bgr(img_bgr, yunet):
    """Detect faces on an in-memory BGR image using YuNet; returns [[x, y, w, h, score], ...]."""
    if img_bgr is None or not yunet or not os.path.exists(yunet):
        return []
    try:
        h, w = img_bgr.shape[:2]
        sw = 640 if w >= h else 540
        sh = max(2, int(round(sw * h / float(w))))
        det = cv2.FaceDetectorYN.create(yunet, "", (sw, sh), 0.6)
        sm = cv2.resize(img_bgr, (sw, sh))
        _, detected = det.detect(sm)
        if detected is None or len(detected) == 0:
            return []
        sx, sy = w / float(sw), h / float(sh)
        return [
            [
                int(round(f[0] * sx)),
                int(round(f[1] * sy)),
                int(round(f[2] * sx)),
                int(round(f[3] * sy)),
                round(float(f[4]), 3),
            ]
            for f in detected
        ]
    except Exception:
        return []


def _qa_rendered_thumbnail(out_path, headline="", llm_client=None, log=print):
    """Run a quick vision QA pass on the rendered 1080x1920 thumbnail to catch framing/text defects."""
    if llm_client is None or getattr(llm_client, "mock", False) or not out_path or not os.path.exists(out_path):
        return {"pass": True, "defect": "none", "fix": "none", "reason": ""}

    im = cv2.imread(out_path)
    if im is None:
        return {"pass": True, "defect": "none", "fix": "none", "reason": ""}

    tmp_dir = tempfile.mkdtemp(prefix="thumb_qa_")
    try:
        small_path = os.path.join(tmp_dir, "qa.jpg")
        small = cv2.resize(im, (360, 640), interpolation=cv2.INTER_AREA)
        cv2.imwrite(small_path, small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        hl_note = f"The overlaid headline should read {headline!r}." if headline else "There is no headline overlay."
        prompt = (
            f"Inspect this rendered 9:16 YouTube Shorts thumbnail. {hl_note}\n"
            "Fail (pass=false) ONLY if there is an obvious severe defect:\n"
            "- double_text: our headline overlaps burned-in source captions/subtitles -> fix='move_text_top' or 'move_text_bottom' (or 'repick_frame' if needed)\n"
            "- blurry: heavy motion blur makes the main subject smeared/unreadable -> fix='repick_frame'\n"
            "- headless_or_cropped: a person's head is cut off leaving a headless torso, or a key face is sliced in half at the edge -> fix='repick_frame'\n"
            "- back_or_empty: only backs of heads, empty ground/wall, or random unreadable close-up -> fix='repick_frame'\n"
            "- text_over_face: headline covers the main person's eyes/face -> fix='move_text_top' or 'move_text_bottom'\n"
            "Otherwise pass=true, defect='none', fix='none'.\n"
            'Reply with ONLY JSON: {"pass":true,"defect":"none","fix":"none","reason":"short reason"}'
        )

        def _validate_qa(obj):
            if not isinstance(obj, dict) or not isinstance(obj.get("pass"), bool):
                raise ValueError("expected pass boolean")
            defect = str(obj.get("defect") or "none").strip()
            if defect not in ("none", "double_text", "blurry", "headless_or_cropped", "back_or_empty", "text_over_face"):
                defect = "none" if obj["pass"] else "headless_or_cropped"
            fix = str(obj.get("fix") or "none").strip()
            if fix not in ("none", "repick_frame", "move_text_top", "move_text_bottom"):
                fix = "none" if obj["pass"] else "repick_frame"
            return {
                "pass": obj["pass"],
                "defect": defect,
                "fix": fix,
                "reason": str(obj.get("reason") or "")[:180],
            }

        return llm_client.chat_json(
            "qa_thumbnail",
            "You are a strict YouTube Shorts thumbnail QA reviewer. Answer only with JSON.",
            [{"type": "text", "text": prompt}, llmmod.image_part(small_path)],
            _validate_qa,
            schema=THUMB_QA_SCHEMA,
            max_tokens=1500,
            reasoning_effort="none",
        )
    except Exception as ex:
        log(f"    thumbnail QA skipped ({ex})")
        return {"pass": True, "defect": "none", "fix": "none", "reason": ""}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _compose_and_render_thumbnail(
    cand,
    source_kind,
    out_path,
    mode,
    comp,
    focal_x,
    final_hl,
    pos,
    accent,
    color_pop,
    vignette,
    text_overlay,
    layout,
    yunet,
    fonts_dir,
    font_name,
    jpeg_quality,
    explicit_text_pos=False,
):
    """Compose vertical frame (when clean raw exists) and render final thumbnail JPEG; returns final text_position."""
    render_src = cand["path"]
    tmp_comp_dir = None
    final_pos = pos
    avoid_z = None if explicit_text_pos else cand.get("source_text_zone")
    try:
        if source_kind == "clean" and cand.get("raw_path") and os.path.exists(cand["raw_path"]):
            raw_im = cv2.imread(cand["raw_path"])
            if raw_im is not None:
                vert = compose_vertical_frame(
                    raw_im,
                    faces=cand.get("faces"),
                    composition=comp,
                    focal_x=focal_x,
                    layout=layout,
                )
                if final_hl and not explicit_text_pos:
                    comp_faces = _detect_faces_bgr(vert, yunet)
                    if comp_faces or avoid_z:
                        final_pos = pick_safe_text_position(comp_faces, requested=final_pos, avoid_zone=avoid_z)
                tmp_comp_dir = tempfile.mkdtemp(prefix="thumb_comp_")
                render_src = os.path.join(tmp_comp_dir, "composed.png")
                cv2.imwrite(render_src, vert)

        render_thumbnail_image(
            candidate_path=render_src,
            out_path=out_path,
            mode=mode,
            headline=final_hl,
            text_position=final_pos,
            accent_color=accent,
            color_pop=color_pop,
            vignette=vignette,
            text_overlay=text_overlay,
            fonts_dir=fonts_dir,
            font_name=font_name,
            jpeg_quality=jpeg_quality,
        )
    finally:
        if tmp_comp_dir:
            shutil.rmtree(tmp_comp_dir, ignore_errors=True)
    return final_pos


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
    story="",
    thumb_options=None,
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
        comp = str(ov.get("composition") or "auto").strip().lower()
        if comp not in COMPOSITIONS:
            comp = "auto"
        focal_x = int(ov["focal_x"]) if ov.get("focal_x") is not None else None
        raw_hl = ov.get("headline")
        headline = _sanitize_headline(raw_hl, max_words=tcfg["text_max_words"]) if raw_hl is not None else derive_thumbnail_headline(title, hook, max_words=tcfg["text_max_words"], thumb_options=thumb_options)
        req_pos = ov.get("text_position") or ("bottom" if source_kind == "clean" else "auto")
        avoid_z = None if ov.get("text_position") else cand.get("source_text_zone")
        if source_kind == "clean" and req_pos in SAFE_BANDS and req_pos != avoid_z:
            pos = req_pos
        else:
            pos = pick_safe_text_position(cand.get("faces") or [], requested=req_pos, avoid_zone=avoid_z)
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
            layout=layout,
            story=story,
            thumb_options=thumb_options,
            llm_cfg=cfg.get("llm") if isinstance(cfg, dict) else None,
            log=log,
        )
        idx = sel["best_index"]
        cand = candidates[idx]
        comp = str(ov.get("composition") or sel.get("composition") or "auto").strip().lower()
        if comp not in COMPOSITIONS:
            comp = "auto"
        focal_x = int(ov["focal_x"]) if ov.get("focal_x") is not None else sel.get("focal_x")
        headline = _sanitize_headline(ov["headline"], max_words=tcfg["text_max_words"]) if ov.get("headline") else sel["headline"]
        req_pos = ov.get("text_position") or sel["text_position"]
        avoid_z = None if ov.get("text_position") else cand.get("source_text_zone")
        if source_kind == "clean" and req_pos in SAFE_BANDS and req_pos != avoid_z:
            pos = req_pos
        else:
            pos = pick_safe_text_position(cand.get("faces") or [], requested=req_pos, avoid_zone=avoid_z)
        accent = ov["accent_color"] if ov.get("accent_color") in ACCENT_COLORS else sel["accent_color"]
        reason = sel["reason"]

    final_hl = "" if (mode == "best_frame" or not text_overlay) else headline
    explicit_tp = bool(ov.get("text_position"))

    pos = _compose_and_render_thumbnail(
        cand=cand,
        source_kind=source_kind,
        out_path=out_path,
        mode=mode,
        comp=comp,
        focal_x=focal_x,
        final_hl=final_hl,
        pos=pos,
        accent=accent,
        color_pop=color_pop,
        vignette=vignette,
        text_overlay=text_overlay,
        layout=layout,
        yunet=yunet,
        fonts_dir=fonts_dir,
        font_name=cfg.get("font_name", "Anton"),
        jpeg_quality=tcfg["jpeg_quality"],
        explicit_text_pos=explicit_tp,
    )

    if use_vision and llm_client is not None and not getattr(llm_client, "mock", False) and explicit_idx is None and len(candidates) > 1:
        qa = _qa_rendered_thumbnail(out_path, headline=final_hl, llm_client=llm_client, log=log)
        if not qa.get("pass", True):
            fix = qa.get("fix") or "repick_frame"
            if fix in ("move_text_top", "move_text_bottom") and not explicit_tp and final_hl:
                new_pos = "top" if fix == "move_text_top" else "bottom"
                log(f"    thumbnail QA flagged ({qa.get('defect')}): {qa.get('reason')} -> moving text to {new_pos}")
                pos = _compose_and_render_thumbnail(
                    cand=cand,
                    source_kind=source_kind,
                    out_path=out_path,
                    mode=mode,
                    comp=comp,
                    focal_x=focal_x,
                    final_hl=final_hl,
                    pos=new_pos,
                    accent=accent,
                    color_pop=color_pop,
                    vignette=vignette,
                    text_overlay=text_overlay,
                    layout=layout,
                    yunet=yunet,
                    fonts_dir=fonts_dir,
                    font_name=cfg.get("font_name", "Anton"),
                    jpeg_quality=tcfg["jpeg_quality"],
                    explicit_text_pos=True,
                )
            else:
                log(f"    thumbnail QA flagged ({qa.get('defect')}): {qa.get('reason')} -> retrying selection without [{idx}]")
                sel2 = select_best_candidate(
                    candidates,
                    title=title,
                    hook=hook,
                    desc=desc,
                    llm_client=llm_client,
                    tcfg={**tcfg, "use_vision": use_vision},
                    sheet_path=os.path.join(cand_dir, "sheet.jpg"),
                    layout=layout,
                    exclude_indices={idx},
                    qa_feedback=f"{qa.get('defect')}: {qa.get('reason')}",
                    story=story,
                    thumb_options=thumb_options,
                    llm_cfg=cfg.get("llm") if isinstance(cfg, dict) else None,
                    log=log,
                )
                idx = sel2["best_index"]
                cand = candidates[idx]
                comp = str(ov.get("composition") or sel2.get("composition") or "auto").strip().lower()
                if comp not in COMPOSITIONS:
                    comp = "auto"
                focal_x = int(ov["focal_x"]) if ov.get("focal_x") is not None else sel2.get("focal_x")
                headline = _sanitize_headline(ov["headline"], max_words=tcfg["text_max_words"]) if ov.get("headline") else sel2["headline"]
                final_hl = "" if (mode == "best_frame" or not text_overlay) else headline
                req_pos = ov.get("text_position") or sel2["text_position"]
                avoid_z2 = None if explicit_tp else cand.get("source_text_zone")
                if source_kind == "clean" and req_pos in SAFE_BANDS and req_pos != avoid_z2:
                    pos = req_pos
                else:
                    pos = pick_safe_text_position(cand.get("faces") or [], requested=req_pos, avoid_zone=avoid_z2)
                accent = ov["accent_color"] if ov.get("accent_color") in ACCENT_COLORS else sel2["accent_color"]
                reason = sel2["reason"]
                pos = _compose_and_render_thumbnail(
                    cand=cand,
                    source_kind=source_kind,
                    out_path=out_path,
                    mode=mode,
                    comp=comp,
                    focal_x=focal_x,
                    final_hl=final_hl,
                    pos=pos,
                    accent=accent,
                    color_pop=color_pop,
                    vignette=vignette,
                    text_overlay=text_overlay,
                    layout=layout,
                    yunet=yunet,
                    fonts_dir=fonts_dir,
                    font_name=cfg.get("font_name", "Anton"),
                    jpeg_quality=tcfg["jpeg_quality"],
                    explicit_text_pos=explicit_tp,
                )

    return {
        "out": out_path,
        "mode": mode,
        "composition": comp,
        "focal_x": focal_x,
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
            "story": pick.get("story") or pick.get("why") or "",
            "thumb_options": list(pick.get("thumb_options") or []),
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
        story=rctx.get("story") or item.get("story") or item.get("why") or "",
        thumb_options=rctx.get("thumb_options") or item.get("thumb_options") or [],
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
        "composition": meta.get("composition"),
        "focal_x": meta.get("focal_x"),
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
