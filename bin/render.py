"""Clip renderer (port of the box pipeline's render.py).

clip dict fields (same as examples/clips.json):
  n, title, hook, src (section file), segs [[s,e],...] in section seconds,
  layout "split"|"face"|"blur"|"crop"|"avatar", cam [x,y,w,h], game [x,y,w,h] (optional, auto if missing), cap_y/hook_y optional.
"""
import glob, json, os, re, subprocess, sys
import numpy as np

import signals
import whisper_backend

OUT_W, OUT_H = 1080, 1920

PROF = {
    r'\bmotherfuck': 'motherf**k', r'\bfuck': 'f**k', r'\bshit': 'sh*t', r'\bbitch': 'b*tch', r'\bcunt': 'c**t',
    r'\bnigg\w*': 'n****', r'\basshole': 'a**hole', r'\bdick\b': 'd*ck', r'\bpussy': 'p***y',
    r'\bfag\w*': 'f*g', r'\bretard': 'r*tard', r'\bslut': 'sl*t',
}
DEFAULT_NAMEFIX = {r"^luci[ae]?$": "Lucia", r"^lucy$": "Lucia", r"^gta$": "GTA", r"^shaq$": "chat", r"^chad$": "chat"}


def find_fonts_dir(cfg_value, font_name="Anton"):
    if cfg_value and cfg_value != "auto":
        return os.path.expanduser(cfg_value)
    cands = [os.path.expanduser("~/Library/Fonts"), "/Library/Fonts", "/opt/homebrew/share/fonts",
             os.path.expanduser("~/.local/share/fonts"), "/usr/share/fonts", "/usr/local/share/fonts"]
    for d in cands:
        hits = glob.glob(f"{d}/**/{font_name}-Regular.ttf", recursive=True) + glob.glob(f"{d}/{font_name}*.ttf")
        if hits:
            return os.path.dirname(hits[0])
    try:
        out = subprocess.run(["fc-list", f":family={font_name}", "file"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            p = line.split(":")[0].strip()
            if p and os.path.basename(p).startswith(font_name + "-"):
                return os.path.dirname(p)
    except FileNotFoundError:
        pass
    raise RuntimeError(f"Font {font_name} not found. On a Mac: brew install --cask font-anton")


def fesc(path):
    """Escape a path for use as a filter option value inside -filter_complex."""
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace(",", "\\,") \
               .replace("[", "\\[").replace("]", "\\]").replace(";", "\\;")


def mask(w):
    for k, v in PROF.items():
        w = re.sub(k, v, w, flags=re.I)
    return w


def fixword(raw, namefix):
    t = raw
    bare = re.sub(r'^\W+|\W+$', '', t)
    for pat, rep in namefix.items():
        if bare and re.search(pat, bare, flags=re.I):
            t = t.replace(bare, rep, 1); break
    return mask(t)


def ts(t):
    t = max(0, t); h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def esc(s):
    return s.replace("{", "(").replace("}", ")").replace("\\", "")


def build_ass(words, dur, hook, path, cap_y, hook_y=58, font="Anton", hook_s=3.0):
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,{font},78,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,8,3,8,30,30,22,1
Style: Cap,{font},92,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,2,0,1,7,3,5,50,50,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 1,0:00:00.00,{ts(min(dur, hook_s) if hook_s else dur)},Hook,,0,0,0,,{{\\pos(540,{hook_y})\\fscx90\\fscy90\\t(0,90,\\fscx100\\fscy100)\\fad(0,250)}}{esc(hook)}
"""
    durs = [max(0.05, float(w.get("e", 0)) - float(w.get("s", 0))) for w in words]
    avg_dur = (sum(durs) / len(durs)) if durs else 0.35
    max_words = 2 if avg_dur < 0.28 else 3
    max_chars = 14 if avg_dur < 0.28 else 18
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w["s"] - cur[-1]["e"] > 0.55 or
                    len("".join(x["w"] for x in cur + [w])) > max_chars or
                    re.search(r'[.?!,]$', cur[-1]["raw"])):
            chunks.append(cur); cur = []
        cur.append(w)
    if cur: chunks.append(cur)
    ev = [hdr]
    for ci, ch in enumerate(chunks):
        cend = ch[-1]["e"] + 0.25
        if ci + 1 < len(chunks): cend = min(cend, chunks[ci + 1][0]["s"])
        cend = min(cend, dur)
        for wi, w in enumerate(ch):
            st = w["s"]; en = ch[wi + 1]["s"] if wi + 1 < len(ch) else cend
            if st >= dur: continue
            if en <= st: en = st + 0.05
            parts = []
            for wj, x in enumerate(ch):
                if wj == wi:
                    if x.get("loud"):
                        parts.append(r"{\c&H2040FF&\fscx92\fscy92\t(0,55,\fscx118\fscy118)\t(55,115,\fscx110\fscy110)}" + esc(x["w"]) + r"{\c&HFFFFFF&\fscx100\fscy100}")
                    else:
                        parts.append(r"{\c&H00E5FF&\fscx94\fscy94\t(0,55,\fscx114\fscy114)\t(55,110,\fscx106\fscy106)}" + esc(x["w"]) + r"{\c&HFFFFFF&\fscx100\fscy100}")
                else:
                    parts.append(esc(x["w"]))
            ev.append(f"Dialogue: 0,{ts(st)},{ts(en)},Cap,,0,0,0,,{{\\pos(540,{cap_y})}}" + " ".join(parts))
    with open(path, "w") as f:
        f.write("\n".join(ev) + "\n")


def probe_dur(fp, sel):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", sel, "-show_entries", "packet=pts_time,duration_time",
                        "-of", "csv=p=0", fp], capture_output=True, text=True).stdout.strip().splitlines()
    rows = [x for x in r if x and "N/A" not in x.split(",")[0]]
    if not rows:
        return 0.0
    last = rows[-1].split(",")
    try:
        return float(last[0]) + float(last[1] if len(last) > 1 and last[1] not in ("", "N/A") else 0)
    except ValueError:
        return 0.0


def probe_wh(fp):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", fp], capture_output=True, text=True).stdout.strip().split(",")
    return int(r[0]), int(r[1])


def av_check(fp, tol=0.5):
    vd = probe_dur(fp, "v:0"); ad = probe_dur(fp, "a:0")
    return vd, ad, (vd > 0 and ad > 0 and abs(vd - ad) < tol)


def make_cut(src, segs, cut):
    parts = []; fc = []
    for i, (s, e) in enumerate(segs):
        d = e - s
        fc.append(f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS,fps=30[v{i}];")
        fc.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS,afade=t=in:d=0.03,afade=t=out:st={max(0, d - 0.06):.3f}:d=0.06[a{i}];")
        parts.append(f"[v{i}][a{i}]")
    fc.append("".join(parts) + f"concat=n={len(segs)}:v=1:a=1[v][a]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-filter_complex", "".join(fc), "-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-c:a", "pcm_s16le", "-ar", "48000", cut], check=True)


def smooth_track_expr(pts, segs, dur, cw, W, smooth_alpha=0.35):
    """Turn [(t, cx)] tracking points into a smoothed piecewise-linear ffmpeg crop X expression."""
    pt = np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2))
    bounds = [0.0]
    for s0, e0 in segs:
        bounds.append(bounds[-1] + (e0 - s0))
    bounds[-1] = max(bounds[-1], dur)
    if len(bounds) == 2 and dur > 0:
        bounds = [0.0, dur]
    T_all, X_all, B_all = [], [], []
    a = float(smooth_alpha)
    keep = 1.0 - a
    for k in range(len(bounds) - 1):
        b0, b1 = bounds[k], bounds[k + 1]
        T = np.arange(b0, b1, 0.2)
        if len(T) == 0:
            continue
        sel = pt[(pt[:, 0] >= b0 - 0.01) & (pt[:, 0] < b1)] if len(pt) else pt
        if len(sel) == 0:
            X = np.full(len(T), W / 2.0)
        else:
            xs = sel[:, 1].copy()
            for i in range(len(xs)):
                xs[i] = np.median(sel[max(0, i - 1):i + 2, 1])
            X = np.interp(T, sel[:, 0], xs)
        for i in range(1, len(X)):
            X[i] = keep * X[i - 1] + a * X[i]
        for i in range(len(X) - 2, -1, -1):
            X[i] = keep * X[i + 1] + a * X[i]
        T_all.append(T); X_all.append(X); B_all.append(b1)
    terms = []
    for T, X, B1 in zip(T_all, X_all, B_all):
        X = np.clip(X - cw / 2, 0, max(0, W - cw))
        for i in range(len(T)):
            t0 = T[i]; t1 = T[i + 1] if i + 1 < len(T) else B1
            x1 = X[i + 1] if i + 1 < len(T) else X[i]
            slope = (x1 - X[i]) / (t1 - t0) if t1 > t0 else 0
            terms.append(f"gte(t\\,{t0:.2f})*lt(t\\,{t1:.2f})*({X[i]:.1f}+{slope:.2f}*(t-{t0:.2f}))")
    if not terms:
        return str(max(0, (W - cw) // 2)), len(pts)

    def bal(t):
        if len(t) == 1:
            return t[0]
        m = len(t) // 2
        return "(" + bal(t[:m]) + ")+(" + bal(t[m:]) + ")"
    return bal(terms), len(pts)


def face_expr(segs, cut, dur, cw, W, face_txt, yunet, log=print):
    if not os.path.exists(face_txt):
        out = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "facetrack.py"),
                              cut, "0", str(dur), "0.2", yunet], capture_output=True, text=True)
        if out.returncode != 0:
            log("    facetrack failed, using centre crop: " + out.stderr[-300:])
        with open(face_txt, "w") as f:
            f.write(out.stdout)
    pts = []
    with open(face_txt) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5 and p[1] != "None" and float(p[4]) >= 0.7:
                pts.append((float(p[0]), float(p[1])))
    return smooth_track_expr(pts, segs, dur, cw, W, smooth_alpha=0.4)


def even(x):
    return int(round(x / 2.0) * 2)


def split_geometry(cam, game, W, H, hook_h, game_center_x=None):
    """Return (cam crop, cam_h, game crop, game_y, game_h) with sane limits."""
    cx, cy, cw, ch = [int(v) for v in cam]
    cam_h = even(OUT_W * ch / cw)
    max_cam, min_cam = 860, 420
    if cam_h > max_cam:  # facecam too tall for the top band: trim its height (keep centre)
        nch = even(cw * max_cam / OUT_W); cy += (ch - nch) // 2; ch = nch; cam_h = max_cam
    elif cam_h < min_cam:  # very wide facecam strip: trim width
        ncw = even(ch * OUT_W / min_cam); cx += (cw - ncw) // 2; cw = ncw; cam_h = min_cam
    cx = max(0, min(cx, W - cw)); cy = max(0, min(cy, H - ch))
    game_y = hook_h + cam_h; game_h = OUT_H - game_y
    if game:
        gx, gy, gw, gh = [int(v) for v in game]
    else:
        aspect = OUT_W / game_h
        gh = H; gw = even(gh * aspect)
        if gw > W: gw = W; gh = even(W / aspect)
        centre = game_center_x if game_center_x else W / 2
        gx = int(centre - gw / 2); gy = (H - gh) // 2
    gw = min(gw, W); gh = min(gh, H)
    gx = max(0, min(gx, W - gw)); gy = max(0, min(gy, H - gh))
    # Streamers stack chat/alerts in the same column as the webcam overlay. If the cam hugs the left or
    # right edge, slide the gameplay crop out of that column so chat never lands in the gameplay half.
    if game is None:
        if cx < W * 0.12 and cx + cw + gw <= W:
            gx = max(gx, cx + cw)
        elif cx + cw > W * 0.88 and cx - gw >= 0:
            gx = min(gx, cx - gw)
    return (cx, cy, cw, ch), cam_h, (gx, gy, gw, gh), game_y, game_h


def encoder_args(rcfg):
    if rcfg.get("encoder") == "videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-profile:v", "high", "-b:v", "12M", "-maxrate", "16M", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", str(rcfg.get("crf", 20))]


def transcribe_words(cut, wdir, n, wcfg, namefix, log=print):
    wav = f"{wdir}/{n}.wav"; wj = f"{wdir}/{n}.words.json"
    if os.path.exists(wj):
        with open(wj) as f:
            return json.load(f)
    if not os.path.exists(wav):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", cut, "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
    log(f"    transcribing {n}...")
    ws, backend = whisper_backend.transcribe(wav, wcfg, log=log)
    log(f"    whisper backend: {backend}, {len(ws)} words")
    words = [{"s": round(x["start"], 3), "e": round(x["end"], 3), "raw": x["word"].strip(),
              "w": fixword(x["word"].strip(), namefix).upper()} for x in ws]
    with open(wj, "w") as f:
        json.dump(words, f, indent=1)
    return words


def render_clip(c, sec_dir, wdir, out_dir, cfg, fonts_dir, yunet, log=print, force=False):
    """Render one clip. Returns dict with output path and measured values."""
    n = c["n"]; rcfg = cfg.get("render", {})
    os.makedirs(wdir, exist_ok=True); os.makedirs(out_dir, exist_ok=True)
    topic_cfg = cfg.get("topic") or {}
    namefix = topic_cfg["name_fixes"] if topic_cfg.get("name_fixes") is not None else DEFAULT_NAMEFIX
    font = cfg.get("font_name", "Anton")
    hook_h = rcfg.get("hook_bar_h", 118)
    src = c["src"] if os.path.isabs(c["src"]) else os.path.join(sec_dir, c["src"])
    cut = f"{wdir}/{n}.cut.mkv"; ass = f"{wdir}/{n}.ass"
    sig = f"{wdir}/{n}.segs.json"
    jc_on = bool(rcfg.get("jump_cut_silence", True))
    s_min = float(rcfg.get("silence_min_s", 0.65))
    s_db = int(rcfg.get("silence_db", -32))
    want = json.dumps([c["src"], c["segs"], jc_on, s_min, s_db])
    if os.path.exists(cut):
        sig_val = None
        if os.path.exists(sig):
            with open(sig) as f:
                sig_val = f.read()
        if sig_val != want:
            # the cut points changed (re-trim): drop every cached file derived from the old cut
            for ext in (".cut.mkv", ".wav", ".words.json", ".ass", ".face.txt", ".smart.json"):
                if os.path.exists(f"{wdir}/{n}{ext}"):
                    os.remove(f"{wdir}/{n}{ext}")
    if not os.path.exists(cut):
        log(f"    cutting {n}"); make_cut(src, c["segs"], cut)
        vd0, ad0, ok0 = av_check(cut)
        if jc_on and ok0 and min(vd0, ad0) >= 14.0:
            try:
                signals.tighten_silence(cut, min_silence_s=s_min, noise_db=s_db, log=log)
            except Exception as ex:
                log(f"    jump-cut silence skipped: {ex}")
        with open(sig, "w") as f:
            f.write(want)
    vd, ad, ok = av_check(cut)
    log(f"    {n} cut video={vd:.3f} audio={ad:.3f} diff={abs(vd - ad):.3f}")
    if not ok:
        raise RuntimeError(f"A/V length mismatch in {n} (video {vd:.2f}s, audio {ad:.2f}s)")
    dur = round(min(vd, ad), 3)
    W, H = probe_wh(cut)
    words = transcribe_words(cut, wdir, n, cfg.get("whisper", {}), namefix, log)
    energy = {}
    wav_path = f"{wdir}/{n}.wav"
    if os.path.exists(wav_path):
        try:
            energy = signals.clip_word_energy(wav_path, words)
        except Exception:
            energy = {}

    if c.get("layout") == "split" and c.get("cam"):
        (cx, cy, cw, ch), cam_h, (gx, gy, gw, gh), game_y, game_h = split_geometry(
            c["cam"], c.get("game"), W, H, hook_h, c.get("game_center_x"))
        cap_y = c.get("cap_y", game_y + int(game_h * 0.55))
        build_ass(words, dur, c["hook"], ass, cap_y, hook_y=58 if hook_h else 150, font=font, hook_s=rcfg.get("hook_seconds", 3.0))
        sharpen = ",unsharp=5:5:0.8:5:5:0.0" if rcfg.get("sharpen_small_cam", True) and cw < 640 else ""
        use_punch = (
            rcfg.get("punch_in", True)
            and energy
            and energy.get("peak_db", -120) >= energy.get("median_db", -20) + 5.0
            and cw >= 160
            and ch >= 120
        )
        if use_punch:
            zw = even(cw / 1.18); zh = even(ch / 1.18)
            zx = max(0, min(W - zw, cx + (cw - zw) // 2))
            zy = max(0, min(H - zh, cy + (ch - zh) // 2))
            pk_s = max(0.5, float(energy["peak_start"]))
            pk_e = min(dur, float(energy["peak_end"]))
            cam_chain = (
                f"[cam]split=2[cam1][cam2];"
                f"[cam1]crop={cw}:{ch}:{cx}:{cy},scale=1080:{cam_h}:flags=lanczos{sharpen},setsar=1[cam_a];"
                f"[cam2]crop={zw}:{zh}:{zx}:{zy},scale=1080:{cam_h}:flags=lanczos{sharpen},setsar=1[cam_b];"
                f"[cam_a][cam_b]overlay=0:0:enable='between(t,{pk_s:.2f},{pk_e:.2f})'[camf];"
            )
        else:
            cam_chain = f"[cam]crop={cw}:{ch}:{cx}:{cy},scale=1080:{cam_h}:flags=lanczos{sharpen},setsar=1[camf];"
        vf = (f"[0:v]split=2[cam][game];"
              f"{cam_chain}"
              f"[game]crop={gw}:{gh}:{gx}:{gy},scale=1080:{game_h}:flags=lanczos,setsar=1[gamef];"
              f"[camf]pad=1080:1920:0:{hook_h}:black[padded];"
              f"[padded][gamef]overlay=0:{game_y},ass={n}.ass:fontsdir={fesc(fonts_dir)},format=yuv420p[v]")
        used = {"layout": "split", "cam": [cx, cy, cw, ch], "game": [gx, gy, gw, gh]}
    elif c.get("layout") == "avatar" and c.get("cam"):
        # VTuber-style avatar (e.g. TheBurntPeanut): full-height gameplay slice + the avatar enlarged in a corner.
        ax, ay, aw, ah = [int(v) for v in c["cam"]]
        ax = max(0, min(ax, W - aw)); ay = max(0, min(ay, H - ah))
        gw = min(W, even(H * 9 / 16)); centre = c.get("game_center_x") or W / 2
        gx = int(max(0, min(centre - gw / 2, W - gw)))
        if gx < ax + aw and gx + gw > ax:  # keep the avatar out of the background slice
            gx = ax + aw if ax + aw + gw <= W else max(0, ax - gw)
        tw = rcfg.get("avatar_w", 420); th = even(tw * ah / aw)
        if th > 700: th = 700; tw = even(th * aw / ah)
        bd = 6; py = OUT_H - th - 2 * bd - 90; px = 36
        cap_y = c.get("cap_y", min(1440, py - 110))
        build_ass(words, dur, c["hook"], ass, cap_y, hook_y=c.get("hook_y", 150), font=font, hook_s=rcfg.get("hook_seconds", 3.0))
        vf = (f"[0:v]split=2[g][a];"
              f"[g]crop={gw}:{H}:{gx}:0,scale=1080:1920:flags=lanczos,setsar=1[bg];"
              f"[a]crop={aw}:{ah}:{ax}:{ay},scale={tw}:{th}:flags=lanczos,pad={tw + 2 * bd}:{th + 2 * bd}:{bd}:{bd}:white,setsar=1[av];"
              f"[bg][av]overlay={px}:{py},ass={n}.ass:fontsdir={fesc(fonts_dir)},format=yuv420p[v]")
        used = {"layout": "avatar", "cam": [ax, ay, aw, ah], "game": [gx, 0, gw, H]}
    elif c.get("layout") == "blur":
        # Whole horizontal frame at 1080 wide, centred on a 1080x1920 canvas; background = the same video scaled to fill,
        # heavily blurred and slightly darkened. Hook sits above the video, captions below it.
        fw = OUT_W; fh = even(OUT_W * H / W); fx = 0
        if fh > OUT_H:  # portrait/tall source: fit by height instead
            fh = OUT_H; fw = even(OUT_H * W / H); fx = even((OUT_W - fw) / 2)
        top = even((OUT_H - fh) / 2)
        cap_y = c.get("cap_y", min(1700, top + fh + 170))
        hook_y = c.get("hook_y", max(60, top - 130))
        build_ass(words, dur, c["hook"], ass, cap_y, hook_y=hook_y, font=font, hook_s=rcfg.get("hook_seconds", 3.0))
        sigma = rcfg.get("blur_sigma", 12); dim = rcfg.get("blur_dim", -0.12)
        vf = (f"[0:v]split=2[bgsrc][fg];"
              f"[bgsrc]scale=270:480:force_original_aspect_ratio=increase:flags=bilinear,crop=270:480,gblur=sigma={sigma}:steps=2,"
              f"scale=1080:1920:flags=bicubic,eq=brightness={dim}:saturation=1.1,setsar=1[bg];"
              f"[fg]scale={fw}:{fh}:flags=lanczos,setsar=1[fgs];"
              f"[bg][fgs]overlay={fx}:{top},ass={n}.ass:fontsdir={fesc(fonts_dir)},format=yuv420p[v]")
        used = {"layout": "blur", "video": [fx, top, fw, fh]}
    elif c.get("layout") == "smart":
        cw = min(W, even(H * 9 / 16))
        smart_json = f"{wdir}/{n}.smart.json"
        if os.path.exists(smart_json):
            with open(smart_json) as f:
                pts = json.load(f)
        else:
            pts, _, _ = signals.smart_track_points(cut, dur, yunet, step=0.25)
            with open(smart_json, "w") as f:
                json.dump(pts, f)
        xexpr, npts = smooth_track_expr(pts, c["segs"], dur, cw, W, smooth_alpha=0.25)
        cap_y = c.get("cap_y", 1440)
        build_ass(words, dur, c["hook"], ass, cap_y, hook_y=c.get("hook_y", 150), font=font, hook_s=rcfg.get("hook_seconds", 3.0))
        vf = (f"[0:v]crop={cw}:{H}:'{xexpr}':0,scale=1080:1920:flags=lanczos,setsar=1,"
              f"ass={n}.ass:fontsdir={fesc(fonts_dir)},format=yuv420p[v]")
        used = {"layout": "smart", "smart_points": npts}
    else:
        cw = min(W, even(H * 9 / 16))
        if c.get("layout") == "crop":  # plain static centre crop, no face tracking
            xexpr, nface = str((W - cw) // 2), 0
        else:
            xexpr, nface = face_expr(c["segs"], cut, dur, cw, W, f"{wdir}/{n}.face.txt", yunet, log)
        cap_y = c.get("cap_y", 1440)
        build_ass(words, dur, c["hook"], ass, cap_y, hook_y=c.get("hook_y", 150), font=font, hook_s=rcfg.get("hook_seconds", 3.0))
        vf = (f"[0:v]crop={cw}:{H}:'{xexpr}':0,scale=1080:1920:flags=lanczos,setsar=1,"
              f"ass={n}.ass:fontsdir={fesc(fonts_dir)},format=yuv420p[v]")
        used = {"layout": "crop" if c.get("layout") == "crop" else "face", "face_points": nface}
    out = os.path.join(out_dir, f"{c['title']}.mp4")
    if os.path.exists(out) and not force:
        log(f"    exists, skipping render: {out}")
        return {"out": out, "dur": dur, **used}
    log(f"    rendering {n} '{c['title']}' {dur}s layout={used['layout']}")
    if rcfg.get("audio_polish", True):
        afilter = ";[0:a]aresample=48000,acompressor=threshold=-18dB:ratio=3:attack=5:release=80:makeup=2,loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
    else:
        afilter = ";[0:a]aresample=48000[aout]"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", cut, "-filter_complex", vf + afilter,
                        "-map", "[v]", "-map", "[aout]", "-t", str(dur)] + encoder_args(rcfg) +
                       ["-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", out],
                       capture_output=True, text=True, cwd=wdir)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {n}: {r.stderr[-2000:]}")
    return {"out": out, "dur": dur, **used}
