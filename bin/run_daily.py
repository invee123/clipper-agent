#!/usr/bin/env python3
"""Daily stream-clip pipeline (Mac / llama-swap + llama.cpp edition).

  run_daily.py check                 environment check (ffmpeg, fonts, YuNet, llama-swap, model)
  run_daily.py all                   run every stage. Resumes an unfinished run only with --run ID,
                                     or when this request matches that run's vod and options;
                                     a different --vod starts a new run id (see PIPELINE.md)
  run_daily.py <stage>               run one stage on the current run
        stages: find_vod fetch pick download layout render qa deliver upload
  run_daily.py upload_queue          upload the next daily batch from the persistent queue
  run_daily.py queue_status          show YouTube upload queue, PT quota, and batch plan
  run_daily.py enqueue [--run ID]    add a finished run's clips to the upload queue
  run_daily.py yt_auth               authorize YouTube Shorts upload via OAuth 2.0
  run_daily.py yt_status             check YouTube OAuth connection & channel status
  run_daily.py status                print the current run's state as JSON
  run_daily.py render_example FILE   render a hand-made clips.json (render-only smoke test)

Options: --run RUN_ID (resume that id exactly; a different --vod is not applied),
         --new (start a fresh same-day run instead of resuming),
         --mock-llm (no llama-swap: stub replies, for testing), --clips N (fixed count), --clips-per-hour [N] (floor(VOD hours) * N, default 2),
         --manual (on-demand run, saves to "<date> - MANUAL"), --streamer NAME|@handle|URL, --topic NAME|any (optional; otherwise inferred from the video), --keywords a,b, --vod VIDEO_ID (force a source video), --creator kai|peanut (force creator), --force (redo stage),
         --layout auto|face|blur|crop (vertical layout; auto = split/avatar for cam overlays, face for streams with a face cam, blur otherwise),
         --upload / --no-upload, --privacy private|unlisted|public, --schedule-hours N, --max-uploads N, --queue-order round_robin|fifo, --upload-dry-run

The LLM is only used for judgment calls (moment picking, titles, facecam box, QA) and must answer
in strict JSON; everything else is deterministic code. Final stdout line: RESULT {json}.
"""
import argparse, datetime as dt, difflib, glob, json, math, os, re, shutil, subprocess, sys, time, traceback

BIN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BIN)
import llm as llmmod           # noqa: E402
import ytdlp_util as ytu       # noqa: E402
import render as R             # noqa: E402
import signals                 # noqa: E402
import thumbnails as TH          # noqa: E402
import youtube_queue as YQ     # noqa: E402
import youtube_upload as YT    # noqa: E402

ROOT = os.path.dirname(BIN)
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
for p in ("/opt/homebrew/bin", "/usr/local/bin"):
    if os.path.isdir(p) and p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = p + ":" + os.environ.get("PATH", "")

STAGES = ["find_vod", "fetch", "pick", "download", "layout", "render", "qa", "thumbnail", "deliver", "upload"]
FORBIDDEN = r'[/\\:*?"<>|]'


# ----------------------------------------------------------------------------- basics
DEFAULT_MUSIC = ("Reject any moment where licensed music, in-game radio, streamer music, intros, outros or DJ segments "
                 "are audible (Content ID risk).")
FILLER_TAGS = {"shorts", "fyp", "viral", "funny", "streamer", "gaming", "clips", "foryou", "subscribe", "video",
               "youtube", "tiktok", "reels", "live", "stream", "livestream"}
TITLE_STOP = {
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "by", "from", "at", "is", "it", "this",
    "that", "official", "stream", "live", "livestream", "vod", "full", "video", "clip", "clips", "test", "part",
    "episode", "ep", "highlights", "ft", "feat", "vs", "watch", "new", "hour", "hours", "day",
    "durability", "review", "reaction", "gameplay", "walkthrough", "unboxing", "trailer",
    "compilation", "season", "chapter", "update", "impressions", "first",
}


def open_topic():
    """Placeholder used until --topic is given or the topic is inferred from the fetched video. No title filter."""
    return {"name": "video", "any": True, "pending": True, "keywords": [], "exclude_keywords": [],
            "search_queries": [], "required_hashtags": ["#shorts"], "suggested_hashtags": [],
            "music_notes": DEFAULT_MUSIC, "name_fixes": {"^shaq$": "chat", "^chad$": "chat"},
            "banned_hashtags": []}


def X(p):
    return os.path.abspath(os.path.expanduser(p))


_CHANNEL_CONFIG_RE = re.compile(r"^config\.[A-Za-z0-9_-]+\.json$")


def default_config_path(root=ROOT):
    """Return the first channel config.<name>.json in root, falling back to config.json."""
    try:
        names = sorted(
            (
                fn for fn in os.listdir(root)
                if _CHANNEL_CONFIG_RE.match(fn) and os.path.isfile(os.path.join(root, fn))
            ),
            key=lambda fn: fn.lower(),
        )
    except OSError:
        names = []
    if names:
        return os.path.abspath(os.path.join(root, names[0]))
    return os.path.join(root, "config.json")


def load_cfg(path):
    with open(path) as f:
        cfg = json.load(f)
    cfg["work_root"] = X(cfg.get("work_root") or os.path.dirname(os.path.abspath(path)))
    fd = X(cfg.get("ffmpeg_dir") or "/opt/homebrew/opt/ffmpeg-full/bin")
    if os.path.isdir(fd) and not os.environ.get("PATH", "").startswith(fd):
        os.environ["PATH"] = fd + ":" + os.environ.get("PATH", "")
    cfg["output_root"] = X(cfg.get("output_root") or "~/Documents/Clips")
    # No silent default topic: a null/missing config topic means "infer from the video".
    if not cfg.get("topic"):
        cfg["topic"] = open_topic()
    return cfg


def _slug(t):
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower()) or "custom"


def make_streamer(spec, cfg):
    """--streamer: a configured key/name, an @handle, a YouTube channel URL, or a plain name."""
    sp = spec.strip()
    hand = lambda u: (re.search(r"/@([^/?#]+)", u) or re.search(r"^@(.+)$", u))
    want = {sp.lower(), _slug(sp)}
    if hand(sp): want.add(hand(sp).group(1).lower())
    for c in cfg["creators"]:
        names = {c["key"].lower(), c["name"].lower(), _slug(c["name"]), _slug(c.get("search_name", ""))}
        names |= {hand(ch).group(1).lower() for ch in c.get("channels", []) if hand(ch)}
        if want & names:
            return c
    for c in cfg["creators"]:
        if sp.lower() in (c["key"].lower(), c["name"].lower(), c.get("search_name", "").lower()) or \
                any(sp.lower().rstrip("/") == ch.lower().rstrip("/") for ch in c.get("channels", [])):
            return c
    if re.match(r"https?://", sp):
        url = sp.rstrip("/"); url = re.sub(r"/(streams|videos|featured|live)$", "", url)
        m = re.search(r"/@([^/?#]+)", url); name = m.group(1) if m else url.rsplit("/", 1)[-1]
        chans = [url]
    elif sp.startswith("@"):
        name = sp[1:]; chans = [f"https://www.youtube.com/{sp}"]
    else:
        name = sp; chans = [f"https://www.youtube.com/@{_slug(sp)}"]  # best guess; YouTube search is the backup
    return {"key": _slug(name), "name": name, "channels": chans, "search_name": name, "facecam": "real", "adhoc": True}


ROMAN = {"1": "i", "2": "ii", "3": "iii", "4": "iv", "5": "v", "6": "vi", "7": "vii", "8": "viii", "9": "ix", "10": "x"}


def topic_variants(low):
    """'gta6' / 'gta 6' / 'gta vi' / 'gtavi' all from one spelling, so titles match however they're written."""
    base = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", low)  # gta6 -> gta 6
    out = {low, base, base.replace(" ", "")}
    toks = base.split()
    if toks and toks[-1] in ROMAN:
        r = " ".join(toks[:-1] + [ROMAN[toks[-1]]]); out |= {r, r.replace(" ", "")}
    elif toks and toks[-1] in ROMAN.values() and len(toks) > 1:
        n = {v: k for k, v in ROMAN.items()}[toks[-1]]; a = " ".join(toks[:-1] + [n]); out |= {a, a.replace(" ", "")}
    return sorted(x for x in out if x)


def make_topic(spec, cfg, keywords=None):
    """--topic: the configured topic (by name), a preset in topic_presets, 'any', or a free-text topic."""
    sp = " ".join(spec.split()); low = sp.lower()
    def matches(topic):  # slug/keyword match so "gta6" and "gta vi" hit the same preset
        return _slug(sp) in {_slug(topic["name"])} | {_slug(k) for k in topic.get("keywords", [])}
    presets = []
    t0 = cfg.get("topic")
    if isinstance(t0, dict) and t0.get("name") and not t0.get("pending") and not t0.get("inferred"):
        presets.append(t0)
    presets.extend(cfg.get("topic_presets", {}).values())
    hit = next((tp for tp in presets if matches(tp)), None)
    if hit:
        t = dict(hit)
    else:
        tag = "#" + _slug(sp)
        anyt = low in ("any", "anything", "all", "none")
        t = {"name": "stream" if anyt else sp, "any": anyt,
             "keywords": [] if anyt else topic_variants(low),
             "exclude_keywords": [],
             "search_queries": ["full stream", "live stream VOD"] if anyt else [f"{sp} stream", f"{sp} full stream VOD"],
             "required_hashtags": ["#shorts"] if anyt else ["#shorts", tag],
             "suggested_hashtags": ["#gaming", "#streamer", "#funny", "#fyp", "#viral", "#clips"],
             "music_notes": DEFAULT_MUSIC,
             "name_fixes": {"^shaq$": "chat", "^chad$": "chat"},
             "banned_hashtags": ["nintendo", "xbox", "playstation", "ps5", "ps4", "pc"]}
    if keywords:
        t["keywords"] = [k.strip().lower() for k in keywords.split(",") if k.strip()]; t["any"] = False
    return t


def apply_overrides(ctx):
    """Manual streamer/topic choices are saved in run.json so a resumed run keeps them."""
    a, ov = ctx.args, ctx.run.setdefault("overrides", {})
    for k in ("streamer", "topic", "keywords"):
        v = getattr(a, k, None)
        if v:
            ov[k] = v
    if getattr(a, "layout", None):
        ov["layout"] = a.layout
    if getattr(a, "thumb_mode", None):
        ov["thumb_mode"] = a.thumb_mode
    if getattr(a, "any_length", False):
        ov["min_vod_s"] = 0
    elif getattr(a, "min_minutes", None) is not None:
        ov["min_vod_s"] = int(a.min_minutes * 60)
    if getattr(a, "max_age_days", None) is not None:
        ov["max_vod_age_days"] = int(a.max_age_days)
    if "min_vod_s" in ov:
        ctx.cfg["min_vod_s"] = ov["min_vod_s"]
        ctx.log(f"minimum VOD length override: {ov['min_vod_s'] // 60} min")
    if "max_vod_age_days" in ov:
        ctx.cfg["max_vod_age_days"] = ov["max_vod_age_days"]
        ctx.log(f"maximum VOD age override: {ov['max_vod_age_days']} days")
    if ov.get("thumb_mode"):
        ctx.cfg.setdefault("thumbnail", {})["mode"] = ov["thumb_mode"]
        ctx.log(f"thumbnail mode override: {ov['thumb_mode']}")
    if ov.get("topic") or ov.get("keywords"):
        spec = ov.get("topic") or (ov.get("keywords") or "custom").split(",")[0].strip()
        ctx.cfg["topic"] = make_topic(spec, ctx.cfg, ov.get("keywords"))
        ctx.log(f"topic override: {ctx.cfg['topic']['name']} (keywords: {ctx.cfg['topic'].get('keywords') or 'any'})")
    if ov.get("streamer"):
        c = make_streamer(ov["streamer"], ctx.cfg)
        if c.get("adhoc"):
            ctx.cfg["creators"] = ctx.cfg["creators"] + [c]
        a.creator = c["key"]; ctx.cfg["fallback_streamers"] = []  # asked for this streamer specifically
        ctx.log(f"streamer override: {c['name']} {c.get('channels')}")
    if not ov:
        ctx.run.pop("overrides", None)
    ctx.save()


class Ctx:
    def __init__(self, cfg, args):
        self.cfg = cfg; self.args = args
        self.root = cfg["work_root"]
        readonly = getattr(args, "cmd", None) in (
            "check", "status", "yt_auth", "yt_status", "queue_status", "upload_queue", "enqueue", "thumbnail_queue"
        )
        if not readonly:
            for d in ("state", "logs", "work", "models"):
                os.makedirs(f"{self.root}/{d}", exist_ok=True)
        self.used_path = f"{self.root}/state/used_videos.txt"
        self.layouts_path = f"{self.root}/state/layouts.json"
        self.yunet = f"{self.root}/models/face_detection_yunet_2023mar.onnx"
        if not os.path.exists(self.yunet) and os.path.exists(f"{ROOT}/models/face_detection_yunet_2023mar.onnx"):
            self.yunet = f"{ROOT}/models/face_detection_yunet_2023mar.onnx"
        self.run_mode = "new"
        self.run_skip_note = None
        self.locked_vod = False
        self._ignored_vod = None
        self.run_id = self.pick_run_id()
        self.wdir = f"{self.root}/work/{self.run_id}"
        if not readonly:
            os.makedirs(self.wdir, exist_ok=True)
        self.run_path = f"{self.wdir}/run.json"
        if os.path.exists(self.run_path):
            with open(self.run_path) as f:
                self.run = json.load(f)
        else:
            self.run = {"run_id": self.run_id, "date": self.run_id[:10], "stages": {}, "issues": [], "flags": []}
        if not readonly and self.run_mode == "new":
            sig = request_signature(args)
            self.run["request"] = sig
            if sig.get("manual"):
                self.run["manual"] = True
            self.save()
        elif not readonly and self.run_mode == "resumed" and getattr(args, "run", None):
            saved_vod = saved_signature(self.run).get("vod") or ""
            asked = extract_vod_id(args.vod) if getattr(args, "vod", None) else ""
            if saved_vod and asked and saved_vod != asked:
                self.locked_vod = True
                self._ignored_vod = (saved_vod, asked)
                args.vod = None
        self.logf = None if readonly else open(f"{self.root}/logs/{self.run_id}.log", "a")
        if getattr(args, "manual", False) and not self.run.get("manual"):
            self.run["manual"] = True
        self.llm = llmmod.LLM(cfg["llm"], mock=getattr(args, "mock_llm", False), log=self.log)
        if not readonly:
            self.log(format_run_banner(self.run_id, banner_vod(args, self.run, self.run_mode), self.run_mode))
            if self.run_skip_note:
                self.log(self.run_skip_note)
            if self.run_mode == "resumed":
                self.log(format_saved_options(self.run))
            if self._ignored_vod:
                saved_vod, asked = self._ignored_vod
                self.log(f"resume keeps saved vod {saved_vod}; ignoring --vod {asked} (omit --run to start a new run)")
            saved_clips = (self.run.get("request") or {}).get("clips")
            if self.run_mode == "resumed" and getattr(args, "clips", None) and saved_clips and int(args.clips) != int(saved_clips):
                self.log(f"CLI --clips {args.clips} overrides saved clips {saved_clips} for stages that are not done yet")

    @property
    def n_clips(self):
        """Clip count. --clips N wins; a resumed run keeps its saved count when --clips is omitted.
        Otherwise per-hour mode = floor(VOD hours) * clips_per_hour."""
        a, cfg = self.args, self.cfg
        saved = (self.run or {}).get("request") or {}
        resumed = getattr(self, "run_mode", None) == "resumed"
        if a.clips:
            return int(a.clips)
        if resumed and saved.get("clips"):
            return int(saved["clips"])
        if a.clips_per_hour is not None:
            rate = a.clips_per_hour
        elif resumed and saved.get("clips_per_hour") is not None:
            rate = int(saved["clips_per_hour"])
        elif cfg.get("clip_count_mode", "per_hour") == "per_hour":
            rate = cfg.get("clips_per_hour", 2)
        else:
            rate = None
        if rate is None:
            return cfg.get("clips_per_day", 10)
        dur = ((self.run or {}).get("vod") or {}).get("duration")
        if not dur:
            return cfg.get("clips_per_day", 10)
        n = int(dur // 3600) * rate
        return max(cfg.get("min_clips", 2), min(n, cfg.get("max_clips", 40)))

    def log(self, *a):
        msg = " ".join(str(x) for x in a)
        line = f"{dt.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        if self.logf:
            try:
                self.logf.write(line + "\n"); self.logf.flush()
            except Exception:
                pass

    def save(self):
        tmp = self.run_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.run, f, indent=1)
        os.replace(tmp, self.run_path)

    def issue(self, text):
        self.log("ISSUE:", text)
        if text not in self.run["issues"]:
            self.run["issues"].append(text)
        self.save()

    def pick_run_id(self):
        rid, mode, note = resolve_run_id(self.root, self.args, today=getattr(self.args, "today", None))
        self.run_mode = mode
        self.run_skip_note = note
        return rid


# ----------------------------------------------------------------------------- small helpers
def hms(sec):
    sec = int(round(sec)); return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def parse_t(v):
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)", s)
    if not m:
        raise ValueError(f"bad time {v!r}")
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _kw_hit(words, t):
    return any(re.search(r"(?<![a-z0-9])" + re.escape(k.lower()) + r"(?![a-z0-9])", t) for k in words)


def on_topic(text, cfg):
    """Whole-word keyword match ("gta vi" must not match "GTA VICE CITY"), minus exclude_keywords.
    No filter when the topic is pending (not yet inferred), --topic any, or has no keywords."""
    tp = cfg.get("topic") or {}
    t = re.sub(r"\s+", " ", (text or "").lower())
    if tp.get("any") or tp.get("pending") or not tp.get("keywords"):
        return True
    if _kw_hit(tp.get("exclude_keywords", []), t):
        return False
    return _kw_hit(tp["keywords"], t)


def vod_info(ctx):
    """The yt-dlp info.json of this run's video (comments dropped), cached on ctx."""
    if getattr(ctx, "_vod_info", None) is None:
        try:
            with open(ctx.run["fetch"]["info"]) as f:
                ctx._vod_info = json.load(f)
            ctx._vod_info.pop("comments", None)
        except Exception:
            ctx._vod_info = {}
    return ctx._vod_info


def is_stream(ctx):
    """True when the source video was a livestream / VOD (yt-dlp live_status), False for a regular upload."""
    i = vod_info(ctx)
    return bool(i.get("was_live")) or i.get("live_status") in ("was_live", "is_live", "post_live")


def explicit_topic(ctx):
    """True when the user passed --topic/--keywords (saved on the run). An old auto-switch to 'any' does not count."""
    a, ov = ctx.args, ctx.run.get("overrides") or {}
    if ov.get("topic_auto"):
        return False
    return bool(ov.get("topic") or ov.get("keywords") or a.topic or a.keywords)


def topic_evidence(ctx):
    """Title, description, tags, channel and a short transcript excerpt for topic inference (no comments)."""
    v = ctx.run.get("vod") or {}; info = vod_info(ctx)
    excerpt = ""
    try:
        lines = transcript_lines(ctx.run["fetch"]["json3"])
        excerpt = " ".join(x[1] for x in lines[:80])[:4000]
    except Exception:
        pass
    return {"title": v.get("title") or info.get("title") or "",
            "channel": v.get("channel") or info.get("channel") or "",
            "description": (info.get("description") or "")[:1500],
            "tags": list(info.get("tags") or []),
            "transcript": excerpt}


def _clean_hashtag(raw, seen):
    tg = "#" + re.sub(r"[^\w]", "", str(raw or "").lstrip("#"))
    if len(tg) <= 2 or tg.lower().lstrip("#") in FILLER_TAGS or tg.lower() in seen:
        return None
    seen.add(tg.lower())
    return tg


def topic_from_inference(name, keywords, hashtags, music=None, source="heuristic"):
    """Build a topic dict from an inferred (or heuristic) name / keyword / hashtag set."""
    name = re.sub(r"\s+", " ", str(name or "")).strip() or "video"
    kws = []
    for k in list(keywords or []) + [name]:
        k = str(k).strip().lower()
        if k:
            kws.extend(topic_variants(k))
    kws = list(dict.fromkeys(kws))
    seen, req, sug = set(), ["#shorts"], []
    first = _clean_hashtag(name.replace(" ", ""), seen) or _clean_hashtag((name.split() or ["video"])[0], seen)
    if first:
        req.append(first)
    for h in hashtags or []:
        tg = _clean_hashtag(h, seen)
        if tg:
            sug.append(tg)
        if len(sug) >= 8:
            break
    return {"name": name, "any": False, "pending": False, "inferred": True, "source": source,
            "keywords": kws, "exclude_keywords": [],
            "search_queries": [f"{name} stream", f"{name} full stream VOD"],
            "required_hashtags": req, "suggested_hashtags": sug,
            "music_notes": music or DEFAULT_MUSIC,
            "name_fixes": {"^shaq$": "chat", "^chad$": "chat"},
            "banned_hashtags": []}


def heuristic_topic(ev):
    """Deterministic topic from title + YouTube tags (no model). Used as the mock path and as a fallback."""
    tags = [t.strip() for t in (ev.get("tags") or []) if str(t).strip()]
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'&-]*", ev.get("title") or "")
    phrases, cur = [], []
    for w in words + [None]:
        if w and not w.isdigit() and w.lower() not in TITLE_STOP:
            cur.append(w)
        elif cur:
            phrases.append(cur); cur = []
    name = " ".join(max(phrases, key=len) if phrases else words[:4]) or (tags[0] if tags else "video")
    kws = list(topic_variants(name.lower()))
    for t in tags[:8]:
        kws.extend(topic_variants(t.lower()))
    hashtags = []
    for part in name.split():
        hashtags.append(part)
    hashtags.append(name.replace(" ", ""))
    hashtags.extend(tags)
    return topic_from_inference(name, kws, hashtags, source="heuristic")


INFER_SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string"}, "keywords": {"type": "array", "items": {"type": "string"}},
    "hashtags": {"type": "array", "items": {"type": "string"}}, "music_notes": {"type": "string"}},
    "required": ["name", "keywords", "hashtags"]}


def _validate_infer(obj):
    name = re.sub(r"\s+", " ", str(obj.get("name") or "")).strip()
    if not name or name.lower() in ("any", "none", "n/a", "unknown"):
        raise ValueError('expected {"name": "concrete topic", "keywords": [...], "hashtags": [...]}')
    kws = [str(x).strip() for x in (obj.get("keywords") or []) if str(x).strip()]
    tags = [str(x).strip() for x in (obj.get("hashtags") or []) if str(x).strip()]
    return {"name": name, "keywords": kws, "hashtags": tags, "music_notes": str(obj.get("music_notes") or "")}


def infer_topic(ctx):
    """Set ctx.cfg['topic'] from the fetched video. Prefers a short LLM call; falls back to heuristic_topic()."""
    ev = topic_evidence(ctx)
    fb = heuristic_topic(ev)
    source, got = "heuristic", None
    if not ctx.args.mock_llm:
        prompt = (f"Identify the main subject of this YouTube video (the game, car, sport, show or topic it is actually about).\n"
                  f"Use only the evidence below. Do not invent a game or subject that is not clearly supported "
                  f"(for example do not say GTA 6 unless the title, description, tags or transcript clearly name it).\n\n"
                  f"TITLE: {ev['title']}\nCHANNEL: {ev['channel']}\nTAGS: {', '.join(ev['tags']) or '(none)'}\n"
                  f"DESCRIPTION:\n{ev['description'] or '(none)'}\n\n"
                  f"TRANSCRIPT EXCERPT:\n{ev['transcript'] or '(none)'}\n\n"
                  'Reply with ONLY this JSON: {"name":"short specific topic, Title Case, 1-5 words",'
                  '"keywords":["phrases that would appear in a related video title"],'
                  '"hashtags":["#TopicTag","#Another"],"music_notes":"Content ID notes if licensed music is likely, else a short generic warning."}\n\n'
                  "Hashtag rules: 4-8 tags about THIS topic. Do not include #shorts (it is added later). "
                  "Do not use generic filler like #streamer, #funny, #fyp, #viral, #clips, or #gaming unless the video is clearly a game and #gaming truly fits. "
                  "Prefer concrete names (the car, game, series, event).")
        try:
            got = ctx.llm.chat_json("infer_topic", "You identify the subject of a video. Answer only with JSON.",
                                    prompt, _validate_infer, schema=INFER_SCHEMA, mock_fn=lambda: {
                                        "name": fb["name"], "keywords": fb["keywords"][:6],
                                        "hashtags": fb["suggested_hashtags"] or fb["required_hashtags"][1:],
                                        "music_notes": fb["music_notes"]}, max_tokens=800)
            source = "model"
        except Exception as e:
            ctx.log(f"  topic inference: model failed ({e}); using heuristic from the title/tags")
    if got and source == "model":
        topic = topic_from_inference(got["name"], got["keywords"] or [got["name"]], got["hashtags"],
                                     got.get("music_notes") or None, source="model")
    else:
        topic = fb
    saved = {"name": topic["name"], "keywords": topic["keywords"], "required_hashtags": topic["required_hashtags"],
             "suggested_hashtags": topic["suggested_hashtags"], "music_notes": topic["music_notes"],
             "source": topic["source"]}
    ctx.run["inferred_topic"] = saved
    ctx.cfg["topic"] = topic
    ctx.log(f"  inferred topic: {topic['name']} (via {topic['source']}; hashtags: "
            f"{' '.join(topic['required_hashtags'] + topic['suggested_hashtags'])})")
    ctx.save()
    return topic


def apply_inferred_topic(ctx, saved):
    ctx.cfg["topic"] = topic_from_inference(saved["name"], saved.get("keywords") or [saved["name"]],
                                            list(saved.get("required_hashtags") or [])[1:] + list(saved.get("suggested_hashtags") or []),
                                            saved.get("music_notes"), source=saved.get("source") or "saved")


def ensure_topic(ctx):
    """Resolve the run's topic: an explicit --topic/--keywords is kept exactly; otherwise infer from the fetched video."""
    if explicit_topic(ctx):
        return
    if not ctx.run.get("fetch"):
        ctx.cfg["topic"] = open_topic()
        return
    saved = ctx.run.get("inferred_topic")
    if saved and saved.get("name"):
        apply_inferred_topic(ctx, saved)
        return
    infer_topic(ctx)


def topic_phrase(ctx):
    """'a Koenigsegg Regera video' or, if no topic yet, 'a video' / 'a livestream'."""
    t = ctx.cfg.get("topic") or {}
    kind = "livestream" if ctx.run.get("fetch") and is_stream(ctx) else "video"
    if t.get("pending") or t.get("any") or not t.get("name") or t.get("name") == "video":
        return f"a {kind}"
    return f"a {t['name']} {kind}"


LAYOUT_MODES = ("auto", "smart", "face", "blur", "crop")


def layout_mode(ctx):
    m = (getattr(ctx.args, "layout", None) or (ctx.run.get("overrides") or {}).get("layout") or ctx.cfg.get("layout") or "auto")
    m = str(m).lower()
    if m not in LAYOUT_MODES:
        raise RuntimeError(f"unknown layout '{m}' (use one of {', '.join(LAYOUT_MODES)})")
    return m


def invalidate_render(p):
    """Drop a clip's rendered file + QA + thumbnail result so render/qa/thumbnail/deliver redo it."""
    r = p.pop("render", None)
    if r and r.get("out") and os.path.exists(r["out"]):
        os.remove(r["out"])
    th = p.pop("thumbnail", None)
    if isinstance(th, dict) and th.get("out") and os.path.exists(th["out"]):
        try:
            os.remove(th["out"])
        except OSError:
            pass
    p.pop("qa", None); p.pop("qa_retried", None)


def auto_layout(ctx, lay, faces, W):
    """--layout auto: split/avatar (a cam overlay) stay. A 'face' answer becomes the face-tracking crop only for a
    livestream with a real face cam (a big, confident face detection); anything else uses auto_nonstream_layout (default smart)."""
    if lay.get("layout") != "face":
        return lay
    big = [f for f in faces if f[4] >= 0.7 and f[2] >= 0.08 * W]
    if big and is_stream(ctx):
        return lay
    why = "non-stream video" if big else "no face cam found"
    nonstream = ctx.cfg.get("render", {}).get("auto_nonstream_layout", "smart")
    if nonstream not in LAYOUT_MODES or nonstream == "auto":
        nonstream = "smart"
    return {"layout": nonstream, "cam": None, "game_center_x": lay.get("game_center_x"), "source": f"auto: {why} (model said face)"}


def read_used(ctx):
    rows = []
    if os.path.exists(ctx.used_path):
        with open(ctx.used_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split()
                rows.append({"id": p[0], "kind": p[1] if len(p) > 1 else "", "date": p[2] if len(p) > 2 else ""})
    return rows


def run_cmd(cmd, timeout=None, log=None):
    if log:
        log("  $ " + " ".join(c if len(c) < 120 else c[:117] + "..." for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def ytdlp_base(cfg, client=None):
    return ytu.ytdlp_base(cfg, client=client)


def raise_if_cookies(text, cfg):
    """Raise a COOKIES error when yt-dlp failed because of cookies, permissions, or a bot-check."""
    msg = ytu.classify_ytdlp_error(text, cfg)
    if msg:
        raise RuntimeError(msg)


def clients(cfg):
    return cfg["ytdlp"].get("player_clients") or ["default"]


# ----------------------------------------------------------------------------- stage: find_vod
def creator_order(ctx):
    cfg = ctx.cfg; keys = [c["key"] for c in cfg["creators"]]
    if ctx.args.creator:
        first = ctx.args.creator
        if (ctx.run.get("overrides") or {}).get("streamer"):
            return [first]  # a requested streamer means only that streamer
        return [first] + [k for k in keys if k != first]
    return keys


def flat_list(ctx, url, depth):
    r = run_cmd(ytdlp_base(ctx.cfg) + ["--flat-playlist", "--playlist-end", str(depth), "-J", url], timeout=180, log=ctx.log)
    if r.returncode != 0:
        ctx.log(f"  listing failed for {url}: {r.stderr.strip()[-300:]}")
        raise_if_cookies(r.stderr, ctx.cfg)
        return []
    try:
        return json.loads(r.stdout).get("entries") or []
    except json.JSONDecodeError:
        return []


def full_meta(ctx, vid):
    errs = []
    for cl in clients(ctx.cfg):
        r = run_cmd(ytdlp_base(ctx.cfg, cl) + ["-J", "--skip-download", f"https://www.youtube.com/watch?v={vid}"], timeout=180, log=ctx.log)
        if r.returncode == 0:
            try:
                return json.loads(r.stdout)
            except json.JSONDecodeError:
                pass
        ctx.log(f"  metadata failed ({cl}): {r.stderr.strip()[-200:]}")
        errs.append(r.stderr or "")
    if errs:
        raise_if_cookies("\n".join(errs), ctx.cfg)
    return None


def candidates_for(ctx, creator):
    cfg = ctx.cfg; depth = cfg.get("vod_list_depth", 15)
    seen = set(); out = []
    for ch in creator.get("channels", []):
        for tab in ("/streams", "/videos"):
            for e in flat_list(ctx, ch.rstrip("/") + tab, depth):
                if e.get("id") and e["id"] not in seen:
                    seen.add(e["id"]); out.append(e)
    queries = [] if (cfg.get("topic") or {}).get("pending") else (cfg.get("topic") or {}).get("search_queries") or []
    for q in queries:
        for e in flat_list(ctx, f"ytsearch10:{creator.get('search_name', creator['name'])} {q}", 10):
            chan = (e.get("channel") or e.get("uploader") or "").lower()
            name = creator.get("search_name", creator["name"]).lower().replace(" ", "")
            if e.get("id") and e["id"] not in seen and name in chan.replace(" ", ""):
                seen.add(e["id"]); out.append(e)
    return out


def choose_vod(ctx, entries, used_ids, require_channel=None):
    cfg = ctx.cfg; minlen = cfg.get("min_vod_s", 3600)
    max_age = cfg.get("max_vod_age_days")
    cutoff = (dt.date.today() - dt.timedelta(days=int(max_age))).strftime("%Y%m%d") if max_age is not None else None
    for e in entries:
        vid = e["id"]
        if vid in used_ids or vid in ctx.run.get("rejected", []):
            continue
        if not on_topic(e.get("title"), cfg):
            continue
        if e.get("duration") and e["duration"] < minlen:
            continue
        if e.get("live_status") == "is_live":
            ctx.log(f"  {vid} is live right now, skipping"); continue
        meta = full_meta(ctx, vid)
        if not meta:
            continue
        if meta.get("live_status") in ("is_live", "is_upcoming", "post_live"):
            ctx.log(f"  {vid} status {meta.get('live_status')}, skipping"); continue
        if (meta.get("duration") or 0) < minlen:
            continue
        if cutoff and meta.get("upload_date") and str(meta["upload_date"]) < cutoff:
            ctx.log(f"  {vid} uploaded {meta['upload_date']} (< {cutoff}), too old; skipping"); continue
        if not on_topic(meta.get("title") or "", cfg):
            continue
        return {"id": vid, "title": meta.get("title"), "url": f"https://www.youtube.com/watch?v={vid}",
                "duration": meta.get("duration"), "channel": meta.get("channel"),
                "upload_date": meta.get("upload_date"), "view_count": meta.get("view_count")}
    return None


def extract_vod_id(val):
    s = (val or "").strip()
    m = re.search(r"(?:[?&]v=|youtu\.be/|/(?:live|shorts|embed)/)([A-Za-z0-9_-]{11})", s)
    return m.group(1) if m else s


# Flags that choose a video or change what a run will clip. Auto-resume requires every
# one of these that you passed to agree with the unfinished run. See PIPELINE.md.
SELECTIVE_KEYS = (
    "vod", "streamer", "topic", "keywords", "creator", "clips", "clips_per_hour",
    "layout", "any_length", "min_minutes", "max_age_days",
)
OPTION_LABELS = SELECTIVE_KEYS


def _json_num(v):
    f = float(v)
    return int(f) if f.is_integer() else f


def _norm_token(v):
    return re.sub(r"\s+", " ", str(v).strip()).casefold()


def request_signature(args):
    """Explicit source and option flags on this invocation. Omitted flags are absent."""
    sig = {}
    if getattr(args, "manual", False):
        sig["manual"] = True
    vod = getattr(args, "vod", None)
    if vod:
        sig["vod"] = extract_vod_id(vod)
    for k in ("streamer", "topic", "keywords", "creator", "layout"):
        v = getattr(args, k, None)
        if v:
            sig[k] = str(v).strip()
    clips = getattr(args, "clips", None)
    if clips:
        sig["clips"] = int(clips)
    cph = getattr(args, "clips_per_hour", None)
    if cph is not None:
        sig["clips_per_hour"] = int(cph)
    if getattr(args, "any_length", False):
        sig["any_length"] = True
    mm = getattr(args, "min_minutes", None)
    if mm is not None:
        sig["min_minutes"] = _json_num(mm)
    mad = getattr(args, "max_age_days", None)
    if mad is not None:
        sig["max_age_days"] = int(mad)
    return sig


def signature_is_selective(sig):
    return any(k in (sig or {}) for k in SELECTIVE_KEYS)


def saved_signature(run):
    """Vod and options recorded on a run. Vod falls back to run['vod']['id']; streamer/topic/layout to overrides."""
    run = run or {}
    req = run.get("request") if isinstance(run.get("request"), dict) else {}
    ov = run.get("overrides") if isinstance(run.get("overrides"), dict) else {}
    vod_obj = run.get("vod") if isinstance(run.get("vod"), dict) else {}
    out = {}
    vod = req.get("vod") or vod_obj.get("id") or ""
    if vod:
        out["vod"] = extract_vod_id(str(vod)) or str(vod)
    for k in ("streamer", "topic", "keywords", "creator", "layout"):
        v = req.get(k) or ov.get(k)
        if v:
            out[k] = str(v).strip()
    if req.get("clips") not in (None, ""):
        out["clips"] = int(req["clips"])
    if req.get("clips_per_hour") is not None:
        out["clips_per_hour"] = int(req["clips_per_hour"])
    if "any_length" in req:
        out["any_length"] = bool(req["any_length"])
    elif ov.get("min_vod_s") == 0:
        out["any_length"] = True
    if req.get("min_minutes") is not None:
        out["min_minutes"] = _json_num(req["min_minutes"])
    elif ov.get("min_vod_s") not in (None, 0):
        out["min_minutes"] = _json_num(ov["min_vod_s"] / 60.0)
    if req.get("max_age_days") is not None:
        out["max_age_days"] = int(req["max_age_days"])
    elif ov.get("max_vod_age_days") is not None:
        out["max_age_days"] = int(ov["max_vod_age_days"])
    return out


def _same_value(key, requested, saved):
    if key == "vod":
        return extract_vod_id(str(requested)) == extract_vod_id(str(saved))
    if key in ("clips", "clips_per_hour", "max_age_days"):
        return int(requested) == int(saved)
    if key == "min_minutes":
        return abs(float(requested) - float(saved)) < 1e-6
    if key == "any_length":
        return bool(requested) == bool(saved)
    if key == "streamer":
        return _norm_token(requested).lstrip("@") == _norm_token(saved).lstrip("@")
    return _norm_token(requested) == _norm_token(saved)


def run_matches_request(run, sig):
    """True when every selective flag on sig agrees with the run. A request with none matches any run."""
    if not signature_is_selective(sig):
        return True
    saved = saved_signature(run)
    for k in SELECTIVE_KEYS:
        if k not in sig:
            continue
        if k not in saved or not _same_value(k, sig[k], saved[k]):
            return False
    return True


def _mismatch_reason(run, sig):
    saved = saved_signature(run)
    bits = []
    for k in SELECTIVE_KEYS:
        if k not in sig:
            continue
        if k not in saved:
            bits.append(f"{k}={sig[k]} not recorded on that run")
        elif not _same_value(k, sig[k], saved[k]):
            bits.append(f"saved {k}={saved[k]} != requested {sig[k]}")
    return "; ".join(bits) or "request does not match saved options"


def candidate_run_ids(day, manual):
    base = f"{day}-manual" if manual else day
    return [base] + [f"{base}-{k}" for k in range(2, 50)]


def run_json_path(work_root, run_id):
    return os.path.join(work_root, "work", run_id, "run.json")


def read_run_json(work_root, run_id):
    path = run_json_path(work_root, run_id)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def run_unfinished(run):
    stages = (run or {}).get("stages") or {}
    return stages.get("deliver") != "done"


def format_run_banner(run_id, vod_id, mode):
    return f"RUN {run_id} vod={vod_id or 'pending'} {mode}"


def format_saved_options(run):
    sig = saved_signature(run)
    parts = []
    for k in OPTION_LABELS:
        if k not in sig:
            continue
        v = sig[k]
        if v is False or v is None or v == "":
            continue
        shown = str(int(v)) if isinstance(v, float) and v.is_integer() else v
        parts.append(f"{k}={shown}")
    body = ", ".join(parts) if parts else "(none recorded)"
    return "resumed saved options: " + body


def banner_vod(args, run, mode):
    saved = saved_signature(run).get("vod") if run else ""
    asked = extract_vod_id(args.vod) if getattr(args, "vod", None) else ""
    if mode == "resumed" and saved:
        return saved
    return asked or saved or "pending"


def resolve_run_id(work_root, args, today=None):
    """Pick (run_id, mode, skip_note).

    mode is 'resumed' or 'new'. skip_note is set when a new id was chosen because an
    unfinished run did not match this request.

    * --run ID always selects that id (resumed if its run.json exists, otherwise new).
    * --new always allocates the next free same-day id.
    * all, or any command that passes a source/option flag: resume the oldest unfinished
      same-kind run whose saved vod and options agree with every flag passed. A request
      with no such flags matches any unfinished run. Otherwise allocate the next free id.
    * A single stage with no such flags keeps the newest same-kind run (or today's base id).
    """
    if today is None:
        today = dt.date.today().isoformat()
    manual = bool(getattr(args, "manual", False))
    explicit = (getattr(args, "run", None) or "").strip()
    if explicit:
        exists = os.path.exists(run_json_path(work_root, explicit))
        return explicit, ("resumed" if exists else "new"), None
    ids = candidate_run_ids(today, manual)
    existing = [i for i in ids if os.path.exists(run_json_path(work_root, i))]
    if getattr(args, "new", False):
        return next(i for i in ids if i not in existing), "new", None
    sig = request_signature(args)
    selective = signature_is_selective(sig)
    if getattr(args, "cmd", None) == "all" or selective:
        skipped = []
        for i in existing:
            run = read_run_json(work_root, i)
            if not run or not run_unfinished(run):
                continue
            if run_matches_request(run, sig):
                return i, "resumed", None
            if selective:
                skipped.append((i, _mismatch_reason(run, sig)))
        new_id = next(i for i in ids if i not in existing)
        note = None
        if skipped:
            sid, why = skipped[0]
            note = f"not resuming {sid} ({why})"
        return new_id, "new", note
    if existing:
        return existing[-1], "resumed", None
    return ids[0], "new", None


def match_creator_from_meta(meta, cfg):
    """Match a video's yt-dlp metadata to a configured creator key, if any."""
    if not meta:
        return None
    hand = lambda u: (re.search(r"/@([^/?#]+)", u or "") or re.search(r"^@(.+)$", (u or "").strip()))
    cand_slugs = set()
    cand_handles = set()
    for field in ("channel", "uploader", "uploader_id"):
        val = (meta.get(field) or "").strip()
        if val:
            cand_slugs.add(_slug(val))
            m = hand(val)
            if m:
                cand_handles.add(m.group(1).lower())
    for field in ("channel_url", "uploader_url"):
        m = hand(meta.get(field))
        if m:
            cand_handles.add(m.group(1).lower())
    for c in cfg.get("creators") or []:
        c_slugs = {_slug(c.get("key")), _slug(c.get("name")), _slug(c.get("search_name"))} - {"custom"}
        c_handles = {hand(ch).group(1).lower() for ch in (c.get("channels") or []) if hand(ch)}
        if (cand_handles & c_handles) or (cand_slugs & c_slugs):
            return c.get("key")
    return None


def st_find_vod(ctx):
    if getattr(ctx, "locked_vod", False):
        vod = ctx.run.get("vod") if isinstance(ctx.run.get("vod"), dict) else {}
        vid = vod.get("id") or saved_signature(ctx.run).get("vod")
        if vid:
            if not vod.get("id"):
                ctx.run["vod"] = {"id": vid, "url": f"https://www.youtube.com/watch?v={vid}"}
            ctx.log(f"find_vod keeps saved vod {vid}")
            return
    cfg = ctx.cfg
    pre = ytu.cookies_preflight(cfg)
    if pre:
        raise RuntimeError(pre)
    used_ids = {r["id"] for r in read_used(ctx)}
    if ctx.args.vod:
        vid = extract_vod_id(ctx.args.vod)
        meta = full_meta(ctx, vid) or {}
        ctx.run["vod"] = {"id": vid, "title": meta.get("title"), "url": f"https://www.youtube.com/watch?v={vid}",
                          "duration": meta.get("duration"), "channel": meta.get("channel")}
        ctx.run["creator"] = ctx.args.creator or match_creator_from_meta(meta, cfg) or "other"
        return
    order = creator_order(ctx)
    ctx.log("creator order:", order)
    bykey = {c["key"]: c for c in cfg["creators"]}
    label = "VOD" if (cfg.get("topic") or {}).get("pending") or (cfg.get("topic") or {}).get("any") else f"{cfg['topic']['name']} VOD"
    for i, key in enumerate(order):
        ctx.log(f"searching {bykey[key]['name']} for an unused {label}")
        v = choose_vod(ctx, candidates_for(ctx, bykey[key]), used_ids)
        if v:
            ctx.run["vod"] = v; ctx.run["creator"] = key
            if i > 0:
                ctx.issue(f"No unused {label} from {bykey[order[0]]['name']}; used {bykey[key]['name']} instead.")
            return
    for name in cfg.get("fallback_streamers", []):
        ctx.log(f"fallback: searching {name}")
        ents = []
        # With no topic, search generic long-stream queries rather than inventing a subject.
        qs = [] if (cfg.get("topic") or {}).get("pending") else (cfg.get("topic") or {}).get("search_queries") or []
        qs = qs or ["full stream", "live stream VOD"]
        for q in qs:
            ents += flat_list(ctx, f"ytsearch10:{name} {q}", 10)
        v = choose_vod(ctx, ents, used_ids)
        if v:
            ctx.run["vod"] = v; ctx.run["creator"] = "other"
            ctx.issue(f"FLAG: neither main creator had an unused {label}; used {v.get('channel')} instead.")
            return
    raise RuntimeError("No unused VOD found for any creator")


# ----------------------------------------------------------------------------- stage: fetch
def st_fetch(ctx):
    v = ctx.run["vod"]; src = f"{ctx.wdir}/src"; os.makedirs(src, exist_ok=True)
    pre = ytu.cookies_preflight(ctx.cfg)
    if pre:
        raise RuntimeError(pre)
    mc = ctx.cfg.get("max_comments", 400)
    fetch_errs = []
    for cl in clients(ctx.cfg):
        if find_json3(src, v["id"]) and os.path.exists(f"{src}/{v['id']}.info.json"):
            break
        ea = f"youtube:max_comments={mc},all,0" + (f";player_client={cl}" if cl != "default" else "")
        cmd = ytdlp_base(ctx.cfg) + ["--skip-download", "--write-info-json", "--write-auto-subs", "--write-subs",
                                     "--sub-langs", "en.*,en", "--sub-format", "json3", "--write-comments",
                                     "--extractor-args", ea, "-o", f"{src}/%(id)s.%(ext)s", v["url"]]
        r = run_cmd(cmd, timeout=1800, log=ctx.log)
        if r.returncode != 0:
            ctx.log(f"  fetch with {cl} failed: {r.stderr.strip()[-300:]}")
            fetch_errs.append(r.stderr or "")
            raise_if_cookies(r.stderr, ctx.cfg)
    j3 = find_json3(src, v["id"])
    if not j3:
        if fetch_errs:
            raise_if_cookies("\n".join(fetch_errs), ctx.cfg)
            info_p = f"{src}/{v['id']}.info.json"
            if not os.path.exists(info_p):
                raise RuntimeError(
                    "FETCH_FAILED: yt-dlp could not fetch this video (not a missing-captions problem). "
                    "Last error: " + (fetch_errs[-1] or "")[-300:]
                )
        raise RuntimeError("NO_TRANSCRIPT: YouTube has no English captions for this VOD (yet)")
    with open(f"{src}/{v['id']}.info.json") as f:
        info = json.load(f)
    chapters = [
        {"start": float(c.get("start_time") or 0.0), "title": str(c.get("title") or "").strip()}
        for c in (info.get("chapters") or []) if c.get("title")
    ]
    ctx.run["fetch"] = {"json3": j3, "info": f"{src}/{v['id']}.info.json", "comments": len(info.get("comments") or []),
                        "width": info.get("width"), "height": info.get("height"), "chapters": chapters}
    ctx.log(f"  transcript {os.path.basename(j3)}, {ctx.run['fetch']['comments']} comments, {len(chapters)} chapters")

    # Best-effort live chat replay for livestreams
    if ctx.cfg.get("use_live_chat", True) and not ctx.args.mock_llm and (info.get("was_live") or info.get("live_status") in ("was_live", "post_live")):
        chat_bins_path = f"{src}/{v['id']}.chat_bins.json"
        if not os.path.exists(chat_bins_path):
            try:
                cmd = ytdlp_base(ctx.cfg) + ["--skip-download", "--write-subs", "--sub-langs", "live_chat",
                                             "-o", f"{src}/%(id)s.%(ext)s", v["url"]]
                run_cmd(cmd, timeout=180, log=ctx.log)
                lc_hits = sorted(glob.glob(f"{src}/{v['id']}*.live_chat.json"))
                if lc_hits:
                    chat_data = signals.parse_live_chat(lc_hits[0], vod_dur=v.get("duration") or info.get("duration"))
                    with open(chat_bins_path, "w") as f:
                        json.dump(chat_data, f)
                    ctx.log(f"  live chat: {chat_data.get('total_msgs', 0)} messages across {len(chat_data.get('bins', {}))} bins")
                    for lc_f in lc_hits:
                        os.remove(lc_f)
            except Exception as ex:
                ctx.log(f"  live chat skipped: {ex}")
        if os.path.exists(chat_bins_path):
            ctx.run["fetch"]["chat_bins"] = chat_bins_path

    # Best-effort lightweight audio energy profile (downloads worstaudio, extracts RMS dB, deletes audio file)
    if ctx.cfg.get("use_audio_energy", True) and not ctx.args.mock_llm:
        ae_path = f"{src}/{v['id']}.audio_energy.json"
        if not os.path.exists(ae_path):
            aud_files = []
            try:
                for cl in clients(ctx.cfg):
                    cmd = ytdlp_base(ctx.cfg, cl) + ["-f", "worstaudio[ext=m4a]/worstaudio",
                                                     "-o", f"{src}/{v['id']}.audio.%(ext)s", v["url"]]
                    r = run_cmd(cmd, timeout=600, log=ctx.log)
                    aud_files = [p for p in glob.glob(f"{src}/{v['id']}.audio.*") if not p.endswith(".part")]
                    if r.returncode == 0 and aud_files:
                        break
                if aud_files:
                    prof = signals.extract_audio_energy(aud_files[0], bin_s=1.0)
                    with open(ae_path, "w") as f:
                        json.dump(prof, f)
                    ctx.log(f"  audio energy: median {prof['median_db']} dB, {len(prof['spikes'])} loud spikes")
            except Exception as ex:
                ctx.log(f"  audio energy skipped: {ex}")
            finally:
                for af in glob.glob(f"{src}/{v['id']}.audio.*"):
                    try:
                        os.remove(af)
                    except OSError:
                        pass
        if os.path.exists(ae_path):
            ctx.run["fetch"]["audio_energy"] = ae_path


def find_json3(src, vid):
    hits = sorted(glob.glob(f"{src}/{vid}*.json3"))
    for pref in (".en-orig.", ".en."):
        for h in hits:
            if pref in h:
                return h
    return hits[0] if hits else None


# ----------------------------------------------------------------------------- stage: pick
def transcript_lines(j3, window=6.0):
    """[(t, text, is_music)] grouped into ~window-second lines."""
    with open(j3) as f:
        ev = json.load(f).get("events", [])
    raw = []
    for e in ev:
        segs = e.get("segs")
        if not segs:
            continue
        txt = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        if txt:
            raw.append((e.get("tStartMs", 0) / 1000.0, txt))
    lines = []; cur_t = None; buf = []
    for t, txt in raw:
        if cur_t is None:
            cur_t = t
        if t - cur_t >= window and buf:
            s = " ".join(buf); lines.append((cur_t, s, bool(re.search(r"\[(music|музыка)\]", s, re.I))))
            cur_t = t; buf = []
        buf.append(txt)
    if buf:
        s = " ".join(buf); lines.append((cur_t, s, bool(re.search(r"\[(music|музыка)\]", s, re.I))))
    return lines


TS_RE = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])")


def timestamp_comments(info_path, vod_dur):
    out = []
    with open(info_path) as f:
        comments = json.load(f).get("comments") or []
    for c in comments:
        txt = c.get("text") or ""
        for m in TS_RE.finditer(txt):
            sec = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            if 0 < sec <= (vod_dur or 10 ** 6):
                out.append({"t": sec, "likes": c.get("like_count") or 0, "text": re.sub(r"\s+", " ", txt)[:160]})
    return out


def music_frac(lines, s, e):
    win = [x for x in lines if s - 3 <= x[0] <= e]
    return (sum(1 for x in win if x[2]) / len(win)) if win else 0.0


def make_chunks(ctx, lines, tcs, chapters=None):
    if not lines:
        return []
    lcfg = ctx.cfg["llm"]
    max_span = lcfg.get("chunk_minutes", 50) * 60
    short_span = lcfg.get("short_chunk_minutes", 12) * 60
    mx = ctx.cfg.get("max_chunks", 20)
    vdur = (lines[-1][0] - lines[0][0]) if len(lines) >= 2 else 0.0
    if 0 < vdur <= max_span * 1.8:
        n_want = max(1, min(mx, math.ceil(vdur / short_span)))
        span = max(6 * 60, vdur / n_want + 1.0)
    else:
        span = max_span
    budget = lcfg.get("max_prompt_tokens", 20000) - 3500  # instructions + comments + headroom
    chunks = []; cur = []; c0 = None
    for ln in lines:
        if c0 is None:
            c0 = ln[0]
        text = f"[{hms(ln[0])}] {ln[1]}"
        cur_tok = sum(llmmod.est_tokens(x) for x in cur)
        if cur and (ln[0] - c0 >= span or cur_tok + llmmod.est_tokens(text) > budget):
            chunks.append({"start": c0, "end": ln[0], "lines": cur}); cur = []; c0 = ln[0]
        cur.append(text)
    if cur:
        chunks.append({"start": c0, "end": lines[-1][0] + 6, "lines": cur})
    for ch in chunks:
        inside = [c for c in tcs if ch["start"] <= c["t"] < ch["end"]]
        ch["heat"] = len(inside) + sum(min(c["likes"], 50) for c in inside) / 25.0
        ch["comments"] = sorted(inside, key=lambda c: -c["likes"])[:25]
        ch["chapters"] = [
            c["title"] for c in (chapters or [])
            if c.get("title") and ch["start"] - 30 <= float(c.get("start", 0)) <= ch["end"]
        ]
    if len(chunks) > mx:  # very long VOD: scan the chunks viewers talk about most
        keep = sorted(sorted(range(len(chunks)), key=lambda i: -chunks[i]["heat"])[:mx])
        ctx.log(f"  {len(chunks)} chunks > max_chunks {mx}; scanning hottest {mx}")
        chunks = [chunks[i] for i in keep]
    return chunks


TITLE_EXAMPLES = [
    "He Ripped a Corvette Mirror Off Bare-Handed",
    "Never Take a Convertible Into a Car Wash",
    "Steam's 2-Hour Refund Rule Just Destroyed Him",
    "The 'Jump' Button Was a Trap",
    "Why Is There a Random Guy on His Corvette?",
    "How Ludwig Accidentally Invented a Speedrun Skip",
    "What Did He Expect Slamming It 30 Times?",
    "His Internet Died at the Worst Time",
    "It Was Her AI Bot the Whole Time",
    "This Parrot Is Unhinged",
]


def sys_prompt(ctx):
    t = ctx.cfg["topic"]
    about = t["name"] if t.get("name") and not t.get("pending") and not t.get("any") else "whatever this video is about"
    return (f"You are a top short-form video editor who has cut thousands of viral clips for YouTube Shorts, "
            f"TikTok and Reels. Topic: {about}. You think like a viewer scrolling fast: only big reactions, chaos, "
            f"funny lines and clear payoffs survive. You only answer with a single JSON object, no prose.\n")

CHUNK_SCHEMA = {"type": "object", "properties": {"candidates": {"type": "array", "items": {"type": "object", "properties": {
    "start": {"type": "string"}, "end": {"type": "string"}, "score": {"type": "integer"}, "why": {"type": "string"},
    "has_music_risk": {"type": "boolean"}, "on_topic": {"type": "boolean"}},
    "required": ["start", "end", "score", "why", "has_music_risk", "on_topic"]}}}, "required": ["candidates"]}


def chunk_prompt(ctx, ch, max_cands=4):
    t = ctx.cfg["topic"]; c = ctx.cfg
    stream = is_stream(ctx)
    strict_music = bool(t.get("strict_music_filter", c.get("strict_music_filter", False)))
    com = "\n".join(f"- [{hms(x['t'])}] ({x['likes']} likes) {x['text']}" for x in ch["comments"]) or "(none)"
    about = t["name"] if t.get("name") and not t.get("pending") and not t.get("any") else None
    topic_line = (f"- be about {about} (on_topic=false if it is a different subject, just chatting, sponsor, intro/outro),"
                  if about else
                  "- be on the actual subject of this video (on_topic=false if it is just chatting, a sponsor, intro/outro),")
    chap_line = ("\nCHAPTERS IN THIS PART: " + "; ".join(ch["chapters"])) if ch.get("chapters") else ""
    if stream:
        drive_block = (
            "- be driven by the creator (yelling, jokes, shock, panic, celebrating), not just background dialogue with no reaction.\n"
            "  Plain cutscene or background dialogue with no creator reaction scores 4 or lower.\n"
            'Great signals: sudden shouting or swearing, [SCREAM/PEAK], [CHAT SPIKE], "bro", "no way", "chat", laughing, a fail or a win, a ridiculous situation.'
        )
        times_label = "absolute stream times"
    else:
        drive_block = (
            "- center on a clear stunt, failure/destruction, surprising reveal, bold claim immediately tested, comedy, or escalating tension.\n"
            "  Purely slow exposition or sponsor reads with no payoff score 4 or lower.\n"
            "Great signals: [LOUD], [SCREAM/PEAK], viewer comments with timestamps, sudden surprises, disbelief, or strong punchlines."
        )
        times_label = "absolute video times"
    if strict_music:
        music_line = f"- have NO music audible. {t.get('music_notes', '')} Set has_music_risk=true if there is any doubt."
    else:
        music_line = (
            f"- avoid sustained licensed songs, in-game radio, or DJ/intro/outro music tracks (Content ID risk). "
            f"{t.get('music_notes', '')} Set has_music_risk=true ONLY for sustained recognizable music/radio—"
            f"NOT brief sound effects, engine noise, or a single stray [Music] tag."
        )
    return f"""Below is part of an auto-generated transcript of {topic_phrase(ctx)}, from {hms(ch['start'])} to {hms(ch['end'])}.
Lines are "[H:MM:SS] words". "[Music]" means music was playing.
Tags like [LOUD], [SCREAM/PEAK], and [CHAT SPIKE xN] mark real audio volume spikes and live-chat bursts — strong clues that something big happened there.{chap_line}

Find the 0-{max_cands} STRONGEST moments in this part that would make a viral ~{c['clip_target_s']}s vertical clip.
A moment must:
{topic_line}
- be a complete mini-story with a clear payoff: a big reaction, a twist, a reveal or a punchline,
- grab attention in its first second,
{drive_block}
{music_line}
Viewer comments with timestamps are strong hints of great moments.
Surface all genuinely entertaining moments in this part (a separate ranking pass will select the final best clips); only return an empty list if this entire part is dull filler.

start/end: "H:MM:SS" {times_label}, end - start between 15 and 60 seconds (the editor will tighten it).
score: 1-10 (10 = would go viral).

Reply with ONLY this JSON:
{{"candidates":[{{"start":"H:MM:SS","end":"H:MM:SS","score":8,"why":"one sentence","has_music_risk":false,"on_topic":true}}]}}

VIEWER COMMENTS WITH TIMESTAMPS IN THIS PART:
{com}

TRANSCRIPT:
""" + "\n".join(ch["lines"])


def validate_chunk(ch, max_cands=4):
    cap = max(6, max_cands + 2)
    def v(obj):
        if not isinstance(obj, dict) or not isinstance(obj.get("candidates"), list):
            raise ValueError('expected {"candidates": [...]}')
        good = []
        for c in obj["candidates"][:cap]:
            try:
                s, e = parse_t(c["start"]), parse_t(c["end"])
            except Exception:
                continue
            if not (ch["start"] - 30 <= s < e <= ch["end"] + 90) or not (8 <= e - s <= 120):
                continue
            good.append({"start": s, "end": e, "score": int(c.get("score") or 5), "why": str(c.get("why", ""))[:300],
                         "has_music_risk": bool(c.get("has_music_risk")), "on_topic": c.get("on_topic", True) is not False})
        if obj["candidates"] and not good:
            raise ValueError("no candidate had valid start/end times inside this transcript part")
        return good
    return v


def mock_chunk(ch, lines, tcs, target, max_cands=4):
    """Heuristic stand-in for the model (test mode): comment hot spots + shouty transcript lines."""
    def fn():
        cand = []
        cap = max(6, max_cands + 2)
        for c in ch["comments"][:3]:
            cand.append(c["t"])
        for t, txt, mus in lines:
            if ch["start"] <= t < ch["end"] and not mus and (txt.count("!") or re.search(r"\b(bro|yo|what|no way|oh my)\b", txt, re.I)):
                cand.append(t)
            if len(cand) >= cap:
                break
        outl = []; last = -999
        for t in sorted(set(cand)):
            if t - last < 60:
                continue
            last = t
            outl.append({"start": hms(max(ch["start"], t - 5)), "end": hms(max(ch["start"], t - 5) + target + 6),
                         "score": 7, "why": "mock pick", "has_music_risk": False, "on_topic": True})
        return {"candidates": outl[:max_cands]}
    return fn


FINAL_SCHEMA = {"type": "object", "properties": {"clips": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "integer"}, "start": {"type": "string"}, "end": {"type": "string"},
    "open_flash": {"type": ["string", "null"]}, "title": {"type": "string"}, "hook": {"type": "string"},
    "desc": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
    "required": ["id", "start", "end", "open_flash", "title", "hook", "desc", "tags"]}}}, "required": ["clips"]}


def creator_display_name(ctx):
    return (creator_cfg(ctx).get("name") or (ctx.run.get("vod") or {}).get("channel") or "").strip()


GAMING_VIBE_HINTS = (
    "game", "gaming", "steam", "rage", "speedrun", "gta", "minecraft", "fortnite",
    "valorant", "boss", "twitch", "livestream", "playthrough", "tarkov", "arc raiders",
    "indie game", "fps", "rpg",
)


def video_vibe(ctx):
    """Classify the source video's voice into 'high_energy_gaming' or 'deadpan_witty'."""
    if ctx.run.get("fetch") and is_stream(ctx):
        return "high_energy_gaming"
    t = ctx.cfg.get("topic") or {}
    v = ctx.run.get("vod") or {}
    info = vod_info(ctx)
    blob = " ".join([
        str(t.get("name") or ""),
        " ".join(str(k) for k in (t.get("keywords") or [])),
        str(v.get("title") or ""),
        str(info.get("title") or ""),
        " ".join(str(tg) for tg in (info.get("tags") or [])),
    ]).lower()
    if _kw_hit(GAMING_VIBE_HINTS, blob):
        return "high_energy_gaming"
    return "deadpan_witty"


def vibe_guidance(vibe):
    """Return tailored copy voice guidance and examples for the inferred video vibe."""
    if vibe == "high_energy_gaming":
        return (
            "PUNCHY / INTERNET-NATIVE GAMING & STREAM ENERGY (Ludwig Clips / CaseOh / Kai / Jynxzi vibe): "
            "lean into instant karma, skill-issue irony, unexpected traps, and disbelief. Keep titles snappy and reactive — never stiff or robotic.",
            [
                "Steam's 2-Hour Refund Rule Just Destroyed Him",
                "The 'Jump' Button Was a Trap",
                "How Ludwig Accidentally Invented a Speedrun Skip",
                "He Prayed Before Pressing Start",
            ],
        )
    return (
        "DEADPAN & WITTY COMMENTARY / IRL / AUTO VOICE (Daily Dose / WhistlinDiesel Shorts vibe): "
        "sharp, understated, and observant. Lead with the absurdity, stakes, rule-break, or ironic contrast rather than hype filler.",
        [
            "Never Take a Convertible Into a Car Wash",
            "He Ripped a Corvette Mirror Off Bare-Handed",
            "Why Is There a Random Guy on His Corvette?",
            "What Did He Expect Slamming It 30 Times?",
        ],
    )


def clip_comments(tcs, p, pad=25.0, limit=5):
    """Return top timestamped viewer comments near a clip as short strings."""
    if not tcs:
        return []
    lo = float(p.get("start") or 0.0) - pad
    hi = float(p.get("end") or 0.0) + pad
    hits = [c for c in tcs if lo <= float(c.get("t") or 0.0) <= hi and str(c.get("text") or "").strip()]
    hits.sort(key=lambda c: -int(c.get("likes") or 0))
    return [f"({int(c.get('likes') or 0)} likes) {str(c.get('text') or '').strip()}" for c in hits[:limit]]


def _clip_chapter(ctx, p):
    """Return the chapter title active for clip p, or ''."""
    chaps = (ctx.run.get("fetch") or {}).get("chapters") or []
    s = float(p.get("start") or 0.0)
    best = ""
    for ch in chaps:
        cs = float(ch.get("start") or 0.0)
        if cs <= s + 15.0 and str(ch.get("title") or "").strip():
            best = str(ch["title"]).strip()
    return best


def final_prompt(ctx, cands, lines, n, exclude_titles):
    t = ctx.cfg["topic"]; c = ctx.cfg
    rows = []
    for i, cd in enumerate(cands):
        ex = " ".join(x[1] for x in lines if cd["start"] - 3 <= x[0] <= cd["end"] + 3)[:450]
        vtxt = f" [visual {cd['visual_score']}/10: {cd['visual_note']}]" if cd.get("visual_score") is not None else ""
        mtxt = " [possible light background music]" if cd.get("soft_music_risk") else ""
        rows.append(f"#{i} [{hms(cd['start'])}-{hms(cd['end'])}] score {cd['score']}{vtxt}{mtxt}: {cd['why']}\n   transcript: {ex}")
    tn = t['name']; anyt = bool(t.get("any") or t.get("pending"))
    vibe_desc, vibe_ex = vibe_guidance(video_vibe(ctx))
    good = list(dict.fromkeys(vibe_ex + TITLE_EXAMPLES))[:8]
    mention = ("" if anyt else f"\n    * Mention {tn} in about 1 of every 3 titles (end or middle reads best), never in all of them.")
    cname = creator_display_name(ctx) if c.get("include_creator_name", True) else ""
    if cname:
        name_rule = (f"use {cname} in roughly 40-50% of titles when it adds punch or search value — vary where it sits "
                     f"(start, middle, or end) so they don't all start with \"{cname} ...\"")
    else:
        name_rule = 'refer to the creator naturally ("He", "They", or lead straight with the situation)'
    bad = "WhistlinDiesel Said It Five Times; Character Dialogue Is Surprisingly Tense; NPC Thinks He's Racist Chaos Ensues; Funny Stream Moment"
    hooks = "BARE HANDS?!; TOP DOWN IN A CAR WASH; THE JUMP KEY WAS A LIE; WAIT FOR THE MIRROR"
    excl = ("\nTitles already used today (do not reuse): " + "; ".join(exclude_titles)) if exclude_titles else ""
    return f"""These are candidate moments from {topic_phrase(ctx)}. Choose the {n} BEST, ranked best first.
Rules:
- Each clip {c['clip_min_s']}-{c['clip_max_s']} seconds (aim ~{c['clip_target_s']}s), a complete mini-story with a payoff (shorter is fine if complete). Rough start/end is enough; each clip is trimmed precisely afterwards.
- Cold open: the first second MUST hook a scrolling viewer. Whenever the first 3 seconds are calm setup and the big scream/payoff happens later, set open_flash to the "H:MM:SS" time of that ~1 second payoff flash (inside the clip) to tease first, else null.
- No two clips may overlap in time. Skip anything with music or in-game radio.
- Voice & Tone: {vibe_desc}
- title: viral Shorts title, NOT a dry play-by-play transcript summary:
    * Title Case, 3-9 words, under 60 characters, {name_rule}.
    * Lead with stakes, irony, warning, or curiosity gap without spoiling the ending. Specific beats generic.{mention}
    * Rotate sentence structures across the batch (questions, "Never...", "How...", "Why...", ironic contrast). Never write "<Name> Said..." or latch onto a throwaway joke instead of the real payoff.
    * No "NPC", "character dialogue", "moment", "chaos ensues", "hilarious", "funny", "surprisingly", "epic" or colons.
    GOOD examples (match this style): {'; '.join(good)}
    BAD examples (never write like this): {bad}
- hook: 3-6 word ALL CAPS line shown on screen at the top for the first few seconds. Sets up stakes or irony; must NOT repeat or paraphrase the title.
    GOOD: {hooks}
- desc: 1-2 short witty editor sentences reacting to the clip (not a robotic recap). Add a natural debate/opinion question when viewers will have a take. No links, no "the streamer", no "comment below".
- tags: 5-8 hashtags. Always include {' '.join(t['required_hashtags'])}. Pick the rest ONLY from: {' '.join(t.get('suggested_hashtags', []))}
    plus at most one specific tag about the clip (e.g. #fail, #prank). Never tag other games or consoles.{excl}

Reply with ONLY this JSON:
{{"clips":[{{"id":0,"start":"H:MM:SS","end":"H:MM:SS","open_flash":null,"title":"...","hook":"...","desc":"...","tags":["#shorts","..."]}}]}}

CANDIDATES:
""" + "\n".join(rows)


def validate_final(cands):
    def v(obj):
        if not isinstance(obj, dict) or not isinstance(obj.get("clips"), list) or not obj["clips"]:
            raise ValueError('expected {"clips": [...]} with at least one clip')
        out = []
        for c in obj["clips"]:
            try:
                i = int(c["id"]); cd = cands[i]
                s, e = parse_t(c.get("start", cd["start"])), parse_t(c.get("end", cd["end"]))
                fl = parse_t(c["open_flash"]) if c.get("open_flash") not in (None, "", "null") else None
            except Exception:
                continue
            if not (cd["start"] - 20 <= s < e <= cd["end"] + 20):
                s, e = cd["start"], cd["end"]
            if not str(c.get("title", "")).strip():
                continue
            out.append({"cand": i, "start": s, "end": e, "flash": fl, "title": str(c["title"]), "hook": str(c.get("hook", "")),
                        "desc": str(c.get("desc", "")), "tags": c.get("tags") or []})
        if not out:
            raise ValueError("no clip referenced a valid candidate id with a title")
        return out
    return v


def mock_final(cands, n):
    def fn():
        order = sorted(range(len(cands)), key=lambda i: -cands[i]["score"])[:n]
        return {"clips": [{"id": i, "start": hms(cands[i]["start"]), "end": hms(cands[i]["end"]),
                           "open_flash": hms(cands[i]["end"] - 4) if k == 0 else None,
                           "title": f"Test: He Did WHAT? Moment {k + 1}" if k % 2 == 0 else "This Mock Title Is Deliberately Far Too Long To Fit In The Seventy Character Limit Ok",
                           "hook": "this hook has way too many words in it for sure" if k == 1 else "HE DID WHAT",
                           "desc": "Mock description, see https://example.com for more.",
                           "tags": ["gaming", "#fyp"]} for k, i in enumerate(order)]}
    return fn


def clean_title(t, taken):
    raw = re.sub(r"\s+", " ", t).strip().strip('"').strip()
    punct = "?" if "?" in raw else ""
    s = re.sub(FORBIDDEN, "", raw)
    s = re.sub(r"[\x00-\x1f#]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .-")
    if len(s) > 69:
        s = s[:69].rsplit(" ", 1)[0].strip(" .-,")
    base = s or "Clip"; k = 2
    while s.lower() in {x.lower() for x in taken}:
        s = f"{base} {k}"; k += 1
    note = f"{s}{punct}" if punct else None
    return s, note


def clean_hook(h, title):
    w = re.sub(r"[{}\\]", "", h).upper().split()
    if len(w) < 3:
        w = re.sub(FORBIDDEN, "", title).upper().split()
    return " ".join(w[:7])


def clean_tags(tags, cfg):
    req = cfg["topic"]["required_hashtags"]; sug = cfg["topic"].get("suggested_hashtags", [])
    out = []

    def add(tg):
        tg = "#" + re.sub(r"[^\w]", "", str(tg).lstrip("#"))
        if len(tg) > 1 and tg.lower() not in {x.lower() for x in out}:
            out.append(tg)
    banned = {b.lower().lstrip('#') for b in cfg["topic"].get("banned_hashtags", [])}
    for tg in list(req) + list(tags):
        if str(tg).lower().lstrip('#') in banned:
            continue
        add(tg)
    for tg in sug:
        if len(out) >= 5:
            break
        add(tg)
    return out[:8]


def clean_desc(d):
    d = re.sub(r"https?://\S+|www\.\S+", "", d)
    d = re.sub(r"\s+", " ", d).strip()
    sents = re.split(r"(?<=[.!?])\s+", d)
    return " ".join(sents[:2]).strip()


def fit_duration(s, e, flash, cfg, vod_dur):
    lo, hi, tgt = cfg["clip_min_s"], cfg["clip_max_s"], cfg["clip_target_s"]
    extra = 1.0 if flash is not None else 0.0
    d = e - s + extra
    if d > hi:
        s = e - (tgt - extra)  # keep the payoff (end), trim the setup
    elif d < lo:
        need = (tgt - extra) - (e - s)
        s = max(0.0, s - need * 0.4); e = min(vod_dur or 10 ** 7, s + tgt - extra)
    if flash is not None and not (s + 3 <= flash <= e - 1.0):
        flash = None
    return round(s, 2), round(e, 2), (round(flash, 2) if flash is not None else None)


TITLE_SCHEMA = {
    "type": "object",
    "properties": {
        "core_angle": {"type": "string"},
        "draft_titles": {"type": "array", "items": {"type": "string"}},
        "title": {"type": "string"},
        "hook": {"type": "string"},
        "desc": {"type": "string"},
        "thumb_options": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["core_angle", "draft_titles", "title", "hook", "desc", "thumb_options", "tags"],
}


def clip_transcript(lines, p, pad=2.0):
    lo = min(p["start"], p["flash"] if p.get("flash") is not None else p["start"])
    return " ".join(x[1] for x in lines if lo - pad <= x[0] <= p["end"] + 0.5)[:1500]


_VOCAB = None
INFORMAL = {
    "okay", "ok", "yeah", "yep", "nope", "nah", "wow", "bro", "dude", "gonna", "wanna", "gotta", "lol", "omg", "wtf",
    "yall", "hey", "huh", "ugh", "whoa", "aint", "kinda", "gotcha", "wifi", "tiktok", "youtube", "instagram", "chat",
    "stream", "streamer", "viral", "clip", "clips", "shorts", "meme", "prank", "fail", "epic", "ya",
    "callout", "callouts", "ragebait", "crashout", "unhinged", "cooked", "glaze", "glazing", "troll", "trolling",
    "speedrun", "speedrunner", "supercar", "hypercar", "durability", "convertible", "clickbait", "backfired", "karma",
    "uninstall", "ragequit", "clutched", "clutch", "noob", "nerfed", "buffed", "respawn", "respawned", "hitbox",
    "aimbot", "cutscene", "playthrough", "livestream", "youtuber", "tiktoker", "comms", "squad", "teammate", "teammates",
    "lobby", "bot", "bots", "glitch", "glitched", "scam", "scammed", "roast", "roasted", "roasting", "humbled", "humble",
    "delulu", "cringe", "savage", "insane", "brutal", "instant", "instantly", "literally", "actually", "somehow",
    "basically", "honestly", "apparently", "legit", "zero", "barehanded", "lego", "diy", "pov", "irl", "rng", "fps",
    "rpg", "npc", "npcs", "hud", "dev", "devs", "mod", "mods", "sub", "subs", "vod", "vods", "dm", "dms", "afk", "iq",
    "hp", "mph", "kph", "rpm", "carwash", "drivetrain", "windshield", "headlight", "taillight", "bumper", "fender",
    "tailgate", "dyno", "chiropractor", "refund", "refunded", "refundable", "unrefundable", "staredown", "meltdown",
    "payoff", "setup", "regret", "hesitation", "hesitated", "betrayed", "baited", "bait", "trapped", "unbelievable",
    "unmatched", "overrated", "underrated", "sponsored", "sponsor", "tier", "tiers", "build", "quality", "bare",
    "handed", "engineers", "sweating", "timed", "unlocked", "offroad", "offroading", "rollover", "winch", "axle",
    "suspension", "crawl", "crawling", "rockcrawler", "trail", "trails", "boulder", "boulders",
    "cant", "wont", "dont", "didnt", "doesnt", "isnt", "arent", "wasnt", "werent", "couldnt", "wouldnt", "shouldnt",
    "havent", "hasnt", "hadnt", "mustnt", "youre", "theyre", "youve", "theyve", "weve", "youll", "theyll", "youd", "theyd",
}  # words the 1934 system dictionary lacks


def _vocab():
    global _VOCAB
    if _VOCAB is None:
        try:
            with open("/usr/share/dict/words", errors="ignore") as f:
                _VOCAB = {w.strip().lower() for w in f} | INFORMAL
        except OSError:
            _VOCAB = set(INFORMAL)
    return _VOCAB


def _toks(text):
    return re.findall(r"[A-Za-z][A-Za-z']*|\d+", text or "")


def _norm(w):
    return re.sub(r"'s$", "", w.lower()).replace("'", "")


def _is_common(w):
    """Ordinary English word (dictionary, with simple endings stripped), so it never counts as a proper noun."""
    V = _vocab()
    cands = {w}
    for suf, add in (("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"), ("ly", ""), ("er", ""), ("ers", ""), ("ier", "y"), ("ied", "y"), ("ies", "y")):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            b = w[:-len(suf)] + add
            cands.add(b)
            if len(b) > 2 and b[-1] == b[-2]:
                cands.add(b[:-1])  # stopped -> stopp -> stop
    if cands & V:
        return True
    # Recover ordinary English verbs omitted from macOS's 1934 dictionary (e.g. 'hang' via 'hanging'/'hanger')
    for b in list(cands):
        if len(b) >= 3 and ((b + "ing") in V or (b + "er") in V):
            return True
    return False


def ungrounded_terms(ctx, p, lines, texts):
    """Terms in the generated title/hook/desc that appear neither in this clip's context nor in the source video's
    title/description/channel/chapters: unknown proper nouns/brands plus the configured topic's own words."""
    v = ctx.run.get("vod") or {}; info = vod_info(ctx)
    chaps = " ".join(str(ch.get("title") or "") for ch in ((ctx.run.get("fetch") or {}).get("chapters") or []))
    ground = " ".join([
        clip_transcript(lines, p),
        p.get("story") or "",
        p.get("why") or "",
        p.get("visual_note") or "",
        chaps,
        v.get("title") or "",
        info.get("title") or "",
        (info.get("description") or "")[:1500],
        v.get("channel") or "",
        info.get("channel") or "",
        " ".join(info.get("tags") or []),
    ])
    gset = {_norm(t) for t in _toks(ground)}; glist = sorted(gset)
    bad = []
    for txt in (texts or []):
        txt_s = str(txt or "")
        mixed_case = any(ch.islower() for ch in txt_s) and any(ch.isupper() for ch in txt_s)
        for t in _toks(txt_s):
            if mixed_case and t.islower():
                continue
            n = _norm(t)
            if t.isdigit() or len(n) < 3 or n in gset or n in bad or _is_common(n):
                continue
            if difflib.get_close_matches(n, glist, n=1, cutoff=0.8):  # spelling variants (Konigsegg / Koenigsegg)
                continue
            bad.append(n)
    tp = ctx.cfg["topic"]
    if not tp.get("any"):
        mine = " ".join(texts).lower(); gl = ground.lower()
        for k in [tp["name"]] + list(tp.get("keywords", [])):
            if _kw_hit([k], mine) and not _kw_hit([k], gl) and k.lower() not in bad:
                bad.append(k.lower())
    return bad


_HOOK_STOP = {"the", "a", "an", "to", "in", "on", "of", "for", "and", "or", "is", "was", "it", "he", "she", "they", "his", "her", "this", "that", "with", "at"}


def hook_too_similar(hook, title):
    """True when the hook text just repeats or paraphrases the posting title."""
    hl = re.sub(r"[^a-z0-9 ]", " ", (hook or "").lower()).split()
    tl = re.sub(r"[^a-z0-9 ]", " ", (title or "").lower()).split()
    hset = {w for w in hl if w not in _HOOK_STOP and len(w) > 1}
    tset = {w for w in tl if w not in _HOOK_STOP and len(w) > 1}
    if not hset or not tset:
        return False
    hs = " ".join(hl); ts = " ".join(tl)
    if hs in ts or ts in hs:
        return True
    jacc = len(hset & tset) / float(len(hset | tset))
    return jacc >= 0.6


def title_quality_issues(title, taken, cname=""):
    """Catch literal transcript-reporting clichés and monotonous title openers across a run."""
    t = re.sub(r"\s+", " ", str(title or "")).strip()
    if not t:
        return []
    issues = []
    if re.search(r"\b(?:said|says)\s+(?:it|that|this|get|no)\b|\bfelt like\b|\bput (?:his|her) hand up\b", t, re.I):
        issues.append("sounds like literal transcript reporting (avoid '<Name> Said...' or 'Felt Like'); reframe around the payoff, stakes, or irony")
    if cname and len(taken) >= 2 and t.lower().startswith(cname.lower()):
        last2 = all(str(x).lower().startswith(cname.lower()) for x in taken[-2:])
        ratio = sum(1 for x in taken if str(x).lower().startswith(cname.lower())) / float(len(taken))
        if last2 or ratio > 0.6:
            issues.append(f"too many titles start with '{cname}' — put '{cname}' later in the title or lead with the hook/conflict instead")
    if len(taken) >= 2 and re.match(r"^(?:he|his)\b", t, re.I) and all(re.match(r"^(?:he|his)\b", str(x), re.I) for x in taken[-2:]):
        issues.append("too many consecutive titles start with 'He/His' — use a different opening structure (question, warning, 'How...', or punchy situation)")
    return issues


def title_prompt(ctx, p, lines, taken, avoid=None, hook_dup=False, style_notes=None, comments=None):
    """One clip at a time: gives the model full narrative/audience context and scaffolds brainstorm-before-pick."""
    t = ctx.cfg["topic"]; tn = t["name"]; anyt = bool(t.get("any") or t.get("pending"))
    vibe_desc, vibe_ex = vibe_guidance(video_vibe(ctx))
    good = list(dict.fromkeys(vibe_ex + TITLE_EXAMPLES))[:8]
    mention = "" if anyt else f"\n  * You may mention {tn} if it adds clarity (about 1 in 3 clips), never force it."
    what = topic_phrase(ctx)
    vtitle = (ctx.run.get("vod") or {}).get("title") or ""
    cname = creator_display_name(ctx) if ctx.cfg.get("include_creator_name", True) else ""
    if cname:
        used_c = sum(1 for x in taken if cname.lower() in str(x).lower())
        last_started_c = bool(taken and str(taken[-1]).lower().startswith(cname.lower()))
        if last_started_c or (taken and (used_c / float(len(taken))) >= 0.5):
            name_rule = (f"SKIP {cname} on this title (or place {cname} mid-title/end, NEVER as the first word) "
                         f"so titles stay varied across the batch (~40-50% overall)")
        else:
            name_rule = (f"use {cname} naturally when it adds punch or search value (~40-50% of clips), "
                         f"and vary where it sits (start, middle, or end) instead of repeating '{cname} <Verb>...'")
    else:
        name_rule = 'refer to the creator naturally ("He", "They", or lead straight with the situation)'

    recent_openers = [" ".join(str(x).split()[:2]) for x in taken[-4:] if str(x).strip()]
    opener_rule = (
        f"Recent titles opened with: {', '.join(recent_openers)}. Use a DIFFERENT opening structure/archetype on this clip."
        if recent_openers else
        "Lead with stakes, irony, a warning, or a punchy question — not a bland recap."
    )

    notes = []
    if avoid:
        notes.append(f"it named ungrounded terms ({', '.join(avoid)}) — stick to things actually in this clip/video")
    if hook_dup:
        notes.append("your hook duplicated the title — write a distinct, punchy hook that sets up stakes or irony without repeating title words")
    if style_notes:
        notes.extend(style_notes)
    redo = ("\nYOUR PREVIOUS DRAFT WAS REJECTED: " + "; ".join(notes) + ".\n") if notes else ""

    chapter = _clip_chapter(ctx, p)
    story = str(p.get("story") or "").strip()
    why = str(p.get("why") or "").strip()
    vnote = str(p.get("visual_note") or "").strip()
    com_txt = "\n".join(f"- {c}" for c in (comments or [])) or "(none)"

    ctx_lines = [
        f"SOURCE VIDEO TITLE: {vtitle or '(unknown)'}",
        f"CREATOR/CHANNEL: {cname or (ctx.run.get('vod') or {}).get('channel') or '(unknown)'}",
    ]
    if chapter:
        ctx_lines.append(f"CHAPTER: {chapter}")
    if story:
        ctx_lines.append(f"STORY (setup -> payoff): {story}")
    if why:
        ctx_lines.append(f"WHY THIS MOMENT HITS: {why}")
    if vnote:
        ctx_lines.append(f"VISUAL NOTE: {vnote}")
    ctx_block = "\n".join(ctx_lines)

    hooks = "BARE HANDS?!; TOP DOWN IN A CAR WASH; THE JUMP KEY WAS A LIE; WAIT FOR THE MIRROR"
    excl = ("\nTitles already used today (do not reuse or closely copy): " + "; ".join(taken)) if taken else ""
    return f"""Write viral YouTube Shorts copy for ONE clip from {what}. Think like a clever human Shorts editor — NOT a transcript summarizer.
FACTUAL ACCURACY: stay true to what happens in this clip — never invent people, games, brands, prices, or events that aren't here, and never tag unrelated games. Do fix obvious auto-caption mishearings when the video title/context makes the real spelling clear (e.g. a brand name misheard by captions).
{redo}
CLIP CONTEXT:
{ctx_block}

TOP VIEWER COMMENTS NEAR THIS MOMENT:
{com_txt}

CLIP TRANSCRIPT ({hms(p['start'])}-{hms(p['end'])}, auto-captions, [ __ ] = bleeped word):
{clip_transcript(lines, p)}

VOICE & TONE: {vibe_desc}

Step-by-step fields to output:
- core_angle: 1 sharp sentence identifying what makes a stranger care (the twist, irony, instant karma, or stakes — NOT a literal plot summary).
- draft_titles: 3 genuinely DIFFERENT viral title candidates using 3 different archetypes (e.g. stakes/disbelief, warning/rule-break, deadpan irony or question).
- title: pick and polish the sharpest title from draft_titles.
  * Title Case, 3-9 words, under 60 characters, {name_rule}. {opener_rule}{mention}
  * Curiosity gap or tease the payoff without spoiling it. Focus on the main payoff, never a throwaway side line.
  * NEVER write "<Name> Said...", "<Name> Felt Like...", "NPC", "character dialogue", "moment", "chaos ensues", "hilarious", "funny", "surprisingly", "epic", or colons.
  * Style examples (tone/structure only, never copy content): {'; '.join(good)}
- hook: 3-6 word ALL CAPS line shown on screen for the first 3 seconds. Sets up immediate stakes or irony; must NOT repeat or paraphrase the title. Style: {hooks}
- desc: 1-2 short sentences (under 180 chars) in a witty human editor voice — sharp reaction or ironic observation, NOT a dry play-by-play recap. When viewers will have a take, add a short natural debate/opinion question as sentence 2 (skip if a 1-sentence punchline hits cleaner). No links, no "the streamer", no "comment below" or "let us know".
- thumb_options: 2-3 ultra-punchy ALL-CAPS thumbnail text overlays (1-3 words each, <= 18 chars, complete phrases, no profanity). Use the "1 + 1 = 3" rule: add stakes, emotion, or ironic contrast (e.g. "BARE HANDS?!", "TOP DOWN?!", "ZERO REFUND", "TRAP BUTTON", "INSTANT REGRET", "COOKED") — NEVER repeat words from the title or literally label what's in frame.
- tags: 5-8 hashtags. Always include {' '.join(t['required_hashtags'])}. Pick the rest ONLY from: {' '.join(t.get('suggested_hashtags', []))}
  plus at most one specific tag about the clip. Never tag other games or consoles.{excl}

Reply with ONLY this JSON:
{{"core_angle":"...","draft_titles":["...","...","..."],"title":"...","hook":"...","desc":"...","thumb_options":["...","..."],"tags":["#shorts","..."]}}"""


def validate_title(obj):
    if not isinstance(obj, dict) or not str(obj.get("title", "")).strip():
        raise ValueError('expected {"core_angle": ..., "draft_titles": [...], "title": ..., "hook": ..., "desc": ..., "thumb_options": [...], "tags": [...]}')
    out = dict(obj)
    out["core_angle"] = str(out.get("core_angle") or "").strip()
    out["draft_titles"] = [str(x).strip() for x in (out.get("draft_titles") or []) if str(x).strip()]
    out["thumb_options"] = [str(x).strip() for x in (out.get("thumb_options") or []) if str(x).strip()]
    return out


def title_picks(ctx, picks, lines, only=None):
    """Per-clip titling pass with full context, brainstorm-then-pick schema, adaptive voice, and style/grounding retries."""
    taken = [p["title"] for p in picks if only is not None and p["n"] not in only]
    j_eff = ctx.cfg["llm"].get("judgment_reasoning_effort")
    copy_temp = ctx.cfg["llm"].get("copy_temperature", 0.78)
    cname = creator_display_name(ctx) if ctx.cfg.get("include_creator_name", True) else ""
    tcs = []
    info_p = (ctx.run.get("fetch") or {}).get("info")
    if info_p and os.path.exists(info_p):
        try:
            tcs = timestamp_comments(info_p, (ctx.run.get("vod") or {}).get("duration"))
        except Exception:
            tcs = []
    for p in picks:
        if only is not None and p.get("n") not in only:
            continue
        g = None; avoid = None; hook_dup = False; style_notes = None; best = None; bad = []
        comments = clip_comments(tcs, p)
        for attempt in (1, 2):
            def _mock_fn(p=p):
                return {
                    "core_angle": p.get("story") or p.get("why") or p["title"],
                    "draft_titles": [p["title"]],
                    "title": p["title"],
                    "hook": p["hook"],
                    "desc": p["desc"],
                    "thumb_options": list(p.get("thumb_options") or ["INSTANT REGRET"]),
                    "tags": p["tags"],
                }
            try:
                g = ctx.llm.chat_json(
                    "title_clip",
                    sys_prompt(ctx),
                    title_prompt(ctx, p, lines, taken, avoid, hook_dup, style_notes=style_notes, comments=comments),
                    validate_title,
                    schema=TITLE_SCHEMA,
                    mock_fn=_mock_fn,
                    reasoning_effort=j_eff,
                    temperature=copy_temp,
                )
            except llmmod.LLMError as e:
                if best is None:
                    ctx.issue(f"titling {hms(p['start'])} kept batch title: {e}"); taken.append(p["title"]); g = None
                else:
                    g = best[1]; bad = best[2]
                break
            bad = [] if ctx.args.mock_llm else ungrounded_terms(ctx, p, lines, [str(g.get("title", "")), str(g.get("hook", "")), str(g.get("desc", ""))])
            hook_dup = False if ctx.args.mock_llm else hook_too_similar(str(g.get("hook", "")), str(g.get("title", "")))
            style_notes = [] if ctx.args.mock_llm else title_quality_issues(str(g.get("title", "")), taken, cname=cname)
            if not bad and not hook_dup and not style_notes:
                break
            if bad:
                ctx.log(f"  title {p.get('n', '?')}: '{g.get('title')}' names terms not in this clip or the video title: {bad}" + (" - retrying once" if attempt == 1 else ""))
            if hook_dup:
                ctx.log(f"  title {p.get('n', '?')}: hook '{g.get('hook')}' repeats title" + (" - retrying once" if attempt == 1 else ""))
            if style_notes:
                ctx.log(f"  title {p.get('n', '?')}: style issue ({'; '.join(style_notes)})" + (" - retrying once" if attempt == 1 else ""))
            pen = len(bad) + (1 if hook_dup else 0) + len(style_notes)
            if best is None or pen < best[0]:
                best = (pen, g, bad)
            avoid = bad or None
        else:
            if best and best[0] <= len(bad) + (1 if hook_dup else 0) + len(style_notes or []):
                g, bad = best[1], best[2]
        if g is None:
            continue
        title, note = clean_title(g["title"], taken)
        clean_thumb_opts = []
        seen_to = set()
        for raw_opt in (g.get("thumb_options") or []):
            s_opt = TH._sanitize_headline(raw_opt, max_words=3)
            if not s_opt or len(s_opt) > 20 or s_opt in TH.GENERIC_HEADLINES or TH.headline_echoes_title(s_opt, title):
                continue
            if s_opt.lower() not in seen_to:
                seen_to.add(s_opt.lower())
                clean_thumb_opts.append(s_opt)
            if len(clean_thumb_opts) >= 3:
                break
        invalidate_render(p)  # the hook/title are burned into the video and name the file: re-render
        p.update({
            "title": title,
            "title_note": note,
            "hook": clean_hook(str(g.get("hook", "")), title),
            "desc": clean_desc(str(g.get("desc", ""))) or title + ".",
            "tags": clean_tags(g.get("tags") or [], ctx.cfg),
            "thumb_options": clean_thumb_opts,
            "copy_angle": str(g.get("core_angle") or "").strip()[:240],
            "titled": "per_clip",
        })
        p.pop("title_flags", None)
        if bad:
            p["title_flags"] = bad
            ctx.issue(f"clip {p.get('n', '?')} title '{title}' may name things not in the clip: {', '.join(bad)}")
        taken.append(title)
        ctx.log(f"  title {p.get('n', '?')} {hms(p['start'])} '{title}' / {p['hook']}" + (f" [thumbs: {', '.join(clean_thumb_opts)}]" if clean_thumb_opts else ""))
        ctx.save()


# ----------------------------------------------------------------------------- per-clip trim (complete beginning/end)
def caption_words(j3):
    """[(t_seconds, word)] from json3 word timings (auto-captions)."""
    out = []
    with open(j3) as f:
        events = json.load(f).get("events", [])
    for e in events:
        t0 = e.get("tStartMs", 0)
        for sg in e.get("segs") or []:
            w = sg.get("utf8", "").strip()
            if w and w != "\n":
                out.append(((t0 + sg.get("tOffsetMs", 0)) / 1000.0, w))
    out.sort(key=lambda x: x[0])
    return out


def fine_text(words, a, b, gap=0.6, maxw=10):
    """Transcript with a timestamp per short phrase (breaks at pauses), so the model can place cuts precisely."""
    rows = []; cur = []; t0 = None; last = None
    for t, w in words:
        if t < a or t > b:
            continue
        if cur and (t - last >= gap or len(cur) >= maxw):
            rows.append(f"[{t0:.1f}] {' '.join(cur)}" + ("   (pause)" if t - last >= 1.5 else "")); cur = []
        if not cur:
            t0 = t
        cur.append(w); last = t
    if cur:
        rows.append(f"[{t0:.1f}] {' '.join(cur)}")
    return "\n".join(rows)


TRIM_SCHEMA = {"type": "object", "properties": {"start": {"type": "number"}, "end": {"type": "number"},
    "story": {"type": "string"}}, "required": ["start", "end", "story"]}


def trim_prompt(ctx, p, words, a, b):
    c = ctx.cfg
    return f"""You are trimming ONE short vertical clip from a livestream so it plays as a complete little story.
The transcript below covers {a:.0f}s to {b:.0f}s (absolute stream seconds). Each line starts with [seconds] = when that phrase begins.
The rough clip is about {p.get('rough', [p['start'], p['end']])[0]:.0f}s to {p.get('rough', [p['start'], p['end']])[1]:.0f}s. Why it was picked: {p.get('why', '')}

Pick exact start and end times (in seconds, copied from the [seconds] markers) so that:
- START right on the trigger line or action (no dead chatter or long setup; jump right into the tension). Never start mid-sentence. Prefer starting right after a pause.
- END sharply right after the punchline or reaction peak lands (0.2s after the peak laugh/yell). Never trail off into dead air or end mid-sentence.
- Length between {c['clip_min_s']} and {c['clip_max_s']} seconds. Shorter is better when the moment is punchy; never pad with unrelated talk.
- story: one short sentence saying what happens from your start to your end.

Reply with ONLY this JSON: {{"start": 1234.5, "end": 1260.1, "story": "..."}}

TRANSCRIPT:
{fine_text(words, a, b)}"""


def snap_cuts(words, s, e, lo_lim, hi_lim):
    """Move cuts into real pauses: start just before a phrase begins, end just after the last word lands."""
    ww = [(t, w) for t, w in words if lo_lim - 5 <= t <= hi_lim + 5]
    ts = [t for t, _ in ww]
    if not ts:
        return s, e
    # sentence starts: after a word ending in . ? ! or a speaker change (>>), or after a 0.6 s pause
    starts = [ts[k] for k in range(1, len(ww)) if re.search(r"[.?!]$", ww[k - 1][1]) or ww[k][1].startswith(">>")
              or ts[k] - ts[k - 1] >= 1.2]
    near = [t for t in starts if s - 4.0 <= t <= s + 2.0]
    if near:
        s = min(near, key=lambda t: abs(t - s) * (1.0 if t <= s else 1.5))
    # start: first word at/after s (allow 0.4 s slack), then back off into the pause before it
    i = next((k for k, t in enumerate(ts) if t >= s - 0.05), None)
    if i is not None:
        prev = ts[i - 1] if i > 0 else ts[i] - 2
        s = ts[i] - 0.35 if ts[i] - prev >= 0.7 else ts[i] - 0.06
    # end: last word before e, then run on briefly (up to 1.2 s) so the sentence finishes cleanly without trailing off
    j = max((k for k, t in enumerate(ts) if t < e - 0.05), default=None)
    if j is not None:
        k = j
        while k + 1 < len(ts) and ts[k + 1] - ts[k] < 0.45 and ts[k + 1] - ts[j] <= 1.2:
            k += 1
        nxt = ts[k + 1] if k + 1 < len(ts) else ts[k] + 2
        e = min(ts[k] + 0.35, nxt - 0.08)
    s = max(0.0, s)
    return round(s, 2), round(e, 2)


def _auto_flash_from_audio(p, audio_prof):
    """Pick a ~1s cold-open flash from the loud peak in the second half when the clip starts calm."""
    rms = (audio_prof or {}).get("rms_db") or []
    if not rms:
        return None
    bin_s = float(audio_prof.get("bin_s") or 1.0)
    med = float(audio_prof.get("median_db", -30.0))
    s, e = p["start"], p["end"]
    dur = e - s
    if dur < 18.0:
        return None
    i0 = max(0, int(s // bin_s))
    i_open = min(len(rms), max(i0 + 1, int((s + 2.5) // bin_s)))
    open_db = sum(rms[i0:i_open]) / float(max(1, i_open - i0))
    h0 = max(i_open, int((s + 0.45 * dur) // bin_s))
    h1 = min(len(rms), int((e - 1.5) // bin_s))
    if h1 <= h0:
        return None
    best_i = max(range(h0, h1), key=lambda idx: rms[idx])
    peak_db = rms[best_i]
    if peak_db >= open_db + 6.0 and peak_db >= med + 4.0:
        return round(best_i * bin_s, 2)
    return None


def trim_picks(ctx, picks, j3, only=None, audio_prof=None):
    cfg = ctx.cfg; lo_s, hi_s = cfg["clip_min_s"], cfg["clip_max_s"]
    words = caption_words(j3); vdur = ctx.run["vod"].get("duration") or 10 ** 7
    j_eff = cfg["llm"].get("judgment_reasoning_effort")
    for idx, p in enumerate(picks):
        if only is not None and p.get("n") not in only:
            continue
        rough = p.setdefault("rough", [p["start"], p["end"]])  # re-trims always start from the original pick
        a = max(0.0, rough[0] - 20); b = min(vdur, rough[1] + 20)
        try:
            g = ctx.llm.chat_json("trim_clip", sys_prompt(ctx), trim_prompt(ctx, p, words, a, b),
                                  lambda o: o if isinstance(o.get("start"), (int, float)) and isinstance(o.get("end"), (int, float)) else (_ for _ in ()).throw(ValueError("start/end must be numbers")),
                                  schema=TRIM_SCHEMA, mock_fn=lambda p=p: {"start": p["start"], "end": p["end"], "story": "mock"},
                                  reasoning_effort=j_eff)
            s, e = float(g["start"]), float(g["end"])
            if not (a - 1 <= s < e <= b + 1):
                raise ValueError(f"times {s}-{e} outside {a:.0f}-{b:.0f}")
        except Exception as ex:
            ctx.log(f"  trim {p.get('n')} kept rough cut: {ex}"); s, e = rough; g = {}
        if e - s > hi_s:
            s = e - hi_s
        if e - s < lo_s:
            e = min(b, s + lo_s)
        s, e = snap_cuts(words, s, e, a, b)
        # never overlap neighbours
        prev = picks[idx - 1] if idx > 0 else None; nxt = picks[idx + 1] if idx + 1 < len(picks) else None
        if prev and s < prev["end"]:
            s = prev["end"]
        if nxt and e > nxt["start"]:
            e = nxt["start"]
        if e - s < lo_s - 2:
            ctx.log(f"  trim {p.get('n')} too short after overlap fix; kept rough cut"); continue
        old = (p["start"], p["end"])
        p["start"], p["end"] = round(s, 2), round(e, 2); p["trimmed"] = True
        if p.get("flash") is not None and not (p["start"] + 3 <= p["flash"] <= p["end"] - 1.0):
            p["flash"] = None
        if cfg.get("auto_flash", True) and p.get("flash") is None and audio_prof:
            fl = _auto_flash_from_audio(p, audio_prof)
            if fl is not None and (p["start"] + 3 <= fl <= p["end"] - 1.0):
                p["flash"] = fl
                p["flash_source"] = "auto_audio_peak"
        if p.get("base") is not None:  # section already downloaded (pad covers +-20 s): re-aim the cut
            b0 = p["base"]
            p["segs"] = ([[max(0.0, round(p["flash"] - b0, 2)), max(0.0, round(p["flash"] - b0 + 1.0, 2))]] if p.get("flash") is not None else []) + \
                        [[max(0.0, round(p["start"] - b0, 2)), max(0.0, round(p["end"] - b0, 2))]]
        if old != (p["start"], p["end"]):
            invalidate_render(p)
        if g.get("story"):
            p["story"] = str(g["story"])[:300]
        ctx.log(f"  trim {p.get('n')} {old[0]:.1f}-{old[1]:.1f} -> {p['start']:.1f}-{p['end']:.1f} ({p['end'] - p['start']:.1f}s)")
        ctx.save()


VISUAL_SCORE_SCHEMA = {"type": "object", "properties": {"visual_score": {"type": "integer"}, "note": {"type": "string"}},
                       "required": ["visual_score", "note"]}


def _load_fetch_json(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as fp:
            return json.load(fp)
    except Exception:
        return None


def filter_candidates_by_score(allc, min_score=7, min_keep=4, floor_score=5, log=None):
    """Keep high-scoring candidates (>= min_score), stepping down toward floor_score until min_keep remain."""
    if not allc:
        return []
    lo = min(min_score, floor_score)
    kept = []
    for thr in range(min_score, lo - 1, -1):
        kept = [c for c in allc if c.get("score", 0) >= thr]
        if len(kept) >= min_keep:
            if thr < min_score and log:
                log(f"  relaxed candidate min_score {min_score} -> {thr} ({len(kept)} candidates)")
            return kept
    if kept:
        if lo < min_score and log:
            log(f"  relaxed candidate min_score {min_score} -> {lo} ({len(kept)} candidates)")
        return kept
    return list(allc)


def dedupe_candidates(cands):
    """Drop weaker candidates whose interval overlaps >50% of the shorter interval with a stronger candidate."""
    ordered = sorted(cands, key=lambda c: (-int(c.get("score") or 0), float(c.get("start") or 0)))
    kept = []
    for c in ordered:
        cs, ce = float(c["start"]), float(c["end"])
        cdur = max(1.0, ce - cs)
        dup = False
        for k in kept:
            ks, ke = float(k["start"]), float(k["end"])
            ov = min(ce, ke) - max(cs, ks)
            if ov > 0 and ov / min(cdur, max(1.0, ke - ks)) > 0.5:
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


def _strict_music(ctx):
    cfg = ctx.cfg
    return bool((cfg.get("topic") or {}).get("strict_music_filter", cfg.get("strict_music_filter", False)))


def _filter_raw_candidates(ctx, cands_dict, lines):
    """Filter raw chunk candidates by topic and music risk (soft penalty when non-strict) and deduplicate."""
    strict_music = _strict_music(ctx)
    max_mf = 0.25 if strict_music else 0.35
    out = []
    for key in sorted(cands_dict, key=lambda k: float(str(k).removeprefix("bf_"))):
        for c in cands_dict[key] or []:
            mf = music_frac(lines, c["start"], c["end"])
            if not c.get("on_topic", True) or mf > max_mf:
                ctx.log(f"  drop {hms(c['start'])}: music_risk={c.get('has_music_risk')} on_topic={c.get('on_topic', True)} music_captions={mf:.0%}")
                continue
            item = dict(c)
            if item.get("has_music_risk"):
                if strict_music or mf > 0.15:
                    ctx.log(f"  drop {hms(item['start'])}: music_risk=True strict={strict_music} music_captions={mf:.0%}")
                    continue
                item["score"] = max(1, int(item.get("score") or 5) - 1)
                item["soft_music_risk"] = True
                ctx.log(f"  soft music_risk penalty {hms(item['start'])}: score -> {item['score']} (music_captions={mf:.0%})")
            out.append(item)
    return dedupe_candidates(out)


def _grab_prescore_frame(vurl, t_pt, fp):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, t_pt):.2f}", "-i", vurl,
         "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", fp],
        check=True, timeout=45,
    )


def visual_prescore_candidates(ctx, allc, max_check=12):
    """Grab 3 quick frames per top candidate from the stream URL and ask the vision model to score visual entertainment."""
    tried = ctx.run.setdefault("dl_urls", {})
    pre_dir = f"{ctx.wdir}/prescore"
    os.makedirs(pre_dir, exist_ok=True)
    ranked = sorted(range(len(allc)), key=lambda i: -allc[i]["score"])[:max_check]
    working_url = None
    for idx in ranked:
        cd = allc[idx]
        s0, e0 = float(cd["start"]), float(cd["end"])
        ts_list = [min(e0 - 0.5, s0 + 2.0), (s0 + e0) / 2.0, max(s0 + 0.5, e0 - 3.0)]
        fr_paths = []
        try:
            fp0 = f"{pre_dir}/c{idx}_0.jpg"
            if not os.path.exists(fp0):
                if working_url:
                    _grab_prescore_frame(working_url, ts_list[0], fp0)
                else:
                    last_err = None
                    for cl in clients(ctx.cfg):
                        cached = tried.get(cl) if tried.get(cl) and time.time() - tried[cl].get("t", 0) < 3 * 3600 else None
                        urls = cached["u"] if cached else direct_urls(ctx, cl)
                        if not urls:
                            continue
                        try:
                            _grab_prescore_frame(urls[0], ts_list[0], fp0)
                            working_url = urls[0]
                            tried[cl] = {"u": urls, "t": time.time()}
                            ctx.save()
                            break
                        except Exception as ex:
                            last_err = ex
                            tried.pop(cl, None)
                    if not working_url:
                        raise last_err or RuntimeError("no working stream URL for prescore")
            fr_paths.append(fp0)
            for j, t_pt in enumerate(ts_list[1:], start=1):
                fp = f"{pre_dir}/c{idx}_{j}.jpg"
                if not os.path.exists(fp):
                    if not working_url:
                        for cl in clients(ctx.cfg):
                            cached = tried.get(cl) if tried.get(cl) and time.time() - tried[cl].get("t", 0) < 3 * 3600 else None
                            urls = cached["u"] if cached else direct_urls(ctx, cl)
                            if urls:
                                working_url = urls[0]
                                break
                    _grab_prescore_frame(working_url, t_pt, fp)
                fr_paths.append(fp)
            sheet = f"{pre_dir}/c{idx}_sheet.jpg"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", fr_paths[0], "-i", fr_paths[1], "-i", fr_paths[2],
                 "-filter_complex", "hstack=3", "-q:v", "4", sheet],
                check=True, timeout=30,
            )
            prompt = (
                f"These 3 frames (start, middle, end) are from a candidate short clip ({cd['why']}).\n"
                "Rate 1-10 how visually entertaining/chaotic/clear this clip looks on mobile (10 = big expressive face reaction, "
                "wild action, or clear visual payoff; 1-3 = static talking head staring at screen, dark/empty frame, menu, or boring driving).\n"
                'Reply with ONLY JSON: {"visual_score": 7, "note": "short 5-10 word description"}'
            )
            res = ctx.llm.chat_json(
                "visual_score", "You rate short-form video frames for visual retention. Answer only with JSON.",
                [{"type": "text", "text": prompt}, llmmod.image_part(sheet)],
                lambda o: {"visual_score": max(1, min(10, int(o["visual_score"]))), "note": str(o.get("note") or "")[:120]},
                schema=VISUAL_SCORE_SCHEMA, max_tokens=400,
            )
            cd["visual_score"] = res["visual_score"]
            cd["visual_note"] = res["note"]
        except Exception as ex:
            ctx.log(f"  prescore {hms(s0)} skipped: {ex}")
            if not working_url:
                break
            continue
    scored = [c for c in allc if c.get("visual_score") is not None]
    if scored:
        min_keep = max(ctx.cfg.get("min_clips", 2), ctx.n_clips)
        kept = [c for c in allc if c.get("visual_score") is None or c["visual_score"] > 3]
        if len(kept) >= min_keep:
            allc = kept
        allc.sort(key=lambda c: -(c["score"] * 0.6 + (c.get("visual_score") or c["score"]) * 0.4))
    return allc


def st_pick(ctx):
    cfg = ctx.cfg; v = ctx.run["vod"]; f = ctx.run["fetch"]
    lines = transcript_lines(f["json3"])
    if len(lines) < 50:
        raise RuntimeError("NO_TRANSCRIPT: transcript is nearly empty")
    tcs = timestamp_comments(f["info"], v.get("duration"))
    audio_prof = _load_fetch_json(f.get("audio_energy"))
    chat_data = _load_fetch_json(f.get("chat_bins"))
    chapters = f.get("chapters") or []
    ctx.log(f"  {len(lines)} transcript lines, {len(tcs)} timestamped comments"
            + (f", audio spikes={len((audio_prof or {}).get('spikes') or [])}" if audio_prof else "")
            + (f", chat msgs={(chat_data or {}).get('total_msgs', 0)}" if chat_data else ""))

    ann_lines = signals.annotate_transcript_lines(lines, audio_prof=audio_prof, chat_data=chat_data)
    span_s = cfg["llm"].get("chunk_minutes", 50) * 60
    vdur = v.get("duration") or (lines[-1][0] + 6.0)
    chunks = None
    if cfg.get("hotspot_mode", True) and vdur > span_s:
        hw_max = min(24, max(int(cfg.get("hotspot_max_windows", cfg.get("max_chunks", 20))), ctx.n_clips * 2))
        hw_win = float(cfg.get("hotspot_window_s", 240))
        chunks = signals.build_hotspot_windows(
            ann_lines, tcs, audio_prof=audio_prof, chat_data=chat_data, chapters=chapters,
            vod_dur=vdur, max_windows=hw_max, window_s=hw_win,
            max_prompt_tokens=cfg["llm"].get("max_prompt_tokens", 20000),
        )
        if chunks:
            ctx.log(f"  hotspot mode: scanning {len(chunks)} high-signal windows ({int(hw_win)}s) instead of full VOD")
    used_hotspot = bool(chunks)
    if not chunks:
        chunks = make_chunks(ctx, ann_lines, tcs, chapters=chapters)

    per_chunk_max = max(4, min(8, math.ceil((ctx.n_clips * 2) / max(1, len(chunks))) + 1))

    if ctx.args.force:
        ctx.run.pop("candidates_partial", None)
    cands = ctx.run.get("candidates_partial", {})
    for k, ch in enumerate(chunks):
        key = str(int(ch["start"]))
        if key in cands:
            continue
        prompt = chunk_prompt(ctx, ch, max_cands=per_chunk_max)
        ctx.log(f"  chunk {k + 1}/{len(chunks)} {hms(ch['start'])}-{hms(ch['end'])} ~{llmmod.est_tokens(prompt)} tokens")
        try:
            got = ctx.llm.chat_json("pick_chunk", sys_prompt(ctx), prompt, validate_chunk(ch, max_cands=per_chunk_max), schema=CHUNK_SCHEMA,
                                    mock_fn=mock_chunk(ch, lines, tcs, cfg["clip_target_s"], max_cands=per_chunk_max))
        except llmmod.LLMError as e:
            ctx.issue(f"chunk {hms(ch['start'])} skipped: {e}"); got = []
        cands[key] = got
        ctx.run["candidates_partial"] = cands; ctx.save()

    allc = _filter_raw_candidates(ctx, cands, lines)

    # Backfill from broader stream chunks when hotspot windows alone yielded too few candidates
    need_pool = max(ctx.n_clips * 2, 6)
    if used_hotspot and len(allc) < need_pool:
        reg_chunks = make_chunks(ctx, ann_lines, tcs, chapters=chapters)
        def _overlap_s(ch):
            return sum(max(0.0, min(ch["end"], w["end"]) - max(ch["start"], w["start"])) for w in chunks)
        backfill = sorted(reg_chunks, key=lambda ch: (_overlap_s(ch), -ch.get("heat", 0.0)))[:6]
        ctx.log(f"  hotspot backfill: {len(allc)}/{need_pool} candidates so far; scanning {len(backfill)} broader chunks")
        for k, ch in enumerate(backfill):
            key = f"bf_{int(ch['start'])}"
            if key in cands:
                continue
            prompt = chunk_prompt(ctx, ch, max_cands=4)
            ctx.log(f"  backfill {k + 1}/{len(backfill)} {hms(ch['start'])}-{hms(ch['end'])} ~{llmmod.est_tokens(prompt)} tokens")
            try:
                got = ctx.llm.chat_json("pick_chunk", sys_prompt(ctx), prompt, validate_chunk(ch, max_cands=4), schema=CHUNK_SCHEMA,
                                        mock_fn=mock_chunk(ch, lines, tcs, cfg["clip_target_s"], max_cands=4))
            except llmmod.LLMError as e:
                ctx.issue(f"backfill {hms(ch['start'])} skipped: {e}"); got = []
            cands[key] = got
            ctx.run["candidates_partial"] = cands; ctx.save()
        allc = _filter_raw_candidates(ctx, cands, lines)

    allc.sort(key=lambda c: -c["score"])
    min_score = int(cfg.get("min_candidate_score", 7))
    allc = filter_candidates_by_score(
        allc, min_score=min_score, min_keep=max(cfg.get("min_clips", 2), ctx.n_clips * 2), floor_score=5, log=ctx.log
    )
    allc = allc[:40]  # keep the final prompt small
    if cfg.get("visual_prescore", True) and not ctx.args.mock_llm and len(allc) > 1:
        try:
            allc = visual_prescore_candidates(ctx, allc, max_check=min(len(allc), max(ctx.n_clips * 2, 8), 12))
        except Exception as ex:
            ctx.log(f"  visual prescore skipped: {ex}")
    allc.sort(key=lambda c: c["start"])
    ctx.log(f"  {len(allc)} usable candidates")
    if not allc:
        raise RuntimeError("NO_MOMENTS: the model found no usable moments in this VOD")
    j_eff = cfg["llm"].get("judgment_reasoning_effort")
    batch_size = max(1, int(cfg.get("pick_final_batch_size", 6)))
    final_max_tokens = int(cfg["llm"].get("pick_final_max_tokens", max(int(cfg["llm"].get("max_tokens", 6000)), 12000)))
    max_mf = 0.25 if _strict_music(ctx) else 0.35
    picks = []; used_c = set()
    max_rounds = max(2, (ctx.n_clips + batch_size - 1) // batch_size + 1)
    for rnd in range(max_rounds):
        need = ctx.n_clips - len(picks)
        if need <= 0:
            break
        pool_idx = [i for i in range(len(allc)) if i not in used_c]
        if not pool_idx:
            break
        pool = [allc[i] for i in pool_idx]
        batch_n = min(need, batch_size, len(pool))
        try:
            got = ctx.llm.chat_json("pick_final", sys_prompt(ctx), final_prompt(ctx, pool, lines, batch_n, [p["title"] for p in picks]),
                                    validate_final(pool), schema=FINAL_SCHEMA, mock_fn=mock_final(pool, batch_n),
                                    max_tokens=final_max_tokens, reasoning_effort=j_eff)
        except llmmod.LLMError as e:
            ctx.issue(f"final ranking failed: {e}"); break
        before = len(picks)
        for g in got:
            gi = pool_idx[g["cand"]]
            if gi in used_c:
                continue
            s, e, fl = fit_duration(g["start"], g["end"], g["flash"], cfg, v.get("duration"))
            lo_, hi_ = min(s, fl if fl is not None else s), e
            if any(not (hi_ <= p["start"] or lo_ >= p["end"]) for p in picks):
                ctx.log(f"  drop overlapping pick {hms(s)}"); continue
            if music_frac(lines, s, e) > max_mf:
                continue
            title, note = clean_title(g["title"], [p["title"] for p in picks])
            picks.append({"start": s, "end": e, "flash": fl, "title": title, "title_note": note,
                          "hook": clean_hook(g["hook"], title), "desc": clean_desc(g["desc"]) or title + ".",
                          "tags": clean_tags(g["tags"], cfg), "why": allc[gi]["why"],
                          "visual_note": allc[gi].get("visual_note") or ""})
            used_c.add(gi)
            if len(picks) >= ctx.n_clips:
                break
        if len(picks) == before:
            break
    if not picks:
        raise RuntimeError("NO_MOMENTS: final ranking produced no valid clips")
    if len(picks) < ctx.n_clips:
        ctx.issue(f"Only {len(picks)} strong moments found (wanted {ctx.n_clips}).")
    picks.sort(key=lambda p: p["start"])
    for i, p in enumerate(picks):
        p["n"] = f"{i + 1:02d}"
    ctx.run["picks"] = picks
    if ctx.cfg.get("per_clip_trim", True):
        trim_picks(ctx, picks, f["json3"], audio_prof=audio_prof)
    if ctx.cfg.get("per_clip_titles", True):
        title_picks(ctx, picks, lines)
    for p in picks:
        ctx.log(f"  {p['n']} {hms(p['start'])}-{hms(p['end'])} flash={p['flash']} '{p['title']}' / {p['hook']}")


# ----------------------------------------------------------------------------- stage: download
def direct_urls(ctx, client):
    r = run_cmd(ytdlp_base(ctx.cfg, client) + ["-f", ctx.cfg["ytdlp"]["format"], "-g", ctx.run["vod"]["url"]], timeout=180, log=ctx.log)
    urls = [u for u in r.stdout.strip().splitlines() if u.startswith("http")]
    return urls if r.returncode == 0 and urls else None


def grab_section(ctx, lo, dur, out):
    """grab.sh approach (fast, exact): ffmpeg seeks directly on the stream URLs. Falls back to yt-dlp --download-sections."""
    tried = ctx.run.setdefault("dl_urls", {})
    for cl in clients(ctx.cfg):
        urls = tried.get(cl) if tried.get(cl, {}) and time.time() - tried[cl].get("t", 0) < 3 * 3600 else None
        urls = urls["u"] if urls else None
        if not urls:
            urls = direct_urls(ctx, cl)
            if not urls:
                continue
            tried[cl] = {"u": urls, "t": time.time()}; ctx.save()
        if len(urls) >= 2:
            inp = ["-ss", str(lo), "-i", urls[0], "-ss", str(lo), "-i", urls[1]]; mp = ["-map", "0:v:0", "-map", "1:a:0"]
        else:
            inp = ["-ss", str(lo), "-i", urls[0]]; mp = ["-map", "0:v:0", "-map", "0:a:0"]
        r = run_cmd(["ffmpeg", "-v", "error", "-y"] + inp + ["-t", str(dur)] + mp +
                    ["-c:v", "libx264", "-crf", "15", "-preset", "veryfast", "-c:a", "pcm_s16le", "-ar", "48000", out], timeout=1800, log=ctx.log)
        if r.returncode == 0 and section_ok(ctx, out, dur):
            return f"direct:{cl}"
        ctx.log(f"  direct grab via {cl} failed: {r.stderr.strip()[-300:]}")
        raise_if_cookies(r.stderr, ctx.cfg)
        tried.pop(cl, None)
    for cl in clients(ctx.cfg):
        tmp = out[:-4] + ".dl"
        for g in glob.glob(tmp + "*"):
            os.remove(g)
        r = run_cmd(ytdlp_base(ctx.cfg, cl) + ["-f", ctx.cfg["ytdlp"]["format"], "--download-sections", f"*{lo}-{lo + dur}",
                                               "--force-keyframes-at-cuts", "--merge-output-format", "mkv", "-o", tmp + ".%(ext)s",
                                               ctx.run["vod"]["url"]], timeout=2400, log=ctx.log)
        got = glob.glob(tmp + ".mkv") or glob.glob(tmp + ".*")
        if r.returncode == 0 and got:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", got[0], "-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264", "-crf", "15",
                            "-preset", "veryfast", "-c:a", "pcm_s16le", "-ar", "48000", out])
            for g in got:
                os.remove(g)
            if section_ok(ctx, out, dur):
                return f"sections:{cl}"
        ctx.log(f"  --download-sections via {cl} failed: {r.stderr.strip()[-300:]}")
        raise_if_cookies(r.stderr, ctx.cfg)
    return None


def section_ok(ctx, fp, want):
    if not os.path.exists(fp):
        return False
    vd, ad, ok = R.av_check(fp)
    ctx.log(f"  section {os.path.basename(fp)} video={vd:.2f} audio={ad:.2f} want={want:.0f}")
    return ok and vd >= min(want, 30) - 2


def st_download(ctx):
    pre = ytu.cookies_preflight(ctx.cfg)
    if pre:
        raise RuntimeError(pre)
    pad = ctx.cfg.get("section_pad_s", 60); sec = f"{ctx.wdir}/sections"; os.makedirs(sec, exist_ok=True)
    vdur = ctx.run["vod"].get("duration") or 10 ** 7
    for p in ctx.run["picks"]:
        if p.get("section") and os.path.exists(f"{sec}/{p['section']}"):
            continue
        first = min(p["start"], p["flash"]) if p["flash"] is not None else p["start"]
        lo = max(0, int(first - pad)); hi = min(vdur, int(max(p["end"], (p["flash"] or 0) + 1) + pad + 1))
        name = f"sec_{p['n']}_{lo}.mkv"; out = f"{sec}/{name}"
        ctx.log(f"  {p['n']}: downloading {hms(lo)}-{hms(hi)}")
        how = grab_section(ctx, lo, hi - lo, out)
        if not how:
            p["error"] = "download failed"; ctx.issue(f"clip {p['n']} '{p['title']}': download failed"); continue
        p["section"] = name; p["base"] = lo; p["dl"] = how
        segs = []
        if p["flash"] is not None:
            segs.append([round(p["flash"] - lo, 2), round(p["flash"] - lo + 1.0, 2)])
        segs.append([round(p["start"] - lo, 2), round(p["end"] - lo, 2)])
        p["segs"] = segs; ctx.save()
    if not any(p.get("section") for p in ctx.run["picks"]):
        raise RuntimeError("DOWNLOAD_FAILED: no section could be downloaded (YouTube block? update yt-dlp, or run: clips cookies)")


# ----------------------------------------------------------------------------- stage: layout
def frame_at(src, t, out, w=None):
    vf = ["-vf", f"scale={w}:-2"] if w else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, t):.2f}", "-i", src, "-frames:v", "1"] + vf + ["-q:v", "3", out], check=True)
    return out


def yunet_faces(ctx, img):
    try:
        import cv2
    except ImportError:
        return []
    im = cv2.imread(img)
    if im is None or not os.path.exists(ctx.yunet):
        return []
    h, w = im.shape[:2]
    det = cv2.FaceDetectorYN.create(ctx.yunet, "", (w, h), 0.6)
    _, faces = det.detect(im)
    return [[int(f[0]), int(f[1]), int(f[2]), int(f[3]), round(float(f[-1]), 2)] for f in (faces if faces is not None else [])]


def load_layouts(ctx):
    if not os.path.exists(ctx.layouts_path):
        return {}
    with open(ctx.layouts_path) as f:
        return json.load(f)


def scaled_default(ctx, W, H):
    d = load_layouts(ctx).get(ctx.run.get("creator", ""))
    if not d or not d.get("cam"):
        return None
    k = W / d.get("src_w", 1920); kh = H / d.get("src_h", 1080)
    return {"layout": d.get("layout", "split"), "cam": [int(d["cam"][0] * k), int(d["cam"][1] * kh), int(d["cam"][2] * k), int(d["cam"][3] * kh)],
            "game_center_x": int(d["game_center_x"] * k) if d.get("game_center_x") else None, "source": "creator default"}


def heuristic_layout(faces, W, H):
    if not faces:
        return {"layout": "face", "cam": None, "game_center_x": None, "source": "heuristic(no face)"}
    f = max(faces, key=lambda f: f[2] * f[3])
    if f[2] > 0.12 * W:
        return {"layout": "face", "cam": None, "game_center_x": None, "source": "heuristic(big face)"}
    fx, fy = f[0] + f[2] / 2, f[1] + f[3] / 2
    cw = min(W * 0.3, f[2] * 4.5); ch = cw * 9 / 16
    cx = max(0, min(W - cw, fx - cw / 2)); cy = max(0, min(H - ch, fy - ch / 2))
    return {"layout": "split", "cam": [int(cx), int(cy), int(cw), int(ch)], "game_center_x": None, "source": "heuristic(face box)"}


LAYOUT_SCHEMA = {"type": "object", "properties": {"layout": {"type": "string", "enum": ["split", "face"]},
                 "cam": {"type": ["array", "null"], "items": {"type": "integer"}}, "game_center_x": {"type": ["integer", "null"]},
                 "notes": {"type": "string"}}, "required": ["layout", "cam", "game_center_x", "notes"]}


def validate_layout(W, H, sw, faces_src, real_face=True):
    k = W / sw

    def v(obj):
        lay = obj.get("layout")
        if lay not in ("split", "face"):
            raise ValueError('layout must be "split" or "face"')
        gcx = obj.get("game_center_x")
        gcx = int(float(gcx) * k) if isinstance(gcx, (int, float)) and 0 < float(gcx) * k < W else None
        if lay == "face":
            return {"layout": "face", "cam": None, "game_center_x": gcx, "source": "model"}
        cam = obj.get("cam")
        if not (isinstance(cam, list) and len(cam) == 4):
            raise ValueError("split layout needs cam [x,y,w,h]")
        x, y, w, h = [float(c) * k for c in cam]
        if w <= 0 or h <= 0 or x < -4 or y < -4 or x + w > W + 8 or y + h > H + 8:
            raise ValueError(f"cam box {cam} is outside the {sw}px-wide image")
        area = w * h / (W * H); asp = w / h
        if not (0.01 <= area <= 0.45):
            raise ValueError(f"cam box covers {area:.0%} of the frame; a facecam is usually 2-40%")
        if not (0.75 <= asp <= 2.6):
            raise ValueError(f"cam box aspect {asp:.2f} is implausible for a webcam")
        if faces_src and real_face:
            inside = any(x - 10 <= f[0] + f[2] / 2 <= x + w + 10 and y - 10 <= f[1] + f[3] / 2 <= y + h + 10 for f in faces_src)
            if not inside:
                raise ValueError("no detected face falls inside that cam box; re-check where the webcam overlay is")
        x = max(0, x); y = max(0, y); w = min(w, W - x); h = min(h, H - y)
        return {"layout": "split", "cam": [int(x), int(y), int(w), int(h)], "game_center_x": gcx, "source": "model"}
    return v


def st_layout(ctx):
    sec = f"{ctx.wdir}/sections"; fr = f"{ctx.wdir}/frames"; os.makedirs(fr, exist_ok=True)
    accepted = []
    mode = layout_mode(ctx)
    ctx.log(f"  layout mode: {mode}")
    for p in ctx.run["picks"]:
        if not p.get("section"):
            continue
        if p.get("layout") and not ctx.args.force:
            if p["layout"].get("cam"):
                accepted.append(p["layout"])
            continue
        src = f"{sec}/{p['section']}"; W, H = R.probe_wh(src)
        invalidate_render(p)  # recomputing the layout (layout --force): the old render is stale
        if mode != "auto":  # forced for every clip: no model call needed
            lay = {"layout": mode, "cam": None, "game_center_x": None, "source": f"--layout {mode}", "src_w": W, "src_h": H}
            p["layout"] = lay; ctx.log(f"  {p['n']}: layout={mode} (forced)"); ctx.save()
            continue
        cc = creator_cfg(ctx)
        if cc.get("facecam") == "avatar" and cc.get("avatar_box"):
            # avatar streamers sit in a fixed spot; a face detector / webcam check can't find a cartoon peanut
            bw, bh = cc.get("avatar_src", [1920, 1080]); k, kh = W / bw, H / bh
            b = cc["avatar_box"]
            lay = {"layout": "avatar", "cam": [int(b[0] * k), int(b[1] * kh), int(b[2] * k), int(b[3] * kh)],
                   "game_center_x": None, "source": "creator avatar_box", "src_w": W, "src_h": H}
            p["layout"] = lay; ctx.log(f"  {p['n']}: avatar cam={lay['cam']} via creator avatar_box"); ctx.save()
            continue
        s0, e0 = p["segs"][-1]
        t_mid = (s0 + e0) / 2
        full = frame_at(src, t_mid, f"{fr}/{p['n']}_full.jpg")
        faces = yunet_faces(ctx, full)
        for extra in (s0 + 2, e0 - 3):  # more detections = better sanity check
            faces += yunet_faces(ctx, frame_at(src, extra, f"{fr}/{p['n']}_{int(extra)}.jpg"))
        sw = 1280
        small = frame_at(src, t_mid, f"{fr}/{p['n']}_llm.jpg", w=sw); sh = int(round(sw * H / W / 2) * 2)
        faces_small = [[int(f[0] * sw / W), int(f[1] * sw / W), int(f[2] * sw / W), int(f[3] * sw / W)] for f in faces]
        prompt = (f"This is a {sw}x{sh} frame from a livestream of a video game. Decide the vertical-video layout.\n"
                  f"- If the streamer's webcam is a small overlay box on top of gameplay, answer layout \"split\" and give the webcam "
                  f"overlay rectangle as cam [x, y, width, height] in pixels of THIS image (include the whole webcam box, not just the face).\n"
                  f"- If the frame is mostly the streamer's camera (no gameplay, or the cam is full-screen), answer layout \"face\" and cam null.\n"
                  f"- game_center_x: x pixel of the most important gameplay action (for cropping), or null for the centre. The gameplay crop is "
                  f"a tall slice about 45% of the width, so choose a centre whose slice avoids chat boxes, alerts, donation pop-ups and the webcam.\n"
                  f"A face detector found faces at [x,y,w,h]: {faces_small or 'none'} (may include faces in the game).\n"
                  'Reply with ONLY JSON: {"layout":"split","cam":[x,y,w,h],"game_center_x":640,"notes":"short"}')
        fallback = scaled_default(ctx, W, H) or heuristic_layout(faces, W, H)

        def mock_fn(fb=fallback):
            if fb.get("cam"):
                return {"layout": "split", "cam": [int(c * sw / W) for c in fb["cam"]], "game_center_x": None, "notes": "mock"}
            return {"layout": "face", "cam": None, "game_center_x": None, "notes": "mock"}
        try:
            lay = ctx.llm.chat_json("layout", "You analyse livestream video frames. Answer only with JSON.",
                                    [{"type": "text", "text": prompt}, llmmod.image_part(small)],
                                    validate_layout(W, H, sw, faces, creator_cfg(ctx).get("facecam", "real") == "real"), schema=LAYOUT_SCHEMA, mock_fn=mock_fn, max_tokens=2500)
        except llmmod.LLMError as e:
            ctx.log(f"  {p['n']}: layout model failed ({e}); using {fallback['source']}")
            lay = fallback
        lay = auto_layout(ctx, lay, faces, W)
        lay["src_w"], lay["src_h"] = W, H
        p["layout"] = lay
        ctx.log(f"  {p['n']}: layout={lay['layout']} cam={lay.get('cam')} via {lay['source']} (faces found: {len(faces)})")
        if lay.get("cam"):
            accepted.append(lay)
        ctx.save()
    # remember this creator's usual facecam as tomorrow's fallback
    model_cams = [l for l in accepted if l.get("source") == "model" and l.get("cam")]
    if model_cams and not ctx.args.mock_llm and ctx.run.get("creator") and ctx.run["creator"] != "other":
        import statistics
        cam = [int(statistics.median(l["cam"][i] for l in model_cams)) for i in range(4)]
        L = load_layouts(ctx)
        L[ctx.run["creator"]] = {"layout": "split", "cam": cam, "src_w": model_cams[0]["src_w"], "src_h": model_cams[0]["src_h"],
                                 "updated": ctx.run_id}
        with open(ctx.layouts_path, "w") as f:
            json.dump(L, f, indent=1)


def creator_cfg(ctx):
    return next((c for c in ctx.cfg["creators"] if c["key"] == ctx.run.get("creator")), {})


# ----------------------------------------------------------------------------- stage: render
def clip_spec(p, layout_override=None):
    lay = layout_override or p.get("layout") or {"layout": "face"}
    c = {"n": p["n"], "title": p["title"], "hook": p["hook"], "src": p["section"], "segs": p["segs"], "layout": lay["layout"]}
    if lay["layout"] in ("split", "avatar"):
        c["cam"] = lay["cam"]; c["game_center_x"] = lay.get("game_center_x")
    return c


def fonts(ctx):
    return R.find_fonts_dir(ctx.cfg.get("fonts_dir", "auto"), ctx.cfg.get("font_name", "Anton"))


def st_render(ctx):
    fd = fonts(ctx)
    for p in ctx.run["picks"]:
        if not p.get("section") or (p.get("render") and os.path.exists(p["render"]["out"]) and not ctx.args.force):
            continue
        ctx.log(f"  render {p['n']} {p['title']}")
        try:
            p["render"] = R.render_clip(clip_spec(p), f"{ctx.wdir}/sections", f"{ctx.wdir}/clips", f"{ctx.wdir}/out", ctx.cfg, fd,
                                        ctx.yunet, log=ctx.log, force=ctx.args.force)
            p.pop("error", None)
        except Exception as e:
            p["error"] = str(e)[:500]; ctx.issue(f"clip {p['n']} render failed: {str(e)[:200]}")
        ctx.save()


# ----------------------------------------------------------------------------- stage: qa
def probe_spec(fp, cfg):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,profile,width,height,pix_fmt,sample_rate:format=duration",
                        "-of", "json", fp], capture_output=True, text=True)
    j = json.loads(r.stdout or "{}"); errs = []
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), {})
    if (v.get("width"), v.get("height")) != (1080, 1920): errs.append(f"size {v.get('width')}x{v.get('height')}")
    if v.get("codec_name") != "h264" or "High" not in (v.get("profile") or ""): errs.append(f"video {v.get('codec_name')} {v.get('profile')}")
    if v.get("pix_fmt") != "yuv420p": errs.append(f"pix_fmt {v.get('pix_fmt')}")
    if a.get("codec_name") != "aac" or a.get("sample_rate") != "48000": errs.append(f"audio {a.get('codec_name')} {a.get('sample_rate')}")
    d = float(j.get("format", {}).get("duration") or 0)
    if not (cfg["clip_min_s"] - 1.5 <= d <= cfg["clip_max_s"] + 1.5): errs.append(f"duration {d:.1f}s")
    with open(fp, "rb") as f:
        head = f.read(1 << 16)
    mo, md = head.find(b"moov"), head.find(b"mdat")
    if mo < 0 or (0 <= md < mo): errs.append("not faststart")
    vd, ad, ok = R.av_check(fp)
    if not ok: errs.append(f"A/V length video={vd:.2f} audio={ad:.2f}")
    return errs, d


QA_SCHEMA = {"type": "object", "properties": {"pass": {"type": "boolean"}, "face_visible": {"type": "boolean"},
             "hook_readable": {"type": "boolean"}, "nothing_covered": {"type": "boolean"}, "issues": {"type": "array", "items": {"type": "string"}}},
             "required": ["pass", "face_visible", "hook_readable", "nothing_covered", "issues"]}


def validate_qa(obj):
    if not isinstance(obj.get("pass"), bool):
        raise ValueError('"pass" must be true or false')
    return {"pass": obj["pass"], "issues": [str(x)[:200] for x in (obj.get("issues") or [])][:5],
            "face_visible": obj.get("face_visible", True), "hook_readable": obj.get("hook_readable", True)}


def qa_one(ctx, p):
    out = p["render"]["out"]; qd = f"{ctx.wdir}/qa"; os.makedirs(qd, exist_ok=True)
    errs, d = probe_spec(out, ctx.cfg)
    fr = [frame_at(out, t, f"{qd}/{p['n']}_{i}.jpg", w=360) for i, t in enumerate((0.0, 1.0, d / 2))]
    sheet = f"{qd}/{p['n']}_sheet.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", fr[0], "-i", fr[1], "-i", fr[2], "-filter_complex", "hstack=3", "-q:v", "3", sheet], check=True)
    vis = {"pass": True, "issues": []}
    if ctx.cfg.get("qa", {}).get("use_vision", True):
        prompt = (f"These are 3 frames (at 0s, 1s and the middle) of a vertical short clip, side by side. The top text should read: \"{p['hook']}\".\n"
                  "Check: is a person's face or the key action clearly in frame (not cut off)? Is the top hook text fully readable? "
                  "Do the captions or hook cover any face? Is any frame black, frozen or garbled?\n"
                  'Reply with ONLY JSON: {"pass":true,"face_visible":true,"hook_readable":true,"nothing_covered":true,"issues":[]}')
        lay_name = (p.get("layout") or {}).get("layout")
        if lay_name == "blur":
            prompt = (f"These are 3 frames (at 0s, 1s and the middle) of a vertical short clip, side by side. The full horizontal video is shown "
                      f"in the middle of the frame over a blurred, darkened copy of itself. The text above the video should read: \"{p['hook']}\"; "
                      "captions appear below it.\n"
                      "Check: is the centred video complete (not cut off or distorted)? Is the hook text fully readable? Do the captions cover the "
                      "main subject? Is any frame black, frozen or garbled? A person's face is NOT required (the video may show cars or scenery).\n"
                      'Reply with ONLY JSON: {"pass":true,"face_visible":true,"hook_readable":true,"nothing_covered":true,"issues":[]}')
        elif lay_name == "smart":
            prompt = (f"These are 3 frames (at 0s, 1s and the middle) of a vertical short clip, side by side, cropped dynamically to follow the main action. "
                      f"The top text should read: \"{p['hook']}\".\n"
                      "Check: is the main subject or action clearly framed horizontally (not awkwardly cropped out)? Is the top hook text fully readable? "
                      "Do captions cover the key action? Is any frame black, frozen or garbled? A person's face is NOT required (the video may show cars, games, or scenery).\n"
                      'Reply with ONLY JSON: {"pass":true,"face_visible":true,"hook_readable":true,"nothing_covered":true,"issues":[]}')
        mock_pass = not (ctx.args.mock_llm and p["n"] == "02" and not p.get("qa_retried"))  # mock: fail clip 02 once to test re-render
        try:
            vis = ctx.llm.chat_json("qa", "You are a meticulous video QA reviewer. Answer only with JSON.",
                                    [{"type": "text", "text": prompt}, llmmod.image_part(sheet)], validate_qa, schema=QA_SCHEMA,
                                    mock_fn=lambda: {"pass": mock_pass, "face_visible": mock_pass, "hook_readable": True,
                                                     "nothing_covered": True, "issues": [] if mock_pass else ["mock: face cut off"]}, max_tokens=2000)
        except llmmod.LLMError as e:
            vis = {"pass": True, "issues": [f"vision QA unavailable: {str(e)[:120]}"]}
    return errs, vis


def st_qa(ctx):
    try:
        tlines = transcript_lines(ctx.run["fetch"]["json3"])
    except Exception:
        tlines = None
    for p in ctx.run["picks"]:
        if not p.get("render") or p.get("qa", {}).get("done") and not ctx.args.force:
            continue
        errs, vis = qa_one(ctx, p)
        ctx.log(f"  qa {p['n']}: spec={'ok' if not errs else errs} vision={'pass' if vis['pass'] else vis['issues']}")
        if (errs or not vis["pass"]) and ctx.cfg.get("qa", {}).get("rerender_on_fail", True) and not p.get("qa_retried"):
            lay = p.get("layout") or {}
            cur = lay.get("layout") or "face"
            W, H = lay.get("src_w", 1920), lay.get("src_h", 1080)
            if cur in ("split", "avatar"):
                alt = {"layout": "face", "cam": None}
            elif cur == "smart":
                alt = {"layout": "blur", "cam": None}
            elif cur in ("blur", "crop"):
                alt = None
            else:
                alt = scaled_default(ctx, W, H)
            if alt and not errs:
                ctx.log(f"  {p['n']}: re-rendering with layout {alt['layout']}")
                p["qa_first_issues"] = vis.get("issues", [])
                p["qa_retried"] = True
                try:
                    p["render"] = R.render_clip(clip_spec(p, alt), f"{ctx.wdir}/sections", f"{ctx.wdir}/clips", f"{ctx.wdir}/out",
                                                ctx.cfg, fonts(ctx), ctx.yunet, log=ctx.log, force=True)
                    p["layout"] = {**alt, "src_w": W, "src_h": H, "source": "qa-fallback"}
                    errs, vis = qa_one(ctx, p)
                    ctx.issue(f"clip {p['n']} re-rendered with {alt['layout']} layout after QA flagged: {'; '.join(p.get('qa_first_issues', [])) or 'visual check'}")
                    ctx.log(f"  qa {p['n']} (2nd): spec={'ok' if not errs else errs} vision={'pass' if vis['pass'] else vis['issues']}")
                except Exception as e:
                    errs = errs + [f"re-render failed: {e}"]
        tflags = []
        if tlines is not None and not ctx.args.mock_llm:
            tflags = ungrounded_terms(ctx, p, tlines, [p["title"], p["hook"], p["desc"]])
            if tflags:
                ctx.issue(f"clip {p['n']} '{p['title']}' names terms not in the clip transcript or video title: {', '.join(tflags)}")
        p["qa"] = {"done": True, "spec_errors": errs, "vision": vis, "title_flags": tflags}
        if errs:
            ctx.issue(f"clip {p['n']} '{p['title']}' spec problem: {', '.join(errs)}")
        elif not vis["pass"]:
            ctx.issue(f"clip {p['n']} '{p['title']}' QA flagged: {'; '.join(vis['issues']) or 'failed visual check'}")
        ctx.save()


# ----------------------------------------------------------------------------- stage: thumbnail
def _effective_thumbnail_cfg(ctx):
    cfg_copy = dict(ctx.cfg)
    ov_mode = getattr(ctx.args, "thumb_mode", None) or (ctx.run.get("overrides") or {}).get("thumb_mode")
    if ov_mode:
        cfg_copy["thumbnail"] = {**(ctx.cfg.get("thumbnail") or {}), "mode": ov_mode}
    return TH.resolve_thumbnail_cfg(cfg_copy), cfg_copy


def st_thumbnail(ctx):
    tcfg, eff_cfg = _effective_thumbnail_cfg(ctx)
    if not tcfg["enabled"] or tcfg["mode"] == "off":
        ctx.log(f"  thumbnails disabled (enabled={tcfg['enabled']}, mode={tcfg['mode']})")
        return

    only_raw = getattr(ctx.args, "only", None)
    only = {x.strip().zfill(2) for x in only_raw.split(",") if x.strip()} if only_raw else None
    fd = fonts(ctx)
    clips_dir = os.path.join(ctx.wdir, "clips")
    out_dir = os.path.join(ctx.wdir, "out")
    os.makedirs(out_dir, exist_ok=True)
    yt_cfg = YT.resolve_youtube_cfg(ctx.cfg, ctx.root)
    q_data = YQ.load_queue(yt_cfg["queue_path"]) if ctx.args.cmd == "thumbnail" else None
    q_dirty = False

    for p in ctx.run["picks"]:
        clip_n = str(p.get("n") or "").zfill(2)
        if only and clip_n not in only:
            continue
        r_out = (p.get("render") or {}).get("out")
        if not r_out or not os.path.exists(r_out) or (p.get("qa") or {}).get("spec_errors"):
            continue
        cur_th = p.get("thumbnail") if isinstance(p.get("thumbnail"), dict) else None
        if (
            cur_th
            and cur_th.get("out")
            and os.path.exists(cur_th["out"])
            and cur_th.get("mode") == tcfg["mode"]
            and not ctx.args.force
        ):
            continue

        out_jpg = os.path.join(out_dir, f"{p['title']}.jpg")
        cand_dir = os.path.join(ctx.wdir, "thumbs", clip_n)
        cut_path = os.path.join(clips_dir, f"{clip_n}.cut.mkv")
        ctx.log(f"  thumbnail {clip_n} '{p['title']}' (mode={tcfg['mode']})")
        try:
            meta = TH.generate_clip_thumbnail(
                out_path=out_jpg,
                cand_dir=cand_dir,
                video_path=r_out,
                cut_path=cut_path if os.path.exists(cut_path) else None,
                layout=p.get("layout"),
                clips_dir=clips_dir if os.path.isdir(clips_dir) else None,
                clip_n=clip_n,
                title=p.get("title_note") or p.get("title") or "",
                hook=p.get("hook") or "",
                desc=p.get("desc") or "",
                story=p.get("story") or p.get("why") or "",
                thumb_options=p.get("thumb_options") or [],
                cfg=eff_cfg,
                yunet=ctx.yunet,
                fonts_dir=fd,
                llm_client=ctx.llm if tcfg["use_vision"] else None,
                has_flash=p.get("flash") is not None,
                force_extract=bool(ctx.args.force),
                log=ctx.log,
            )
            p["thumbnail"] = meta
            ctx.log(
                f"    saved {os.path.basename(out_jpg)} [cand {meta['selected_idx']} @ {meta['t']:.1f}s, "
                f"comp={meta.get('composition')}, src={meta['source']}, pos={meta['text_position']}, {meta['file_size'] // 1024} KB]"
                + (f" text={meta['headline']!r}" if meta.get("headline") else "")
            )
            if ctx.args.cmd == "thumbnail":
                deliv_to = ctx.run.get("delivered_to")
                if deliv_to and os.path.isdir(deliv_to):
                    deliv_mp4 = YQ._find_delivered_mp4(ctx.run, p)
                    dest_jpg = (os.path.splitext(deliv_mp4)[0] + ".jpg") if deliv_mp4 else os.path.join(deliv_to, f"{p['title']}.jpg")
                    shutil.copy2(out_jpg, dest_jpg)
                    if q_data is not None:
                        item_id = f"{ctx.run_id}:{clip_n}"
                        hit = next((it for it in q_data.get("items", []) if it.get("id") == item_id), None)
                        if hit:
                            hit["thumb_path"] = dest_jpg
                            hit["thumb_fallback_path"] = out_jpg
                            hit["thumbnail"] = {
                                k: v for k, v in meta.items()
                                if k in ("mode", "composition", "focal_x", "source", "selected_idx", "t", "headline", "text_position", "accent_color", "reason", "file_size", "updated_at")
                            }
                            q_dirty = True
        except Exception as e:
            ctx.issue(f"clip {clip_n} thumbnail failed: {str(e)[:200]}")
        ctx.save()

    if q_dirty and q_data is not None:
        YQ.save_queue(yt_cfg["queue_path"], q_data)


# ----------------------------------------------------------------------------- stage: deliver
def descriptions_text(picks):
    blocks = []
    for p in picks:
        b = f"{p['title']}\n{p['desc']}\n{' '.join(p['tags'])}"
        if p.get("title_note"):
            b += f"\n(Add ? to the end of the title when posting: {p['title_note']})"
        blocks.append(b)
    return "\n\n".join(blocks) + "\n"


def output_dir(ctx):
    if ctx.run.get("delivered_to"):
        return ctx.run["delivered_to"]
    root = ctx.cfg["output_root"]; base = ctx.run["date"]
    manual = bool(ctx.run.get("manual"))
    if manual:
        base = f"{base} - MANUAL"
    m = re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:-manual)?-(\d+)", ctx.run_id)
    k = int(m.group(1)) if m else 1
    while True:
        d = os.path.join(root, base if k == 1 else (f"{base} {k}" if manual else f"{base}-{k}"))
        if not os.path.exists(d) or not os.listdir(d):
            return d
        k += 1


def notify(title, msg):
    if sys.platform == "darwin":
        subprocess.run([
            "osascript",
            "-e", "on run argv",
            "-e", "display notification (item 1 of argv) with title (item 2 of argv)",
            "-e", "end run",
            "--", str(msg)[:200], str(title)[:100],
        ], capture_output=True)


def st_deliver(ctx):
    good = [p for p in ctx.run["picks"] if p.get("render") and os.path.exists(p["render"]["out"]) and not p.get("qa", {}).get("spec_errors")]
    if not good:
        raise RuntimeError("NOTHING_TO_DELIVER: no clip rendered and passed spec checks")
    yt_cfg = YT.resolve_youtube_cfg(ctx.cfg, ctx.root)
    use_managed = (
        bool(yt_cfg.get("managed_storage", True))
        and not ctx.args.mock_llm
        and not getattr(ctx.args, "output_root", None)
    )
    good.sort(key=lambda p: int(p["n"]) if str(p["n"]).isdigit() else 0)
    keep = {p["title"] for p in good}

    if use_managed:
        od = os.path.join(yt_cfg["staging_dir"], ctx.run_id)
        os.makedirs(od, exist_ok=True)
        for old in ctx.run.get("delivered") or []:
            if old not in keep:
                for ext in (".mp4", ".jpg"):
                    old_p = os.path.join(od, f"{old}{ext}")
                    if os.path.exists(old_p):
                        os.remove(old_p); ctx.log(f"  removed stale staged file: {old}{ext}")
        for p in good:
            shutil.copy2(p["render"]["out"], os.path.join(od, os.path.basename(p["render"]["out"])))
            t_out = (p.get("thumbnail") or {}).get("out")
            if t_out and os.path.isfile(t_out):
                shutil.copy2(t_out, os.path.join(od, f"{p['title']}.jpg"))
        ctx.run["batches"] = 0
        ctx.run["delivered_to"] = od
        ctx.run["delivered"] = [p["title"] for p in good]
        ctx.run["managed_storage"] = True
        bs = 0
    else:
        if ctx.run.get("managed_storage"):
            ctx.run.pop("delivered_to", None)
            ctx.run.pop("managed_storage", None)
        od = output_dir(ctx); os.makedirs(od, exist_ok=True)
        for old in ctx.run.get("delivered") or []:  # a re-title/re-render renames files: remove the previous delivery's stale copies
            if old not in keep:
                for root, _, fs in os.walk(od):
                    for ext in (".mp4", ".jpg"):
                        if f"{old}{ext}" in fs:
                            os.remove(os.path.join(root, f"{old}{ext}")); ctx.log(f"  removed stale delivered file: {old}{ext}")
        bs = int(ctx.cfg.get("deliver_batch_size", 5) or 0)
        batches = [good[i:i + bs] for i in range(0, len(good), bs)] if bs > 0 else [good]
        for bi, batch in enumerate(batches, 1):
            bd = os.path.join(od, f"Batch {bi}") if bs > 0 else od
            os.makedirs(bd, exist_ok=True)
            for p in batch:
                shutil.copy2(p["render"]["out"], os.path.join(bd, os.path.basename(p["render"]["out"])))
                t_out = (p.get("thumbnail") or {}).get("out")
                if t_out and os.path.isfile(t_out):
                    shutil.copy2(t_out, os.path.join(bd, f"{p['title']}.jpg"))
            with open(os.path.join(bd, "Descriptions & Hashtags.txt"), "w") as f:
                f.write(descriptions_text(batch))
        ctx.run["batches"] = len(batches) if bs > 0 else 0
        ctx.run["delivered_to"] = od; ctx.run["delivered"] = [p["title"] for p in good]

    v = ctx.run["vod"]
    if ctx.args.mock_llm:
        ctx.log("  (mock run: not recording the VOD in used_videos.txt)")
    elif v["id"] not in {r["id"] for r in read_used(ctx)}:
        with open(ctx.used_path, "a") as f:
            kind = ctx.run.get('creator', 'other')
            if ctx.run.get("manual"):
                kind = f"manual-{kind}"  # tag manual runs in used_videos.txt
            f.write(f"{v['id']} {kind} {ctx.run['date']}\n")
    loc_label = f"Managed staging: {od}" if use_managed else f"Folder: {od}"
    summ = [f"# Clips {ctx.run_id}", loc_label, f"Source VOD: {v['url']} ({v.get('title')})", f"Clips: {len(good)}" + (f" in {ctx.run['batches']} batch folders of {bs}" if ctx.run.get("batches") else "")]
    summ += [f"- {p['title']}" for p in good]
    summ += [f"Issues: {'; '.join(ctx.run['issues']) or 'none'}", "Space the posts out across the day."]
    with open(f"{ctx.root}/logs/{ctx.run_id}.summary.md", "w") as f:
        f.write("\n".join(summ) + "\n")
    ctx.log("\n".join(summ))
    if ctx.cfg.get("notify", True):
        if use_managed:
            notify("Clips queued", f"{len(good)} clip(s) staged for YouTube upload")
        else:
            notify("Clips ready", f"{len(good)} clips in {od}")
    if not ctx.args.mock_llm and yt_cfg.get("auto_enqueue", True):
        eq = YQ.enqueue_run_clips(ctx.root, ctx.run, yt_cfg)
        summary = YQ.plan_upload_batches(YQ.load_queue(yt_cfg["queue_path"]), yt_cfg)
        qu = summary["quota"]
        ctx.log(
            f"  upload queue: +{eq['added']} added, {eq['updated']} updated "
            f"({eq['total_pending']} pending; {qu['remaining_today']}/{qu['daily_limit']} slots left today)"
        )
        ctx.log(f"  {summary['instruction']}")


# ----------------------------------------------------------------------------- stage: upload (YouTube Shorts)
def _clip_mp4_path(ctx, pick):
    """Locate rendered MP4 for a pick in work/out or delivered output folder."""
    r_out = (pick.get("render") or {}).get("out")
    if r_out and os.path.exists(r_out):
        return r_out
    delivered_to = ctx.run.get("delivered_to")
    title = pick.get("title")
    if delivered_to and title and os.path.isdir(delivered_to):
        direct = os.path.join(delivered_to, f"{title}.mp4")
        if os.path.exists(direct):
            return direct
        for root, _, files in os.walk(delivered_to):
            if f"{title}.mp4" in files:
                return os.path.join(root, f"{title}.mp4")
    return None


def st_upload(ctx):
    picks = ctx.run.get("picks") or []
    eligible = []
    for p in picks:
        if not p.get("render") or p.get("qa", {}).get("spec_errors"):
            continue
        mp4 = _clip_mp4_path(ctx, p)
        if mp4:
            eligible.append((p, mp4))
    if not eligible:
        raise RuntimeError("NOTHING_TO_UPLOAD: no rendered clip passed spec checks")

    eligible.sort(key=lambda item: int(item[0]["n"]) if str(item[0].get("n", "")).isdigit() else 0)
    only_raw = getattr(ctx.args, "only", None)
    only = set(x.strip().zfill(2) for x in only_raw.split(",") if x.strip()) if only_raw else None
    targets = [(p, m) for p, m in eligible if not only or str(p.get("n", "")).zfill(2) in only]
    if not targets:
        raise RuntimeError(f"NOTHING_TO_UPLOAD: no eligible clips matched --only {only_raw}")

    yt_cfg = YT.resolve_youtube_cfg(ctx.cfg, ctx.root)
    force = bool(getattr(ctx.args, "force", False))
    dry_run = bool(getattr(ctx.args, "upload_dry_run", False))

    eq = YQ.enqueue_run_clips(ctx.root, ctx.run, yt_cfg, only=only, force=force)
    if eq["added"] or eq["updated"]:
        ctx.log(f"  queue synced: +{eq['added']} added, {eq['updated']} updated ({eq['total_pending']} pending total)")

    auto_drain_all = (ctx.args.cmd == "all" and yt_cfg.get("auto_drain_on_all", True) and not only)
    run_id_filter = None if auto_drain_all else ctx.run_id
    only_filter = None if auto_drain_all else only

    res = YQ.drain_queue(
        ctx.cfg,
        ctx.root,
        run_id_filter=run_id_filter,
        only_filter=only_filter,
        max_count=getattr(ctx.args, "max_uploads", None),
        privacy_override=getattr(ctx.args, "privacy", None),
        category_override=getattr(ctx.args, "category", None),
        schedule_hours_override=getattr(ctx.args, "schedule_hours", None),
        order_override=getattr(ctx.args, "queue_order", None),
        dry_run=dry_run,
        ignore_paused=(ctx.args.cmd == "upload"),
        force_reupload=force,
        log=ctx.log,
    )

    if dry_run:
        return False

    # Mirror any uploads back onto ctx.run in memory before run_stage calls ctx.save()
    by_clip = {
        str(it.get("clip_n") or "").zfill(2): it["youtube"]
        for it in (res.get("uploaded_items") or [])
        if it.get("run_id") == ctx.run_id and it.get("youtube")
    }
    if by_clip:
        for p in picks:
            cn = str(p.get("n") or "").zfill(2)
            if cn in by_clip:
                p["youtube"] = by_clip[cn]
    elif force:
        for p, _ in targets:
            p.pop("youtube", None)
    ctx.run["uploaded"] = [p["youtube"] for p, _ in eligible if (p.get("youtube") or {}).get("video_id")]
    ctx.save()

    if ctx.cfg.get("notify", True) and res.get("uploaded_count", 0) > 0:
        bid = (res.get("batch") or {}).get("batch_id") or ""
        notify("YouTube Shorts uploaded", f"Uploaded {res['uploaded_count']} Short(s) ({bid})")

    if not res.get("ok") and res.get("error"):
        ctx.issue(f"YouTube upload batch error (un-uploaded clips returned to queue): {res['error']}")
        if ctx.args.cmd == "upload":
            raise RuntimeError(res["error"])

    still_pending = any(not (p.get("youtube") or {}).get("video_id") for p, _ in eligible)
    return not (bool(only) or still_pending)


# ----------------------------------------------------------------------------- check / example
def cmd_check(ctx):
    ok = True
    bins = {}
    for b in ("ffmpeg", "ffprobe", "yt-dlp"):
        p = shutil.which(b); bins[b] = p; print(f"{b:8s}: {p or 'MISSING'}"); ok &= bool(p)
    if bins.get("ffmpeg"):
        f = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
        libass = bool(re.search(r"^\s*\S+\s+ass\s", f, re.M))
        print(f"libass  : {'ok' if libass else 'MISSING (ffmpeg without libass)'}"); ok &= libass
    else:
        print("libass  : MISSING (ffmpeg not found)"); ok = False
    try:
        print(f"fonts   : {fonts(ctx)}")
    except Exception as e:
        print(f"fonts   : {e}"); ok = False
    print(f"yunet   : {'ok' if os.path.exists(ctx.yunet) else 'MISSING ' + ctx.yunet}"); ok &= os.path.exists(ctx.yunet)
    for mod in ("cv2", "numpy", "requests"):
        try:
            __import__(mod); print(f"{mod:8s}: ok")
        except ImportError:
            print(f"{mod:8s}: MISSING"); ok = False
    wb = []
    for mod in ("mlx_whisper", "faster_whisper"):
        try:
            __import__(mod); wb.append(mod)
        except ImportError:
            pass
    print(f"whisper : {wb or 'MISSING'}"); ok &= bool(wb)
    if not ctx.args.mock_llm:
        good, msg, ids = llmmod.check_server(ctx.cfg["llm"]); print(f"llama-swap: {msg}"); ok &= good
    yt_st = YT.get_connection_status(ctx.cfg, ctx.root, verify_live=True)
    if yt_st["connected"] and yt_st.get("channel"):
        ch = yt_st["channel"]
        handle = ch.get("custom_url") or ch.get("id")
        print(f"youtube : ok ({ch.get('title')} / {handle}, auto_upload={'on' if yt_st['enabled'] else 'off'})")
    elif yt_st["enabled"]:
        print(f"youtube : NOT CONNECTED ({yt_st.get('error') or 'missing OAuth credentials/token'})")
        ok = False
    else:
        detail = yt_st.get("error") or ("credentials saved, sign-in needed" if yt_st["has_client_secrets"] else "not configured (optional)")
        print(f"youtube : {detail} (auto_upload=off)")
    yt_cfg = YT.resolve_youtube_cfg(ctx.cfg, ctx.root)
    q_sum = YQ.plan_upload_batches(YQ.load_queue(yt_cfg["queue_path"]), yt_cfg)
    q_qu = q_sum["quota"]
    print(
        f"yt_queue: {q_sum['counts']['pending']} pending, "
        f"{q_qu['used_today']}/{q_qu['daily_limit']} used today (resets in {q_qu['human_until_reset']})"
    )
    ck = ytu.inspect_cookies(ytu.cookies_path(ctx.cfg))
    loc = os.path.relpath(ck["path"], ctx.root) if ck["path"].startswith(ctx.root) else ck["path"]
    print(f"cookies : {loc} — {ck['message']}")
    if ck["exists"] and not ck.get("valid"):
        ok = False
    print(f"output  : {ctx.cfg['output_root']}")
    return ok


def ensure_llm(ctx):
    """Confirm llama-swap is up and the configured model is listed. Loading is on-demand."""
    c = ctx.cfg["llm"]
    if ctx.args.mock_llm or not c.get("ensure_server", c.get("lms_preload", True)):
        return
    good, msg, ids = llmmod.check_server(c)
    if not good:
        raise RuntimeError(msg)
    running = llmmod.running_models(c)
    others = [m for m in running if m != c["model"]]
    if others and c.get("unload_others"):
        for m in others:
            llmmod.unload_model(c, m)
            ctx.log(f"  unloaded llama-swap model {m}")
    elif others:
        ctx.log(f"  other model loaded ({', '.join(others)}); first request will swap to {c['model']}. "
                "Don't load other big models during a run.")
    elif c["model"] not in running:
        ctx.log(f"  {c['model']} will load on the first request (may take tens of seconds)")


def cmd_render_example(ctx, path):
    with open(path) as f:
        clips = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    sec = ctx.args.sections or os.path.join(base, "sections")
    out = os.path.join(ctx.cfg["output_root"], "example-test")
    fd = fonts(ctx); res = []
    for c in clips:
        if ctx.args.only and c["n"] not in ctx.args.only.split(","):
            continue
        r = R.render_clip(c, sec, f"{ctx.wdir}/example", out, ctx.cfg, fd, ctx.yunet, log=ctx.log, force=True)
        errs, d = probe_spec(r["out"], ctx.cfg); r["spec_errors"] = errs; res.append(r)
        ctx.log(f"  {c['n']} -> {r['out']} {d:.1f}s spec={'ok' if not errs else errs}")
    return res


# ----------------------------------------------------------------------------- main
FUNCS = {"find_vod": st_find_vod, "fetch": st_fetch, "pick": st_pick, "download": st_download, "layout": st_layout,
         "render": st_render, "qa": st_qa, "thumbnail": st_thumbnail, "deliver": st_deliver, "upload": st_upload}
PREREQ = {"fetch": "vod", "pick": "fetch", "download": "picks", "layout": "picks", "render": "picks", "qa": "picks",
          "thumbnail": "picks", "deliver": "picks", "upload": "picks"}


def run_stage(ctx, name):
    need = PREREQ.get(name)
    if need and not ctx.run.get(need):
        raise RuntimeError(f"stage {name} needs '{need}' from an earlier stage; run the earlier stage first")
    if name in ("pick", "layout", "qa"):
        ensure_llm(ctx)
    elif name == "thumbnail":
        tcfg, _ = _effective_thumbnail_cfg(ctx)
        if tcfg["enabled"] and tcfg["mode"] != "off" and tcfg["use_vision"]:
            ensure_llm(ctx)
    if name not in ("find_vod", "fetch"):
        ensure_topic(ctx)
    ctx.current_stage = name
    ctx.log(f"== {name} ({ctx.run_id})")
    t0 = time.time()
    res = FUNCS[name](ctx)
    if res is not False:
        ctx.run["stages"][name] = "done"
    ctx.save()
    ctx.log(f"== {name} done in {time.time() - t0:.0f}s")


def reset_after(ctx, name):
    """Invalidate a stage and everything after it (used when a VOD turns out unusable)."""
    i = STAGES.index(name)
    for s in STAGES[i:]:
        ctx.run["stages"].pop(s, None)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=[
        "check", "all", "status", "render_example", "retitle", "retrim", "cookies", "doctor",
        "yt_auth", "yt_status", "upload_queue", "queue_status", "enqueue", "thumbnail_queue",
    ] + STAGES)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--config", default=default_config_path())
    ap.add_argument("--run", help="resume this run id exactly. A different --vod is ignored; omit --run to clip another video")
    ap.add_argument("--new", action="store_true", help="allocate a fresh same-day run id; do not resume an unfinished run")
    ap.add_argument("--mock-llm", action="store_true"); ap.add_argument("--clips", type=int, help="fixed clip count for this run (overrides per-hour)")
    ap.add_argument("--clips-per-hour", type=int, nargs="?", const=2, default=None,
                    help="per-hour mode: clips = floor(VOD hours) * N (default N=2)")
    ap.add_argument("--vod"); ap.add_argument("--creator"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--sections", help="render_example: folder with the section .mkv files"); ap.add_argument("--only")
    ap.add_argument("--manual", action="store_true",
                    help="on-demand run: saves to '<date> - MANUAL' with its own run id")
    ap.add_argument("--streamer", nargs="+", help="any streamer: configured key/name, @handle, channel URL, or name")
    ap.add_argument("--topic", nargs="+", help="optional subject (a name, a topic_presets key, or 'any'). If omitted, the topic and hashtags are inferred from the video after fetch")
    ap.add_argument("--keywords", nargs="+", help="comma-separated title keywords for --topic (default: the topic name)")
    ap.add_argument("--any-length", action="store_true",
                    help="ignore the minimum VOD length (min_vod_s, 1 hour) when searching, so regular videos under an hour count")
    ap.add_argument("--min-minutes", type=float, help="custom minimum VOD length in minutes for this run (0 = any)")
    ap.add_argument("--max-age-days", type=int, default=None, help="skip VODs uploaded more than N days ago")
    ap.add_argument("--layout", choices=list(LAYOUT_MODES),
                    help="vertical layout: auto (default; cam overlay -> split/avatar, stream with a face cam -> face, otherwise smart), "
                         "smart (motion+face tracking crop), face (face-tracking crop), blur (full video centred on a blurred copy), crop (plain centre crop). Config key: layout")
    ap.add_argument("--thumb-mode", choices=list(TH.THUMB_MODES), default=None,
                    help="Shorts thumbnail mode: edited (clean vertical frame + color pop + vignette + safe-zone Anton text), best_frame (clean frame + light pop, no text), or off")
    ap.add_argument("--upload", action="store_true", help="upload finished clips to YouTube Shorts during `all` (even if youtube.enabled is false)")
    ap.add_argument("--no-upload", action="store_true", help="skip YouTube upload during `all` (even if youtube.enabled is true)")
    ap.add_argument("--privacy", choices=list(YT.PRIVACY_MODES), default=None, help="override YouTube upload privacy status (private|unlisted|public)")
    ap.add_argument("--category", default=None, help="override YouTube category ('auto' for AI per video or numeric YouTube category ID)")
    ap.add_argument("--schedule-hours", type=float, default=None, help="override YouTube publishAt spacing in hours (0 = immediate)")
    ap.add_argument("--max-uploads", type=int, default=None, help="cap uploads in this run (defaults to remaining daily quota / max_uploads_per_run)")
    ap.add_argument("--item-ids", default=None, help="comma-separated queue item IDs (e.g. run1:01,run2:03) to upload from upload_queue")
    ap.add_argument("--queue-order", choices=list(YT.QUEUE_ORDERS), default=None, help="queue ordering: round_robin or fifo")
    ap.add_argument("--upload-dry-run", action="store_true", help="preview YouTube upload metadata without uploading")
    ap.add_argument("--output-root", help="override config output_root (testing)")
    return ap


def parse_cli(argv=None):
    """Parse run_daily argv. Joins multi-word --streamer/--topic/--keywords and implies --manual."""
    a = build_parser().parse_args(argv)
    for k in ("streamer", "topic", "keywords"):  # allow unquoted multi-word values: --topic gta 6
        if isinstance(getattr(a, k), list):
            setattr(a, k, " ".join(getattr(a, k)))
    if (a.streamer or a.topic or a.keywords or a.any_length or a.min_minutes is not None) and not a.run:
        a.manual = True  # a custom streamer/topic is always an on-demand run
    return a


def main():
    a = parse_cli()
    cfg = load_cfg(a.config)
    if a.output_root:
        cfg["output_root"] = X(a.output_root)
    if a.cmd == "cookies":
        def _clog(*parts):
            print(" ".join(str(x) for x in parts), flush=True)
        result = {"ok": False}
        try:
            st = ytu.export_cookies_from_browser(cfg, log=_clog)
            root = cfg.get("work_root") or ROOT
            rel = os.path.relpath(st["path"], root) if st["path"].startswith(root) else st["path"]
            print(f"Exported YouTube cookies to {rel} (mode 600).")
            print(st["message"])
            print("The GUI and clips will use this file. Re-run `clips cookies` if a run reports COOKIES or COOKIES_STALE, or after you sign out of YouTube in Chrome.")
            safe = {k: st[k] for k in st if k != "path"}
            safe["path"] = rel
            result = {"ok": True, "cookies": safe}
            print("RESULT " + json.dumps(result), flush=True)
            sys.exit(0)
        except Exception as e:
            print(str(e), flush=True)
            result = {"ok": False, "error": str(e)[:500]}
            print("RESULT " + json.dumps(result), flush=True)
            sys.exit(1)
    if a.cmd == "doctor":
        def _dlog(*parts):
            print(" ".join(str(x) for x in parts), flush=True)
        result = {"ok": False}
        try:
            report = ytu.diagnose_failure(cfg, error_text=None, log=None, stage="doctor")
            print(ytu.format_doctor_report(report), flush=True)
            findings = [it for it in report.get("items") or [] if it.get("code") and it.get("code") != "UNKNOWN"]
            result = {
                "ok": not findings,
                "diagnosis": report.get("items") or [],
                "cookies": {
                    "code": (report.get("cookies") or {}).get("code"),
                    "detail": (report.get("cookies") or {}).get("detail"),
                    "probe": (report.get("cookies") or {}).get("probe"),
                    "message": ((report.get("cookies") or {}).get("status") or {}).get("message"),
                    "earliest_auth_expiry": ((report.get("cookies") or {}).get("status") or {}).get("earliest_auth_expiry"),
                },
                "ytdlp": {
                    "code": (report.get("ytdlp") or {}).get("code"),
                    "installed": (report.get("ytdlp") or {}).get("installed"),
                    "latest": (report.get("ytdlp") or {}).get("latest"),
                    "source": (report.get("ytdlp") or {}).get("source"),
                    "outdated": (report.get("ytdlp") or {}).get("outdated"),
                    "detail": (report.get("ytdlp") or {}).get("detail"),
                },
                "env": {
                    "code": (report.get("env") or {}).get("code"),
                    "detail": (report.get("env") or {}).get("detail"),
                },
            }
            print("RESULT " + json.dumps(result), flush=True)
            sys.exit(0 if result["ok"] else 1)
        except Exception as e:
            print("doctor failed: " + str(e), flush=True)
            result = {"ok": False, "error": str(e)[:500]}
            print("RESULT " + json.dumps(result), flush=True)
            sys.exit(1)
    ctx = Ctx(cfg, a)
    if a.cmd not in ("check", "status", "yt_auth", "yt_status", "queue_status", "upload_queue", "enqueue", "thumbnail_queue") and (
            a.streamer or a.topic or a.keywords or a.layout or a.thumb_mode or a.any_length or a.min_minutes is not None or a.max_age_days is not None or ctx.run.get("overrides")):
        apply_overrides(ctx)
    result = {"run_id": ctx.run_id, "ok": False}
    code = 1
    try:
        if a.cmd == "check":
            result["ok"] = cmd_check(ctx); code = 0 if result["ok"] else 1
        elif a.cmd == "yt_auth":
            yt_cfg = YT.resolve_youtube_cfg(cfg, ctx.root)
            os.makedirs(os.path.join(ctx.root, "state"), exist_ok=True)
            channel = YT.run_cli_oauth_flow(yt_cfg["client_secrets_path"], yt_cfg["token_path"], open_browser=True)
            result["ok"] = True; result["channel"] = channel; code = 0
        elif a.cmd == "yt_status":
            yt_st = YT.get_connection_status(cfg, ctx.root, verify_live=True)
            print(json.dumps(yt_st, indent=2))
            result["ok"] = True; result["youtube"] = yt_st; code = 0
        elif a.cmd == "queue_status":
            yt_cfg = YT.resolve_youtube_cfg(cfg, ctx.root)
            yt_st = YT.get_connection_status(cfg, ctx.root, verify_live=False)
            q_data = YQ.load_queue(yt_cfg["queue_path"])
            summary = YQ.plan_upload_batches(q_data, yt_cfg, connected=yt_st["connected"])
            qu = summary["quota"]
            print(
                f"Quota ({qu['pt_date']} PT): {qu['used_today']}/{qu['daily_limit']} used, "
                f"{qu['remaining_today']} remaining (resets in {qu['human_until_reset']})"
            )
            print(
                f"Queue ({summary['order_mode']}, {'PAUSED' if summary['paused'] else 'active'}): "
                f"{summary['counts']['pending']} pending, {summary['counts']['uploaded']} uploaded, "
                f"{summary['counts']['failed']} failed, {summary['counts']['skipped']} skipped"
            )
            print(f"Instruction: {summary['instruction']}")
            for b in summary["plan"]:
                print(f"  {b['label']} ({b['count']} clip(s)):")
                for it in b["items"]:
                    miss = " [FILE MISSING]" if not it["file_exists"] else ""
                    print(f"    - [{it['id']}] ({it['creator'] or 'custom'}) {it['title']}{miss}")
            result["ok"] = True; result["queue"] = summary; code = 0
        elif a.cmd == "enqueue":
            if not ctx.run.get("picks"):
                raise RuntimeError(f"run {ctx.run_id} has no picks to enqueue")
            yt_cfg = YT.resolve_youtube_cfg(cfg, ctx.root)
            only = set(x.strip().zfill(2) for x in a.only.split(",")) if a.only else None
            eq = YQ.enqueue_run_clips(ctx.root, ctx.run, yt_cfg, only=only, force=a.force)
            summary = YQ.plan_upload_batches(YQ.load_queue(yt_cfg["queue_path"]), yt_cfg)
            print(
                f"Enqueued {ctx.run_id}: +{eq['added']} added, {eq['updated']} updated, "
                f"{eq['skipped_uploaded']} already uploaded ({eq['total_pending']} pending total)"
            )
            print(f"Instruction: {summary['instruction']}")
            result["ok"] = True; result["enqueued"] = eq; result["queue"] = summary; code = 0
        elif a.cmd == "upload_queue":
            only = set(x.strip().zfill(2) for x in a.only.split(",")) if a.only else None
            item_ids = [x.strip() for x in a.item_ids.split(",") if x.strip()] if a.item_ids else None
            res = YQ.drain_queue(
                cfg,
                ctx.root,
                run_id_filter=a.run,
                only_filter=only,
                item_ids=item_ids,
                max_count=a.max_uploads,
                privacy_override=a.privacy,
                category_override=a.category,
                schedule_hours_override=a.schedule_hours,
                order_override=a.queue_order,
                dry_run=a.upload_dry_run,
                ignore_paused=False,
                force_reupload=a.force,
            )
            if cfg.get("notify", True) and res.get("uploaded_count", 0) > 0:
                bid = (res.get("batch") or {}).get("batch_id") or ""
                notify("YouTube Shorts uploaded", f"Uploaded {res['uploaded_count']} Short(s) ({bid})")
            yt_urls = [it["youtube"]["url"] for it in (res.get("uploaded_items") or []) if it.get("youtube")]
            ok = bool(res.get("ok", True))
            result.update({
                "ok": ok,
                "batch": res.get("batch"),
                "clips_uploaded": res.get("uploaded_count", 0),
                "clips_failed": res.get("failed_count", len(res.get("failed_items") or [])),
                "returned_to_queue": res.get("returned_count", 0),
                "youtube_urls": yt_urls,
                "deferred_count": res.get("deferred_count", 0),
                "quota": res.get("quota"),
                "instruction": (res.get("plan") or {}).get("instruction"),
                "quota_exhausted": bool(res.get("quota_exhausted")),
                "quota_hit": bool(res.get("quota_hit")),
                "paused": bool(res.get("paused")),
            })
            if res.get("error"):
                result["error"] = str(res["error"])[:500]
            code = 0 if ok else 1
        elif a.cmd == "thumbnail_queue":
            tcfg, eff_cfg = _effective_thumbnail_cfg(ctx)
            if not tcfg["enabled"] or tcfg["mode"] == "off":
                ctx.log(f"Thumbnails disabled (enabled={tcfg['enabled']}, mode={tcfg['mode']})")
                result["ok"] = True; result["generated"] = 0; result["skipped"] = 0; code = 0
            else:
                yt_cfg = YT.resolve_youtube_cfg(cfg, ctx.root)
                q_data = YQ.load_queue(yt_cfg["queue_path"])
                only = {x.strip().zfill(2) for x in a.only.split(",") if x.strip()} if a.only else None
                llm_client = None
                if tcfg["use_vision"] and not a.mock_llm:
                    try:
                        ensure_llm(ctx)
                        llm_client = ctx.llm
                    except Exception as ex:
                        ctx.log(f"  vision LLM unavailable ({ex}); using OpenCV/YuNet scoring")
                targets = [
                    it for it in (q_data.get("items") or [])
                    if it.get("status") == "pending"
                    and (not a.run or it.get("run_id") == a.run)
                    and (not only or str(it.get("clip_n") or "").zfill(2) in only)
                ]
                generated = 0
                skipped = 0
                failed = 0
                for it in targets:
                    has_thumb = YQ.resolve_item_thumb(it) is not None
                    cur_mode = (it.get("thumbnail") or {}).get("mode")
                    if has_thumb and cur_mode == tcfg["mode"] and not a.force:
                        skipped += 1
                        continue
                    if not YQ.resolve_item_mp4(it):
                        skipped += 1
                        continue
                    ctx.log(f"  thumbnail [{it['id']}] {it.get('title') or ''} (mode={tcfg['mode']})")
                    try:
                        meta = TH.generate_for_queue_item(
                            it,
                            eff_cfg,
                            ctx.root,
                            output_root=cfg.get("output_root"),
                            llm_client=llm_client,
                            force_extract=bool(a.force),
                            log=ctx.log,
                        )
                        YQ.save_queue(yt_cfg["queue_path"], q_data)
                        YQ.sync_thumbnail_back_to_run(ctx.root, it, meta)
                        generated += 1
                        ctx.log(
                            f"    saved {os.path.basename(meta['out'])} [cand {meta['selected_idx']} @ {meta['t']:.1f}s, "
                            f"src={meta['source']}, pos={meta['text_position']}, {meta['file_size'] // 1024} KB]"
                            + (f" text={meta['headline']!r}" if meta.get("headline") else "")
                        )
                    except Exception as ex:
                        failed += 1
                        ctx.log(f"    thumbnail failed for [{it['id']}]: {ex}")
                result.update({"ok": failed == 0, "generated": generated, "skipped": skipped, "failed": failed})
                code = 0 if failed == 0 else 1
        elif a.cmd == "retrim":
            # re-trim cuts to complete beats, then retitle; afterwards re-run layout/render/qa/deliver (or `all`)
            if not ctx.run.get("picks") or not ctx.run.get("fetch"):
                raise RuntimeError(f"run {ctx.run_id} has no picks/fetch to retrim")
            ensure_llm(ctx); ensure_topic(ctx)
            only = set(x.strip().zfill(2) for x in a.only.split(",")) if a.only else None
            ap_prof = _load_fetch_json((ctx.run.get("fetch") or {}).get("audio_energy"))
            trim_picks(ctx, ctx.run["picks"], ctx.run["fetch"]["json3"], only, audio_prof=ap_prof)
            title_picks(ctx, ctx.run["picks"], transcript_lines(ctx.run["fetch"]["json3"]), only)
            reset_after(ctx, "layout")
            ctx.save(); result["ok"] = True; code = 0
        elif a.cmd == "retitle":
            # redo titles/hooks/descriptions one clip at a time (--only 01,05 limits it); then re-run render/qa/deliver (or `all`)
            if not ctx.run.get("picks") or not ctx.run.get("fetch"):
                raise RuntimeError(f"run {ctx.run_id} has no picks/fetch to retitle")
            ensure_llm(ctx); ensure_topic(ctx)
            only = set(x.strip().zfill(2) for x in a.only.split(",")) if a.only else None
            title_picks(ctx, ctx.run["picks"], transcript_lines(ctx.run["fetch"]["json3"]), only)
            reset_after(ctx, "render")
            ctx.save(); result["ok"] = True; code = 0
        elif a.cmd == "status":
            print(json.dumps(ctx.run, indent=1)[:20000]); result["ok"] = True; code = 0
        elif a.cmd == "render_example":
            if not a.file:
                raise RuntimeError("render_example requires a clips JSON file path")
            res = cmd_render_example(ctx, a.file); result["ok"] = all(not r["spec_errors"] for r in res)
            result["outputs"] = [r["out"] for r in res]; code = 0 if result["ok"] else 1
        elif a.cmd == "all":
            vod_tries = 0
            while True:
                try:
                    for s in STAGES:
                        if ctx.run["stages"].get(s) == "done" and not a.force:
                            continue
                        if s == "upload":
                            yt_enabled = YT.resolve_youtube_cfg(ctx.cfg, ctx.root)["enabled"]
                            want_upload = (yt_enabled or a.upload) and not a.no_upload
                            if a.mock_llm and not a.upload_dry_run:
                                want_upload = False
                            if not want_upload:
                                ctx.log("== upload skipped (youtube.enabled is false or --no-upload was passed)")
                                continue
                        run_stage(ctx, s)
                    break
                except RuntimeError as e:
                    msg = str(e)
                    if (msg.startswith("NO_TRANSCRIPT") or msg.startswith("NO_MOMENTS")) and not a.vod and vod_tries < 2:
                        vod_tries += 1
                        ctx.issue(f"VOD {ctx.run['vod']['id']} unusable ({msg.split(':')[0]}); trying another")
                        ctx.run.setdefault("rejected", []).append(ctx.run["vod"]["id"])
                        for k in ("vod", "fetch", "picks", "candidates_partial"):
                            ctx.run.pop(k, None)
                        reset_after(ctx, "find_vod"); ctx.save(); continue
                    raise
            result["ok"] = True
        else:
            if a.force:
                reset_after(ctx, a.cmd)  # redoing a stage invalidates the later ones
            run_stage(ctx, a.cmd); result["ok"] = True
        if a.cmd in STAGES + ["all"]:
            picks = ctx.run.get("picks") or []
            yt_urls = [p["youtube"]["url"] for p in picks if (p.get("youtube") or {}).get("url")]
            result.update({"vod": (ctx.run.get("vod") or {}).get("url"), "creator": ctx.run.get("creator"),
                           "clips_planned": len(picks), "clips_rendered": sum(1 for p in picks if p.get("render")),
                           "clips_uploaded": len(yt_urls), "youtube_urls": yt_urls,
                           "delivered_to": ctx.run.get("delivered_to"), "issues": ctx.run["issues"],
                           "stages_done": [s for s in STAGES if ctx.run["stages"].get(s) == "done"]})
            n_ok = len(ctx.run.get("delivered") or [])
            code = 0 if (a.cmd != "all" or n_ok >= ctx.n_clips) else 2
            if a.cmd != "all":
                code = 0
    except Exception as e:
        ctx.log("FAILED:", e)
        if ctx.logf:
            ctx.logf.write(traceback.format_exc()); ctx.logf.flush()
        result["error"] = str(e)[:500]; result["issues"] = ctx.run.get("issues", [])
        result["stages_done"] = [s for s in STAGES if ctx.run["stages"].get(s) == "done"]
        stage = getattr(ctx, "current_stage", None)
        if ytu.should_diagnose(stage, e):
            report = ytu.diagnose_failure(cfg, str(e), log=ctx.log, stage=stage)
            result["diagnosis"] = report.get("items") or []
        code = 1
        if a.cmd == "all" and ctx.cfg.get("notify", True):
            extra = ""
            for it in (result.get("diagnosis") or []):
                if it.get("code") and it.get("code") != "UNKNOWN":
                    extra = " [" + it["code"] + ((" -> " + it["fix"]) if it.get("fix") else "") + "]"
                    break
            notify("Clips run FAILED", (str(e)[:150] + extra)[:200])
    print("RESULT " + json.dumps(result), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
