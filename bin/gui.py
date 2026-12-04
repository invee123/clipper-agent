#!/usr/bin/env python3
"""Local web GUI server for Clipper Agent (bin/run_daily.py).

Zero external dependencies (Python 3.12 stdlib only).
  bin/gui.py [--host 127.0.0.1] [--port 8765] [--no-open]
"""
import argparse
import datetime as dt
import errno
import glob
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BIN = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BIN)
if BIN not in sys.path:
    sys.path.insert(0, BIN)
import llm as llmmod  # noqa: E402
import log_progress  # noqa: E402
import run_daily as rd  # noqa: E402
import thumbnails as TH  # noqa: E402
import youtube_queue as YQ  # noqa: E402
import youtube_upload as YT  # noqa: E402
import ytdlp_util as ytu  # noqa: E402

HTML_PATH = os.path.join(BIN, "gui.html")

STAGES = ["find_vod", "fetch", "pick", "download", "layout", "render", "qa", "thumbnail", "deliver", "upload"]
COMMANDS = [
    "all", "check", "status", "render_example", "retitle", "retrim",
    "yt_auth", "yt_status", "upload_queue", "queue_status", "enqueue", "thumbnail_queue",
] + STAGES
LAYOUT_MODES = ["auto", "smart", "face", "blur", "crop"]
THUMB_MODES = list(TH.THUMB_MODES)
PRIVACY_MODES = list(YT.PRIVACY_MODES)
QUEUE_ORDERS = list(YT.QUEUE_ORDERS)
MAX_LOG_LINES = 15000

OAUTH_LOCK = threading.Lock()
OAUTH_PENDING = {}
OAUTH_TTL_S = 600


_CHANNEL_CONFIG_RE = re.compile(r"^config\.[A-Za-z0-9_-]+\.json$")


def _list_config_profiles():
    """Return available channel config.<name>.json profiles in ROOT."""
    try:
        names = [
            fn for fn in os.listdir(ROOT)
            if _CHANNEL_CONFIG_RE.match(fn) and os.path.isfile(os.path.join(ROOT, fn))
        ]
    except OSError:
        names = []
    if not names and os.path.isfile(os.path.join(ROOT, "config.json")):
        names = ["config.json"]
    ordered = sorted(names, key=lambda fn: fn.lower())
    profiles = []
    for fn in ordered:
        abs_path = os.path.abspath(os.path.join(ROOT, fn))
        channel_name = ""
        category_id = ""
        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                channel_name = str(raw.get("channel_name") or "").strip()
                yt_raw = raw.get("youtube") if isinstance(raw.get("youtube"), dict) else {}
                category_id = str(yt_raw.get("category_id") or "").strip()
        except Exception:
            pass
        label = f"{channel_name} ({fn})" if channel_name else fn
        profiles.append({
            "file": fn,
            "path": abs_path,
            "channel_name": channel_name,
            "category_id": category_id,
            "label": label,
        })
    return profiles


def _default_config_path():
    """Return the default channel config path (first discovered profile)."""
    profiles = _list_config_profiles()
    if profiles:
        return profiles[0]["path"]
    return os.path.join(ROOT, "config.json")


DEFAULT_CONFIG = _default_config_path()


def _resolve_path(raw_path, default_path=None):
    """Resolve user-provided path against ROOT if relative; expand ~."""
    s = (raw_path or "").strip()
    if not s:
        return os.path.abspath(default_path) if default_path else ""
    expanded = os.path.expanduser(s)
    if not os.path.isabs(expanded):
        expanded = os.path.join(ROOT, expanded)
    return os.path.abspath(expanded)


def _load_cfg_and_roots(config_path_raw=None):
    """Load config JSON and resolve work_root and output_root."""
    config_path = _resolve_path(config_path_raw, _default_config_path())
    cfg = {}
    config_error = None
    if not os.path.exists(config_path):
        config_error = f"Config file not found: {config_path}"
    else:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                cfg = loaded
            else:
                config_error = f"Config root must be a JSON object: {config_path}"
        except Exception as e:
            config_error = f"Failed to parse config ({config_path}): {e}"

    work_root_raw = cfg.get("work_root")
    work_root = _resolve_path(work_root_raw, os.path.dirname(config_path))
    output_root_raw = cfg.get("output_root") or "~/Documents/Clips"
    output_root = _resolve_path(output_root_raw)
    return config_path, cfg, work_root, output_root_raw, output_root, config_error


def load_meta(config_path_raw=None):
    """Load channel config defaults, creators, presets, recent runs, and examples."""
    default_cfg = _default_config_path()
    config_path, cfg, work_root, output_root_raw, output_root, config_error = _load_cfg_and_roots(config_path_raw)

    creators = []
    for c in cfg.get("creators") or []:
        if isinstance(c, dict) and c.get("key"):
            creators.append({
                "key": str(c.get("key")),
                "name": str(c.get("name") or c.get("key")),
                "facecam": str(c.get("facecam") or "real"),
                "channels": list(c.get("channels") or []),
            })

    topic_presets = []
    raw_presets = cfg.get("topic_presets") or {}
    if isinstance(raw_presets, dict):
        for k, v in raw_presets.items():
            if isinstance(v, dict):
                topic_presets.append({
                    "key": str(k),
                    "name": str(v.get("name") or k),
                    "keywords": list(v.get("keywords") or []),
                })

    fallback_streamers = [str(x) for x in (cfg.get("fallback_streamers") or []) if x]

    min_vod_s = cfg.get("min_vod_s", 3600)
    try:
        min_vod_s_num = float(min_vod_s)
    except (TypeError, ValueError):
        min_vod_s_num = 3600.0

    render_cfg = cfg.get("render") if isinstance(cfg.get("render"), dict) else {}
    llm_cfg = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}

    defaults = {
        "config_path": default_cfg,
        "loaded_config_path": config_path,
        "channel_name": str(cfg.get("channel_name") or "").strip(),
        "output_root_raw": output_root_raw,
        "output_root": output_root,
        "work_root": work_root,
        "layout": cfg.get("layout") or "auto",
        "auto_nonstream_layout": render_cfg.get("auto_nonstream_layout", "smart"),
        "clip_count_mode": cfg.get("clip_count_mode", "per_hour"),
        "clips_per_day": cfg.get("clips_per_day", 6),
        "clips_per_hour": cfg.get("clips_per_hour", 1),
        "min_clips": cfg.get("min_clips", 2),
        "max_clips": cfg.get("max_clips", 6),
        "min_vod_s": int(min_vod_s_num) if min_vod_s_num.is_integer() else min_vod_s_num,
        "min_vod_minutes": round(min_vod_s_num / 60.0, 2),
        "max_vod_age_days": cfg.get("max_vod_age_days", None),
        "topic": cfg.get("topic"),
        "clip_min_s": cfg.get("clip_min_s", 12),
        "clip_max_s": cfg.get("clip_max_s", 45),
        "clip_target_s": cfg.get("clip_target_s", 28),
        "deliver_batch_size": cfg.get("deliver_batch_size", 0),
        "notify": cfg.get("notify", True),
        "llm_model": llm_cfg.get("model", ""),
        "llm_base_url": llm_cfg.get("base_url", ""),
        "youtube": YT.safe_settings_view(YT.resolve_youtube_cfg(cfg, work_root)),
        "thumbnail": TH.resolve_thumbnail_cfg(cfg),
    }

    ck = ytu.inspect_cookies(ytu.cookies_path({**cfg, "work_root": work_root}))
    cookies = {k: ck[k] for k in ck if k != "path"}
    try:
        cookies["path"] = os.path.relpath(ck["path"], work_root) if ck["path"].startswith(work_root) else ck["path"]
    except Exception:
        cookies["path"] = ck["path"]
    cookies["hint"] = ytu.CLIPS_COOKIES_HINT

    runs = []
    run_files = glob.glob(os.path.join(work_root, "work", "*", "run.json"))
    run_entries = []
    for rp in run_files:
        try:
            mtime = os.path.getmtime(rp)
        except OSError:
            mtime = 0
        run_entries.append((mtime, rp))
    run_entries.sort(key=lambda item: item[0], reverse=True)
    for _, rp in run_entries[:50]:
        try:
            with open(rp, "r", encoding="utf-8") as f:
                rj = json.load(f)
            vod = rj.get("vod") if isinstance(rj.get("vod"), dict) else {}
            stages = rj.get("stages") if isinstance(rj.get("stages"), dict) else {}
            stages_done = [s for s in STAGES if stages.get(s) == "done"]
            delivered = rj.get("delivered")
            picks = rj.get("picks") if isinstance(rj.get("picks"), list) else []
            rendered_count = sum(1 for p in picks if isinstance(p, dict) and p.get("render"))
            uploaded_count = sum(
                1 for p in picks if isinstance(p, dict) and (p.get("youtube") or {}).get("video_id")
            )
            runs.append({
                "run_id": rj.get("run_id") or os.path.basename(os.path.dirname(rp)),
                "manual": bool(rj.get("manual")),
                "creator": rj.get("creator") or "",
                "vod_id": vod.get("id") or "",
                "vod_title": vod.get("title") or "",
                "stages_done": stages_done,
                "total_stages": len(STAGES),
                "delivered_count": len(delivered) if isinstance(delivered, list) else 0,
                "rendered_count": rendered_count,
                "uploaded_count": uploaded_count,
            })
        except Exception:
            continue

    examples = sorted(
        os.path.relpath(p, ROOT)
        for p in glob.glob(os.path.join(ROOT, "examples", "*.json"))
    )

    return {
        "ok": True,
        "config_error": config_error,
        "commands": COMMANDS,
        "stages": STAGES,
        "layout_modes": LAYOUT_MODES,
        "privacy_modes": PRIVACY_MODES,
        "creators": creators,
        "topic_presets": topic_presets,
        "fallback_streamers": fallback_streamers,
        "defaults": defaults,
        "runs": runs,
        "examples": examples,
        "cookies": cookies,
        "config_profiles": _list_config_profiles(),
    }


def _parse_positive_int(val, field_name):
    try:
        n = int(str(val).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be an integer")
    if n <= 0:
        raise ValueError(f"{field_name} must be greater than 0")
    return n


def _parse_non_negative_int(val, field_name):
    try:
        n = int(str(val).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be an integer")
    if n < 0:
        raise ValueError(f"{field_name} must be 0 or greater")
    return n


def _parse_non_negative_float(val, field_name):
    try:
        n = float(str(val).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a number")
    if n < 0:
        raise ValueError(f"{field_name} must be 0 or greater")
    return n


def build_command(payload):
    """Build exact argv + display command + UX warnings from GUI options."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")

    cmd = str(payload.get("cmd") or "all").strip()
    if cmd not in COMMANDS:
        raise ValueError(f"Invalid command '{cmd}'. Must be one of: {', '.join(COMMANDS)}")

    args = [cmd]
    warnings = []

    file_val = str(payload.get("file") or "").strip()
    if cmd == "render_example":
        if not file_val:
            raise ValueError("render_example requires a clips JSON file path")
        args.append(file_val)

    config_val = str(payload.get("config") or "").strip()
    if config_val:
        args.extend(["--config", config_val])

    run_val = str(payload.get("run") or "").strip()
    if run_val:
        args.extend(["--run", run_val])

    if bool(payload.get("new")):
        args.append("--new")

    manual_flag = bool(payload.get("manual"))
    if manual_flag:
        args.append("--manual")

    if bool(payload.get("force")):
        args.append("--force")

    creator_val = str(payload.get("creator") or "").strip()
    if creator_val:
        args.extend(["--creator", creator_val])

    streamer_val = str(payload.get("streamer") or "").strip()
    if streamer_val:
        args.extend(["--streamer", streamer_val])

    vod_val = extract_vod_id(str(payload.get("vod") or "").strip())
    if vod_val:
        args.extend(["--vod", vod_val])

    topic_val = str(payload.get("topic") or "").strip()
    if topic_val:
        args.extend(["--topic", topic_val])

    keywords_val = str(payload.get("keywords") or "").strip()
    if keywords_val:
        args.extend(["--keywords", keywords_val])

    clip_mode = str(payload.get("clip_mode") or "").strip()
    clips_val = payload.get("clips")
    clips_per_hour_val = payload.get("clips_per_hour")

    if not clip_mode:
        if clips_val is not None and str(clips_val).strip() != "":
            clip_mode = "fixed"
        elif "clips_per_hour" in payload and clips_per_hour_val is not None:
            clip_mode = "per_hour"
        else:
            clip_mode = "default"

    if clip_mode == "fixed":
        if clips_val is None or str(clips_val).strip() == "":
            raise ValueError("--clips requires a positive integer when Fixed mode is selected")
        n = _parse_positive_int(clips_val, "--clips")
        args.extend(["--clips", str(n)])
    elif clip_mode == "per_hour":
        if clips_per_hour_val is not None and str(clips_per_hour_val).strip() != "":
            n = _parse_positive_int(clips_per_hour_val, "--clips-per-hour")
            args.extend(["--clips-per-hour", str(n)])
        else:
            args.append("--clips-per-hour")
    elif clip_mode != "default":
        raise ValueError(f"Invalid clip_mode '{clip_mode}'")

    layout_val = str(payload.get("layout") or "").strip()
    if layout_val:
        if layout_val not in LAYOUT_MODES:
            raise ValueError(f"Invalid layout '{layout_val}'. Must be one of: {', '.join(LAYOUT_MODES)}")
        args.extend(["--layout", layout_val])

    thumb_mode_val = str(payload.get("thumb_mode") or "").strip().lower()
    if thumb_mode_val:
        if thumb_mode_val not in THUMB_MODES:
            raise ValueError(f"Invalid thumb_mode '{thumb_mode_val}'. Must be one of: {', '.join(THUMB_MODES)}")
        args.extend(["--thumb-mode", thumb_mode_val])

    any_length = bool(payload.get("any_length"))
    min_minutes_raw = payload.get("min_minutes")
    has_min_minutes = min_minutes_raw is not None and str(min_minutes_raw).strip() != ""
    if any_length:
        args.append("--any-length")
        if has_min_minutes:
            warnings.append("--any-length overrides --min-minutes.")
    elif has_min_minutes:
        mm = _parse_non_negative_float(min_minutes_raw, "--min-minutes")
        mm_str = str(int(mm)) if mm.is_integer() else str(mm)
        args.extend(["--min-minutes", mm_str])

    max_age_raw = payload.get("max_age_days")
    if max_age_raw is not None and str(max_age_raw).strip() != "":
        days = _parse_non_negative_int(max_age_raw, "--max-age-days")
        args.extend(["--max-age-days", str(days)])

    only_val = str(payload.get("only") or "").strip()
    if only_val:
        args.extend(["--only", only_val])

    sections_val = str(payload.get("sections") or "").strip()
    if sections_val:
        args.extend(["--sections", sections_val])

    if bool(payload.get("mock_llm")):
        args.append("--mock-llm")

    want_upload = bool(payload.get("upload"))
    want_no_upload = bool(payload.get("no_upload"))
    if want_upload:
        args.append("--upload")
    if want_no_upload:
        args.append("--no-upload")
    if want_upload and want_no_upload:
        warnings.append("--no-upload overrides --upload.")

    privacy_val = str(payload.get("privacy") or "").strip().lower()
    if privacy_val:
        if privacy_val not in PRIVACY_MODES:
            raise ValueError(f"Invalid privacy '{privacy_val}'. Must be one of: {', '.join(PRIVACY_MODES)}")
        args.extend(["--privacy", privacy_val])

    sched_raw = payload.get("schedule_hours")
    if sched_raw is not None and str(sched_raw).strip() != "":
        sh = _parse_non_negative_float(sched_raw, "--schedule-hours")
        sh_str = str(int(sh)) if sh.is_integer() else str(sh)
        args.extend(["--schedule-hours", sh_str])

    if bool(payload.get("upload_dry_run")):
        args.append("--upload-dry-run")

    max_uploads_raw = payload.get("max_uploads")
    if max_uploads_raw is not None and str(max_uploads_raw).strip() != "":
        mu = _parse_positive_int(max_uploads_raw, "--max-uploads")
        args.extend(["--max-uploads", str(mu)])

    raw_item_ids = payload.get("item_ids")
    if raw_item_ids is not None:
        if isinstance(raw_item_ids, str):
            raw_list = raw_item_ids.split(",")
        elif isinstance(raw_item_ids, list):
            raw_list = raw_item_ids
        else:
            raise ValueError("item_ids must be a list or comma-separated string")
        clean_ids = []
        seen_ids = set()
        for x in raw_list:
            s = str(x or "").strip()
            if s and s not in seen_ids:
                seen_ids.add(s)
                clean_ids.append(s)
        if clean_ids:
            args.extend(["--item-ids", ",".join(clean_ids)])

    q_order = str(payload.get("queue_order") or "").strip().lower()
    if q_order:
        if q_order not in QUEUE_ORDERS:
            raise ValueError(f"Invalid queue_order '{q_order}'. Must be one of: {', '.join(QUEUE_ORDERS)}")
        args.extend(["--queue-order", q_order])

    output_root_val = str(payload.get("output_root") or "").strip()
    if output_root_val:
        args.extend(["--output-root", output_root_val])

    if streamer_val and creator_val:
        warnings.append("--streamer overrides --creator.")

    if (streamer_val or topic_val or keywords_val or any_length or has_min_minutes) and not run_val and not manual_flag:
        warnings.append("run_daily.py automatically enables --manual for custom streamer/topic/length runs without --run.")

    use_wrapper = bool(payload.get("use_wrapper", True))
    quoted_args = " ".join(shlex.quote(a) for a in args)
    if use_wrapper:
        argv = ["/bin/bash", os.path.join(BIN, "run.sh")] + args
        display_cmd = f"bin/run.sh {quoted_args}"
    else:
        venv_py = os.path.join(ROOT, "venv", "bin", "python")
        py = venv_py if os.path.exists(venv_py) else sys.executable
        argv = [py, os.path.join(BIN, "run_daily.py")] + args
        py_disp = "venv/bin/python" if os.path.exists(venv_py) else shlex.quote(sys.executable)
        display_cmd = f"{py_disp} bin/run_daily.py {quoted_args}"

    return argv, display_cmd, warnings


_READONLY_CMDS = {"check", "status", "yt_auth", "yt_status", "queue_status", "upload_queue", "enqueue", "thumbnail_queue"}
_RUN_BANNER_RE = re.compile(r"\bRUN (\S+) vod=(\S+) (new|resumed)\b")


def pipeline_argv(argv):
    """Arguments after bin/run.sh or bin/run_daily.py."""
    for i, part in enumerate(argv):
        if os.path.basename(part) in ("run.sh", "run_daily.py"):
            return argv[i + 1:]
    return list(argv)


def start_identity(payload, today=None):
    """Run id and vod that run_daily will actually open. None for read-only commands.

    Uses the same resolver as bin/run_daily.py. Does not create a work dir or start a job.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    argv, _display, _warnings = build_command(payload)
    try:
        ns = rd.parse_cli(pipeline_argv(argv))
    except SystemExit as e:
        raise ValueError(f"could not parse command: {e}") from e
    if ns.cmd in _READONLY_CMDS:
        return None
    _config_path, _cfg, work_root, _oraw, _oroot, config_error = _load_cfg_and_roots(ns.config)
    if config_error:
        raise ValueError(config_error)
    run_id, mode, _note = rd.resolve_run_id(work_root, ns, today=today)
    saved = {}
    path = rd.run_json_path(work_root, run_id)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            saved = rd.saved_signature(loaded)
    asked = rd.extract_vod_id(ns.vod) if ns.vod else ""
    saved_vod = saved.get("vod") or ""
    ignored = ""
    if mode == "resumed" and saved_vod and asked and saved_vod != asked:
        vod = saved_vod
        ignored = asked
    else:
        vod = asked or saved_vod or "pending"
    ident = {
        "run_id": run_id,
        "vod_id": vod,
        "mode": mode,
        "ignored_vod": ignored,
        "note": _note or "",
    }
    if mode == "resumed" and saved:
        ident["saved_options"] = {
            k: saved[k] for k in rd.OPTION_LABELS if k in saved and saved[k] not in (None, "", False)
        }
    return ident


def _identity_for_launch(payload, warnings):
    """Attach the resolved run id, or a warning if resolution fails. Never blocks the launch."""
    try:
        return start_identity(payload), list(warnings)
    except Exception as e:
        extra = f"Could not resolve run id before start ({e}). The RUN log line is authoritative."
        return None, list(warnings) + [extra]


def extract_vod_id(val):
    """Extract an 11-char YouTube video ID from a URL or pass through a raw ID."""
    s = (val or "").strip()
    if not s:
        return ""
    m = re.search(r"(?:[?&]v=|youtu\.be/|/(?:live|shorts|embed)/)([A-Za-z0-9_-]{11})", s)
    return m.group(1) if m else s


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower()) or "custom"


def _match_creator(channel, uploader_id, channel_url, creators):
    """Match yt-dlp channel/uploader fields against configured creators."""
    hand = lambda u: (re.search(r"/@([^/?#]+)", u or "") or re.search(r"^@(.+)$", (u or "").strip()))
    cand_slugs = set()
    cand_handles = set()
    for val in (channel, uploader_id):
        s = (val or "").strip()
        if s:
            cand_slugs.add(_slug(s))
            m = hand(s)
            if m:
                cand_handles.add(m.group(1).lower())
    m_url = hand(channel_url)
    if m_url:
        cand_handles.add(m_url.group(1).lower())
    for c in creators or []:
        c_slugs = {_slug(c.get("key")), _slug(c.get("name")), _slug(c.get("search_name"))} - {"custom"}
        c_handles = {hand(ch).group(1).lower() for ch in (c.get("channels") or []) if hand(ch)}
        if (cand_handles & c_handles) or (cand_slugs & c_slugs):
            return c.get("key")
    return None


def _format_duration(secs):
    """Format duration seconds as H:MM:SS or M:SS."""
    if secs is None:
        return ""
    try:
        total = int(float(secs))
    except (TypeError, ValueError):
        return ""
    if total < 0:
        return ""
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _read_used_ids(work_root):
    """Return set of video IDs recorded in <work_root>/state/used_videos.txt."""
    used = set()
    used_path = os.path.join(work_root, "state", "used_videos.txt")
    if os.path.exists(used_path):
        try:
            with open(used_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    used.add(line.split()[0])
        except OSError:
            pass
    return used


def _yt_search(cfg, query_or_url, limit=8):
    """Run a quick flat yt-dlp search or channel tab listing."""
    y = cfg.get("ytdlp") if isinstance(cfg.get("ytdlp"), dict) else {}
    target = query_or_url if re.match(r"^(?:https?://|ytsearch\d*:)", query_or_url) else f"ytsearch{limit}:{query_or_url}"
    cmd = ytu.ytdlp_base(cfg) + ["--flat-playlist", "--playlist-end", str(limit), "-J", target]

    env = os.environ.copy()
    extra_path = "/opt/homebrew/bin:/usr/local/bin"
    cur_path = env.get("PATH", "")
    if not cur_path.startswith(extra_path):
        env["PATH"] = f"{extra_path}:{cur_path}" if cur_path else extra_path

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=45, env=env)
    if r.returncode != 0:
        err = ytu.classify_ytdlp_error(r.stderr, cfg) or ((r.stderr or r.stdout or "").strip()[-300:] or "yt-dlp search failed")
        raise RuntimeError(err)
    try:
        return json.loads(r.stdout).get("entries") or []
    except Exception:
        return []


def _heuristic_parse_intent(prompt, creators, topic_presets):
    """Deterministic fallback intent parser when llama-swap is unavailable."""
    low = prompt.lower()
    creator_key = None
    for c in creators:
        tokens = [c.get("key"), c.get("name"), c.get("search_name")]
        if any(t and t.lower() in low for t in tokens):
            creator_key = c.get("key")
            break
    topic = None
    for tp in topic_presets:
        names = [tp.get("key"), tp.get("name")] + list(tp.get("keywords") or [])
        if any(n and str(n).lower() in low for n in names):
            topic = tp.get("key")
            break
    prefer_stream = bool(re.search(r"\b(stream|vod|livestream)\b", prompt, re.I))
    clips = None
    m_clips = re.search(r"\b(\d+)\s+clips?\b", prompt, re.I)
    if m_clips:
        n = int(m_clips.group(1))
        if 1 <= n <= 50:
            clips = n
    return {
        "search_query": " ".join(prompt.split()),
        "creator_key": creator_key,
        "topic": topic,
        "prefer_stream": prefer_stream,
        "clips": clips,
        "reasoning": "Parsed locally without LLM.",
    }


def resolve_prompt(prompt, clips_default=6, config_path_raw=None, mock_llm=False, search_fn=None):
    """Use local LLM + yt-dlp search to find and rank matching YouTube videos for confirmation."""
    prompt_text = " ".join((prompt or "").split())
    if not prompt_text:
        raise ValueError("Please describe what you want clipped.")

    try:
        clips_def = int(clips_default)
        if clips_def <= 0:
            clips_def = 6
    except (TypeError, ValueError):
        clips_def = 6

    config_path = _resolve_path(config_path_raw, _default_config_path())
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                cfg = loaded

    work_root = _resolve_path(cfg.get("work_root"), os.path.dirname(config_path))
    creators = [c for c in (cfg.get("creators") or []) if isinstance(c, dict) and c.get("key")]
    raw_presets = cfg.get("topic_presets") if isinstance(cfg.get("topic_presets"), dict) else {}
    topic_presets = [
        {"key": str(k), "name": str(v.get("name") or k), "keywords": list(v.get("keywords") or [])}
        for k, v in raw_presets.items() if isinstance(v, dict)
    ]
    used_ids = _read_used_ids(work_root)

    llm_cfg = dict(cfg.get("llm") or {})
    if not llm_cfg.get("base_url"):
        llm_cfg["base_url"] = "http://127.0.0.1:8080/v1"
    if not llm_cfg.get("model"):
        llm_cfg["model"] = "qwen4-35b-a3b"
    # Keep interactive GUI resolution snappy and bounded (allow 1 retry in mock mode).
    llm_cfg["retries"] = 2 if mock_llm else 1
    llm_cfg["timeout_s"] = min(int(llm_cfg.get("timeout_s") or 60), 60)
    llm_client = llmmod.LLM(llm_cfg, mock=bool(mock_llm), log=lambda *a: None)

    creator_keys = {c["key"] for c in creators}
    creator_summary = ", ".join(f"{c['key']} ({c.get('name', c['key'])})" for c in creators) or "none"
    preset_summary = ", ".join(f"{tp['key']} ({tp['name']})" for tp in topic_presets) or "none"

    intent_schema = {
        "type": "object",
        "properties": {
            "search_query": {"type": "string"},
            "creator_key": {"type": ["string", "null"]},
            "topic": {"type": ["string", "null"]},
            "prefer_stream": {"type": "boolean"},
            "clips": {"type": ["integer", "null"]},
            "reasoning": {"type": "string"},
        },
        "required": ["search_query", "creator_key", "topic", "prefer_stream", "clips", "reasoning"],
        "additionalProperties": False,
    }

    def validate_intent(obj):
        if not isinstance(obj, dict):
            raise ValueError("intent must be an object")
        sq = " ".join(str(obj.get("search_query") or "").split())
        if not sq:
            raise ValueError("search_query must be non-empty")
        ck = obj.get("creator_key")
        if ck is not None:
            ck_str = str(ck).strip()
            ck = ck_str if ck_str in creator_keys else None
        top = obj.get("topic")
        top = " ".join(str(top).split()) if top else None
        ps = bool(obj.get("prefer_stream"))
        cl = obj.get("clips")
        if cl is not None:
            try:
                cl = int(cl)
                if cl <= 0:
                    cl = None
            except (TypeError, ValueError):
                cl = None
        rs = str(obj.get("reasoning") or "").strip() or "Parsed search query."
        return {
            "search_query": sq,
            "creator_key": ck,
            "topic": top,
            "prefer_stream": ps,
            "clips": cl,
            "reasoning": rs,
        }

    llm_used = True
    llm_note = ""
    try:
        intent = llm_client.chat_json(
            "gui_parse_intent",
            (
                "You translate a user's clip request into YouTube search parameters. "
                "Reply with ONLY valid JSON matching the schema.\n"
                f"Configured creators: {creator_summary}.\n"
                f"Configured topic_presets: {preset_summary}.\n"
                "Rules:\n"
                "- search_query: concise YouTube search query for the exact video or stream requested.\n"
                "- creator_key: exact key from Configured creators if the request clearly refers to one, else null.\n"
                "- topic: matching topic_preset key or short subject phrase if specified, else null.\n"
                "- prefer_stream: true if the user asked for a stream, VOD, or livestream; false for regular videos.\n"
                "- clips: positive integer ONLY if the user explicitly specified how many clips to make, else null.\n"
                "- reasoning: one short sentence explaining the query."
            ),
            f"User request: {prompt_text}",
            validate_intent,
            schema=intent_schema,
            max_tokens=500,
            reasoning_effort="none",
            mock_fn=lambda: _heuristic_parse_intent(prompt_text, creators, topic_presets),
        )
    except Exception as e:
        llm_used = False
        llm_note = f"Local LLM unavailable ({e}); used keyword fallback."
        intent = _heuristic_parse_intent(prompt_text, creators, topic_presets)

    searcher = search_fn or _yt_search
    try:
        raw_entries = list(searcher(cfg, intent["search_query"], 8) or [])
    except Exception as e:
        fail = {
            "ok": False,
            "error": str(e),
            "intent": intent,
            "effective_clips": intent["clips"] or clips_def,
            "pick_reason": str(e),
            "llm_used": llm_used,
            "llm_note": llm_note,
            "candidates": [],
        }
        if ytu.should_diagnose("search", e):
            report = ytu.diagnose_failure(cfg, str(e), log=None, stage="search")
            fail["diagnosis"] = report.get("items") or []
            fail["diagnosis_text"] = report.get("text") or ""
            fail["error"] = str(e) + "\n" + fail["diagnosis_text"]
            fail["pick_reason"] = fail["error"]
        return fail

    def _normalize_entries(entries):
        out = []
        seen = set()
        for e in entries:
            if not isinstance(e, dict):
                continue
            vid = extract_vod_id(e.get("id") or e.get("url") or "")
            if not vid or vid in seen:
                continue
            ls = e.get("live_status")
            if ls in ("is_live", "is_upcoming"):
                continue
            dur = e.get("duration")
            if dur is not None:
                try:
                    if float(dur) < 60:
                        continue
                except (TypeError, ValueError):
                    pass
            seen.add(vid)
            channel = e.get("channel") or e.get("uploader") or ""
            uploader_id = e.get("uploader_id") or ""
            channel_url = e.get("channel_url") or e.get("uploader_url") or ""
            matched = _match_creator(channel, uploader_id, channel_url, creators)
            out.append({
                "id": vid,
                "title": e.get("title") or vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "channel": channel,
                "duration": dur,
                "duration_text": _format_duration(dur),
                "view_count": e.get("view_count"),
                "live_status": ls,
                "thumbnail": f"https://i.ytimg.com/vi/{vid}/mqdefault.jpg",
                "used": vid in used_ids,
                "matched_creator": matched,
            })
        return out

    candidates = _normalize_entries(raw_entries)

    if intent["creator_key"] and len(candidates) < 3:
        matched_cfg = next((c for c in creators if c["key"] == intent["creator_key"]), None)
        chans = (matched_cfg or {}).get("channels") or []
        if chans:
            tab = "/streams" if intent["prefer_stream"] else "/videos"
            tab_entries = list(searcher(cfg, chans[0].rstrip("/") + tab, 8) or [])
            candidates = _normalize_entries(raw_entries + tab_entries)

    if not candidates:
        return {
            "ok": True,
            "intent": intent,
            "effective_clips": intent["clips"] or clips_def,
            "pick_reason": "No matching YouTube videos found.",
            "llm_used": llm_used,
            "llm_note": llm_note,
            "candidates": [],
        }

    pick_reason = "Ordered by YouTube search relevance."
    if llm_used and len(candidates) > 1:
        rank_schema = {
            "type": "object",
            "properties": {
                "best_index": {"type": "integer"},
                "ranked_indices": {"type": "array", "items": {"type": "integer"}},
                "why": {"type": "string"},
            },
            "required": ["best_index", "ranked_indices", "why"],
            "additionalProperties": False,
        }

        def validate_rank(obj):
            if not isinstance(obj, dict):
                raise ValueError("ranking must be an object")
            n = len(candidates)
            raw_rank = obj.get("ranked_indices") or []
            cleaned = []
            for idx in raw_rank:
                if isinstance(idx, int) and 0 <= idx < n and idx not in cleaned:
                    cleaned.append(idx)
            bi = obj.get("best_index")
            if isinstance(bi, int) and 0 <= bi < n:
                if bi in cleaned:
                    cleaned.remove(bi)
                cleaned.insert(0, bi)
            if not cleaned:
                raise ValueError("no valid candidate indices in ranking")
            for idx in range(n):
                if idx not in cleaned:
                    cleaned.append(idx)
            why = str(obj.get("why") or "").strip() or "Selected by local model."
            return {"ranked_indices": cleaned, "why": why}

        lines = []
        for idx, c in enumerate(candidates):
            views = f"{c['view_count']:,} views" if isinstance(c.get("view_count"), int) else "views unknown"
            dur_s = c["duration_text"] or "duration unknown"
            used_tag = " [ALREADY CLIPPED]" if c["used"] else ""
            lines.append(f"[{idx}] {c['title']} | {c['channel'] or 'Unknown'} | {dur_s} | {views}{used_tag}")

        try:
            ranked = llm_client.chat_json(
                "gui_rank_candidates",
                (
                    "You pick the YouTube video that best matches the user's clip request. "
                    "Reply with ONLY valid JSON matching the schema.\n"
                    f"Prefer full streams/VODs (>= 1h): {intent['prefer_stream']}.\n"
                    "Avoid clips/highlights/reuploads from third-party channels when the original channel is available."
                ),
                f"User request: {prompt_text}\nCandidates:\n" + "\n".join(lines),
                validate_rank,
                schema=rank_schema,
                max_tokens=400,
                reasoning_effort="none",
                mock_fn=lambda: {
                    "best_index": 0,
                    "ranked_indices": list(range(len(candidates))),
                    "why": "Mock ranking selected top matching candidate.",
                },
            )
            candidates = [candidates[i] for i in ranked["ranked_indices"]]
            pick_reason = ranked["why"]
        except Exception as e:
            if not llm_note:
                llm_note = f"Ranking fallback ({e}); showing YouTube order."

    candidates = candidates[:6]
    return {
        "ok": True,
        "intent": intent,
        "effective_clips": intent["clips"] or clips_def,
        "pick_reason": pick_reason,
        "llm_used": llm_used,
        "llm_note": llm_note,
        "candidates": candidates,
    }


class Runner:
    """Thread-safe single-process subprocess manager with incremental log buffering."""

    def __init__(self):
        self._lock = threading.Lock()
        self.proc = None
        self.running = False
        self.pid = None
        self.argv = []
        self.cmd_display = ""
        self.started_at = None
        self.ended_at = None
        self.exit_code = None
        self.result_json = None
        self.run_identity = None
        self.logs = []
        self.base_offset = 0
        self.progress_tracker = log_progress.LogProgressTracker()

    def _note_run_line(self, line):
        m = _RUN_BANNER_RE.search(line or "")
        if not m:
            return
        prev = self.run_identity or {}
        self.run_identity = {
            "run_id": m.group(1),
            "vod_id": m.group(2),
            "mode": m.group(3),
            "ignored_vod": prev.get("ignored_vod") or "",
            "note": prev.get("note") or "",
        }

    def _append_line(self, line):
        with self._lock:
            self._note_run_line(line)
            self.progress_tracker.feed(line)
            self.logs.append(line)
            if len(self.logs) > MAX_LOG_LINES:
                drop = len(self.logs) - MAX_LOG_LINES
                del self.logs[:drop]
                self.base_offset += drop
            if line.startswith("RESULT "):
                try:
                    self.result_json = json.loads(line[7:])
                except Exception:
                    pass

    def _reader(self, proc):
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    self._append_line(raw.rstrip("\r\n"))
        except Exception as e:
            self._append_line(f"[gui] Log reader error: {e}")
        finally:
            code = proc.wait()
            with self._lock:
                self.exit_code = code
                self.ended_at = dt.datetime.now().isoformat(timespec="seconds")
                self.running = False
                self.proc = None

    def start(self, argv, cmd_display, run_identity=None):
        with self._lock:
            if self.running:
                raise RuntimeError("A job is already running")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            extra_path = "/opt/homebrew/opt/ffmpeg-full/bin:/opt/homebrew/bin:/usr/local/bin"
            cur_path = env.get("PATH", "")
            if not cur_path.startswith(extra_path):
                env["PATH"] = f"{extra_path}:{cur_path}" if cur_path else extra_path

            proc = subprocess.Popen(
                argv,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=True,
                env=env,
            )
            self.proc = proc
            self.running = True
            self.pid = proc.pid
            self.argv = list(argv)
            self.cmd_display = cmd_display
            self.started_at = dt.datetime.now().isoformat(timespec="seconds")
            self.ended_at = None
            self.exit_code = None
            self.result_json = None
            self.run_identity = dict(run_identity) if run_identity else None
            banner = ""
            if self.run_identity and self.run_identity.get("run_id"):
                banner = " " + rd.format_run_banner(
                    self.run_identity["run_id"],
                    self.run_identity.get("vod_id"),
                    self.run_identity.get("mode") or "new",
                )
            self.logs = [f"[gui] Started (pid={proc.pid}):{banner} {cmd_display}"]
            self._note_run_line(self.logs[0])
            self.progress_tracker.start(argv=argv, cmd_display=cmd_display, run_identity=self.run_identity)
            self.progress_tracker.feed(self.logs[0])
            self.base_offset = 0

        t = threading.Thread(target=self._reader, args=(proc,), daemon=True)
        t.start()
        return proc.pid

    def stop(self):
        with self._lock:
            proc = self.proc
            running = self.running
        if not proc or not running:
            return False
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return False
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

        deadline = time.time() + 3.0
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._append_line("[gui] Process terminated by user.")
        return True

    def clear(self):
        with self._lock:
            self.base_offset += len(self.logs)
            self.logs = []
            if not self.running:
                self.result_json = None
                self.progress_tracker.reset()

    def status(self):
        with self._lock:
            return {
                "running": self.running,
                "pid": self.pid,
                "argv": self.argv,
                "cmd_display": self.cmd_display,
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "exit_code": self.exit_code,
                "result_json": self.result_json,
                "run_identity": self.run_identity,
                "total_lines": self.base_offset + len(self.logs),
                "progress": self.progress_tracker.snapshot(
                    running=self.running,
                    exit_code=self.exit_code,
                    result_json=self.result_json,
                    started_at=self.started_at,
                    ended_at=self.ended_at,
                ),
            }

    def get_logs(self, offset=0):
        with self._lock:
            req_offset = max(0, int(offset))
            total = self.base_offset + len(self.logs)
            if req_offset < self.base_offset:
                start_idx = 0
                actual_offset = self.base_offset
            else:
                start_idx = req_offset - self.base_offset
                actual_offset = req_offset
            lines = self.logs[start_idx:]
            return {
                "offset": actual_offset,
                "next_offset": total,
                "lines": lines,
                "running": self.running,
                "pid": self.pid,
                "cmd_display": self.cmd_display,
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "exit_code": self.exit_code,
                "result_json": self.result_json,
                "run_identity": self.run_identity,
                "progress": self.progress_tracker.snapshot(
                    running=self.running,
                    exit_code=self.exit_code,
                    result_json=self.result_json,
                    started_at=self.started_at,
                    ended_at=self.ended_at,
                ),
            }


RUNNER = Runner()


def parse_byte_range(range_header, file_size):
    """Parse a single HTTP Range header ('bytes=...') into (start, end) inclusive, or None."""
    if not range_header:
        return None
    hdr = str(range_header).strip()
    if not hdr.lower().startswith("bytes="):
        return None
    spec = hdr[6:].strip()
    if "," in spec:
        return None
    m = re.match(r"^(\d*)-(\d*)$", spec)
    if not m:
        raise ValueError("Invalid range")
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        raise ValueError("Invalid range")
    if file_size <= 0:
        raise ValueError("Range not satisfiable")
    if start_s == "":
        suffix = int(end_s)
        if suffix <= 0:
            raise ValueError("Invalid range")
        start = max(0, file_size - suffix)
        end = file_size - 1
    elif end_s == "":
        start = int(start_s)
        if start >= file_size:
            raise ValueError("Range not satisfiable")
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s)
        if start >= file_size or end < start:
            raise ValueError("Range not satisfiable")
        end = min(end, file_size - 1)
    return start, end


class GUIHandler(BaseHTTPRequestHandler):
    server_version = "ClipperGUI/1.0"

    def log_message(self, format, *args):
        # Suppress noisy per-poll HTTP access logs in terminal.
        pass

    def _redirect_uri(self):
        host, port = self.server.server_address[:2]
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        return f"http://{host}:{port}/api/youtube/oauth/callback"

    def _send_html(self, code, html_str):
        body = html_str.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _youtube_status_payload(self, config_param=None, verify_live=True):
        config_path, cfg, work_root, _, _, config_error = _load_cfg_and_roots(config_param)
        st = YT.get_connection_status(cfg, work_root, verify_live=verify_live)
        st["ok"] = True
        st["config_path"] = config_path
        st["config_error"] = config_error
        st["redirect_uri"] = self._redirect_uri()
        st["thumbnail"] = TH.resolve_thumbnail_cfg(cfg)
        st["categories"] = YT.YOUTUBE_CATEGORIES
        return st

    def _youtube_queue_payload(self, config_param=None):
        config_path, cfg, work_root, _, _, config_error = _load_cfg_and_roots(config_param)
        yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
        st = YT.get_connection_status(cfg, work_root, verify_live=False)
        q_data = YQ.load_queue(yt_cfg["queue_path"])
        summary = YQ.plan_upload_batches(q_data, yt_cfg, connected=st["connected"])
        storage = YQ.compute_storage_stats(q_data, yt_cfg, work_root)
        plist_path = os.path.expanduser("~/Library/LaunchAgents/com.clippipeline.upload-queue.plist")
        return {
            "ok": True,
            "config_path": config_path,
            "config_error": config_error,
            "channel_name": str(cfg.get("channel_name") or "").strip(),
            "queue_path": yt_cfg["queue_path"],
            "connected": st["connected"],
            "launchd_installed": os.path.exists(plist_path),
            "managed_storage": yt_cfg["managed_storage"],
            "delete_files_on_remove": yt_cfg["delete_files_on_remove"],
            "storage": storage,
            **summary,
            "items": q_data.get("items") or [],
            "batches": (q_data.get("batches") or [])[-15:],
        }

    def _serve_queue_video(self, qs, head_only=False):
        def _send_err(code, msg):
            if head_only:
                self.send_response(code)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send_json(code, {"ok": False, "error": msg})

        item_id = (qs.get("id") or [""])[0].strip()
        cfg_param = (qs.get("config") or [None])[0]
        if not item_id:
            _send_err(400, "id query parameter is required")
            return

        _, cfg, work_root, _, output_root, config_error = _load_cfg_and_roots(cfg_param)
        if config_error:
            _send_err(400, config_error)
            return

        yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
        q_data = YQ.load_queue(yt_cfg["queue_path"])
        item = next((it for it in (q_data.get("items") or []) if it.get("id") == item_id), None)
        if not item:
            _send_err(404, f"Queue item not found: {item_id}")
            return

        mp4_path = YQ.resolve_item_mp4(item)
        if not mp4_path or not YQ.is_safe_mp4_path(mp4_path, work_root, output_root=output_root):
            _send_err(404, f"Clip MP4 not found for {item_id}")
            return

        try:
            file_size = os.path.getsize(mp4_path)
        except OSError:
            _send_err(404, f"Clip MP4 not found for {item_id}")
            return

        try:
            byte_range = parse_byte_range(self.headers.get("Range"), file_size)
        except ValueError:
            self.send_response(416)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if byte_range is not None:
            start, end = byte_range
            status = 206
            length = end - start + 1
            content_range = f"bytes {start}-{end}/{file_size}"
        else:
            start = 0
            status = 200
            length = file_size
            content_range = None

        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(length))
        if content_range:
            self.send_header("Content-Range", content_range)
        self.end_headers()

        if head_only or length == 0:
            return

        try:
            with open(mp4_path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _send_image_file(self, path, head_only=False):
        ext = os.path.splitext(path)[1].lower()
        ctype = "image/png" if ext == ".png" else "image/jpeg"
        try:
            size = os.path.getsize(path)
        except OSError:
            self._send_json(404, {"ok": False, "error": "Image not found"})
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        if head_only or size == 0:
            return
        try:
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _load_queue_item_ctx(self, item_id, cfg_param):
        if not item_id:
            raise ValueError("id is required")
        config_path, cfg, work_root, _, output_root, config_error = _load_cfg_and_roots(cfg_param)
        if config_error:
            raise ValueError(config_error)
        yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
        q_data = YQ.load_queue(yt_cfg["queue_path"])
        item = next((it for it in (q_data.get("items") or []) if it.get("id") == item_id), None)
        if not item:
            raise LookupError(f"Queue item not found: {item_id}")
        return config_path, cfg, work_root, output_root, yt_cfg, q_data, item

    def _serve_queue_thumbnail(self, qs, head_only=False):
        def _send_err(code, msg):
            if head_only:
                self.send_response(code)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send_json(code, {"ok": False, "error": msg})

        item_id = (qs.get("id") or [""])[0].strip()
        cfg_param = (qs.get("config") or [None])[0]
        try:
            _, _, work_root, output_root, _, _, item = self._load_queue_item_ctx(item_id, cfg_param)
        except ValueError as e:
            _send_err(400, str(e))
            return
        except LookupError as e:
            _send_err(404, str(e))
            return

        thumb_path = YQ.resolve_item_thumb(item)
        if not thumb_path or not YQ.is_safe_thumb_path(thumb_path, work_root, output_root=output_root):
            _send_err(404, f"Thumbnail not found for {item_id}")
            return
        self._send_image_file(thumb_path, head_only=head_only)

    def _serve_queue_thumb_candidates(self, qs):
        item_id = (qs.get("id") or [""])[0].strip()
        cfg_param = (qs.get("config") or [None])[0]
        refresh = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
        try:
            _, cfg, work_root, output_root, _, _, item = self._load_queue_item_ctx(item_id, cfg_param)
        except ValueError as e:
            self._send_json(400, {"ok": False, "error": str(e)})
            return
        except LookupError as e:
            self._send_json(404, {"ok": False, "error": str(e)})
            return

        try:
            cands, source_kind = TH.get_queue_item_candidates(item, cfg, work_root, force_extract=refresh, log=lambda *a: None)
        except FileNotFoundError as e:
            self._send_json(404, {"ok": False, "error": str(e)})
            return
        except Exception as e:
            self._send_json(500, {"ok": False, "error": str(e)})
            return

        thumb_path = YQ.resolve_item_thumb(item)
        thumb_exists = bool(thumb_path and YQ.is_safe_thumb_path(thumb_path, work_root, output_root=output_root))
        tmeta = dict(item.get("thumbnail") or {})
        out_cands = [
            {
                "idx": c.get("idx", i),
                "t": c.get("t", 0.0),
                "heuristic_score": c.get("heuristic_score", 0.0),
                "faces": len([f for f in (c.get("faces") or []) if f[4] >= 0.65]),
                "is_peak": bool(c.get("is_peak")),
                "is_bad": bool(c.get("is_bad")),
            }
            for i, c in enumerate(cands)
        ]
        self._send_json(200, {
            "ok": True,
            "id": item_id,
            "source": source_kind,
            "thumb_exists": thumb_exists,
            "thumbnail": tmeta,
            "default_headline": tmeta.get("headline") or TH.derive_thumbnail_headline(item.get("title_note") or item.get("title") or ""),
            "candidates": out_cands,
        })

    def _serve_queue_thumb_candidate_img(self, qs, head_only=False):
        def _send_err(code, msg):
            if head_only:
                self.send_response(code)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send_json(code, {"ok": False, "error": msg})

        item_id = (qs.get("id") or [""])[0].strip()
        cfg_param = (qs.get("config") or [None])[0]
        raw_idx = (qs.get("idx") or [""])[0].strip()
        try:
            idx = int(raw_idx)
            if idx < 0:
                raise ValueError()
        except ValueError:
            _send_err(400, "idx must be a non-negative integer")
            return

        try:
            _, _, work_root, _, _, _, _ = self._load_queue_item_ctx(item_id, cfg_param)
        except ValueError as e:
            _send_err(400, str(e))
            return
        except LookupError as e:
            _send_err(404, str(e))
            return

        cache_dir = os.path.realpath(TH.queue_item_cache_dir(work_root, item_id))
        cand_path = os.path.realpath(os.path.join(cache_dir, f"cand_{idx}.jpg"))
        if not YQ._is_strictly_inside(cand_path, cache_dir) or not os.path.isfile(cand_path):
            _send_err(404, f"Candidate frame {idx} not found for {item_id}")
            return
        self._send_image_file(cand_path, head_only=head_only)

    def _handle_oauth_callback(self, qs):
        err = (qs.get("error") or [""])[0]
        err_desc = (qs.get("error_description") or [""])[0]
        state = (qs.get("state") or [""])[0]
        code = (qs.get("code") or [""])[0]

        now = time.time()
        with OAUTH_LOCK:
            expired = [k for k, v in OAUTH_PENDING.items() if now - v["created_at"] > OAUTH_TTL_S]
            for k in expired:
                OAUTH_PENDING.pop(k, None)
            pending = OAUTH_PENDING.pop(state, None) if state else None

        if not pending:
            self._send_html(
                400,
                YT.render_oauth_result_html(
                    False,
                    "Invalid or Expired Session",
                    "OAuth state mismatch or session expired. Close this tab and click Connect YouTube Account again.",
                    post_message=True,
                ),
            )
            return

        if err:
            detail = f"{err}: {err_desc}" if err_desc else err
            self._send_html(
                400,
                YT.render_oauth_result_html(False, "Google Sign-In Cancelled", detail, post_message=True),
            )
            return

        if not code:
            self._send_html(
                400,
                YT.render_oauth_result_html(
                    False,
                    "Missing Authorization Code",
                    "Google did not return an authorization code.",
                    post_message=True,
                ),
            )
            return

        try:
            _, cfg, work_root, _, _, config_error = _load_cfg_and_roots(pending.get("config_path"))
            if config_error:
                raise YT.YouTubeAuthError(config_error)
            yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
            client_info = YT.parse_client_secrets(yt_cfg["client_secrets_path"])
            token_data = YT.exchange_code_for_token(
                client_info, code, pending["redirect_uri"], pending["code_verifier"]
            )
            channel = YT.fetch_channel_info(token_data["access_token"])
            token_data["channel"] = channel
            YT.save_token(yt_cfg["token_path"], token_data)
            self._send_html(
                200,
                YT.render_oauth_result_html(
                    True,
                    "YouTube Account Connected",
                    "Authorization saved. This window will close automatically.",
                    channel=channel,
                    post_message=True,
                ),
            )
        except Exception as e:
            self._send_html(
                400,
                YT.render_oauth_result_html(False, "YouTube Connection Failed", str(e), post_message=True),
            )

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            try:
                with open(HTML_PATH, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError as e:
                self._send_json(500, {"ok": False, "error": f"Unable to read gui.html: {e}"})
            return

        if path == "/api/meta":
            cfg_param = (qs.get("config") or [None])[0]
            self._send_json(200, load_meta(cfg_param))
            return

        if path == "/api/youtube/status":
            cfg_param = (qs.get("config") or [None])[0]
            verify_raw = (qs.get("verify") or ["1"])[0]
            verify_live = verify_raw not in ("0", "false", "no")
            self._send_json(200, self._youtube_status_payload(cfg_param, verify_live=verify_live))
            return

        if path == "/api/youtube/queue":
            cfg_param = (qs.get("config") or [None])[0]
            self._send_json(200, self._youtube_queue_payload(cfg_param))
            return

        if path == "/api/youtube/queue/video":
            self._serve_queue_video(qs, head_only=False)
            return

        if path == "/api/youtube/queue/thumbnail":
            self._serve_queue_thumbnail(qs, head_only=False)
            return

        if path == "/api/youtube/queue/thumbnail/candidates":
            self._serve_queue_thumb_candidates(qs)
            return

        if path == "/api/youtube/queue/thumbnail/candidate":
            self._serve_queue_thumb_candidate_img(qs, head_only=False)
            return

        if path == "/api/youtube/oauth/callback":
            self._handle_oauth_callback(qs)
            return

        if path == "/api/status":
            self._send_json(200, RUNNER.status())
            return

        if path == "/api/logs":
            raw_off = (qs.get("offset") or ["0"])[0]
            try:
                offset = max(0, int(raw_off))
            except ValueError:
                offset = 0
            self._send_json(200, RUNNER.get_logs(offset))
            return

        self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

    def do_HEAD(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if path == "/api/youtube/queue/video":
            self._serve_queue_video(qs, head_only=True)
            return
        if path == "/api/youtube/queue/thumbnail":
            self._serve_queue_thumbnail(qs, head_only=True)
            return
        if path == "/api/youtube/queue/thumbnail/candidate":
            self._serve_queue_thumb_candidate_img(qs, head_only=True)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path

        if path == "/api/youtube/credentials":
            try:
                payload = self._read_json_body()
                config_param = payload.get("config")
                config_path, cfg, work_root, _, _, config_error = _load_cfg_and_roots(config_param)
                if config_error:
                    raise ValueError(config_error)
                yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
                raw_json = payload.get("client_secrets_json")
                if raw_json is not None and str(raw_json).strip():
                    source = raw_json if isinstance(raw_json, dict) else str(raw_json)
                else:
                    cid = str(payload.get("client_id") or "").strip()
                    csec = str(payload.get("client_secret") or "").strip()
                    if not cid or not csec:
                        raise ValueError("Provide a client_secret.json file/JSON or both Client ID and Client Secret.")
                    source = {"client_id": cid, "client_secret": csec}
                YT.save_client_secrets(yt_cfg["client_secrets_path"], source)
                self._send_json(200, self._youtube_status_payload(config_path, verify_live=False))
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/youtube/settings":
            try:
                payload = self._read_json_body()
                config_param = payload.get("config")
                config_path, cfg, work_root, _, _, config_error = _load_cfg_and_roots(config_param)
                if config_error:
                    raise ValueError(config_error)
                incoming = payload.get("settings") if isinstance(payload.get("settings"), dict) else payload
                yt_section = dict(cfg.get("youtube") or {}) if isinstance(cfg.get("youtube"), dict) else {}

                if "enabled" in incoming:
                    yt_section["enabled"] = bool(incoming["enabled"])
                if "privacy_status" in incoming:
                    priv = str(incoming["privacy_status"] or "").strip().lower()
                    if priv not in PRIVACY_MODES:
                        raise ValueError(f"privacy_status must be one of: {', '.join(PRIVACY_MODES)}")
                    yt_section["privacy_status"] = priv
                if "category_id" in incoming:
                    cat = str(incoming["category_id"] or "").strip().lower()
                    if cat != "auto" and not cat.isdigit():
                        raise ValueError("category_id must be 'auto' or a numeric YouTube category ID")
                    yt_section["category_id"] = cat
                if "made_for_kids" in incoming:
                    yt_section["made_for_kids"] = bool(incoming["made_for_kids"])
                if "append_shorts_hashtag" in incoming:
                    yt_section["append_shorts_hashtag"] = bool(incoming["append_shorts_hashtag"])
                if "include_source_credit" in incoming:
                    yt_section["include_source_credit"] = bool(incoming["include_source_credit"])
                if "notify_subscribers" in incoming:
                    yt_section["notify_subscribers"] = bool(incoming["notify_subscribers"])
                if "default_language" in incoming:
                    yt_section["default_language"] = str(incoming["default_language"] or "").strip()
                if "schedule_spacing_hours" in incoming:
                    yt_section["schedule_spacing_hours"] = _parse_non_negative_float(
                        incoming["schedule_spacing_hours"], "schedule_spacing_hours"
                    )
                if "schedule_delay_minutes" in incoming:
                    yt_section["schedule_delay_minutes"] = _parse_non_negative_int(
                        incoming["schedule_delay_minutes"], "schedule_delay_minutes"
                    )
                if "max_uploads_per_run" in incoming:
                    yt_section["max_uploads_per_run"] = _parse_positive_int(
                        incoming["max_uploads_per_run"], "max_uploads_per_run"
                    )
                if "auto_enqueue" in incoming:
                    yt_section["auto_enqueue"] = bool(incoming["auto_enqueue"])
                if "auto_drain_on_all" in incoming:
                    yt_section["auto_drain_on_all"] = bool(incoming["auto_drain_on_all"])
                if "daily_upload_limit" in incoming:
                    yt_section["daily_upload_limit"] = _parse_positive_int(
                        incoming["daily_upload_limit"], "daily_upload_limit"
                    )
                if "queue_order" in incoming:
                    qo = str(incoming["queue_order"] or "").strip().lower()
                    if qo not in QUEUE_ORDERS:
                        raise ValueError(f"queue_order must be one of: {', '.join(QUEUE_ORDERS)}")
                    yt_section["queue_order"] = qo
                if "managed_storage" in incoming:
                    yt_section["managed_storage"] = bool(incoming["managed_storage"])
                if "auto_cleanup_after_upload" in incoming:
                    yt_section["auto_cleanup_after_upload"] = bool(incoming["auto_cleanup_after_upload"])
                if "delete_files_on_remove" in incoming:
                    yt_section["delete_files_on_remove"] = bool(incoming["delete_files_on_remove"])

                cfg["youtube"] = yt_section
                thumb_incoming = payload.get("thumbnail") if isinstance(payload.get("thumbnail"), dict) else None
                if thumb_incoming is not None:
                    th_section = dict(cfg.get("thumbnail") or {}) if isinstance(cfg.get("thumbnail"), dict) else {}
                    if "enabled" in thumb_incoming:
                        th_section["enabled"] = bool(thumb_incoming["enabled"])
                    if "mode" in thumb_incoming:
                        tm = str(thumb_incoming["mode"] or "edited").strip().lower()
                        if tm not in THUMB_MODES:
                            raise ValueError(f"thumbnail.mode must be one of: {', '.join(THUMB_MODES)}")
                        th_section["mode"] = tm
                    for bkey in ("upload_to_youtube", "use_vision", "text_overlay", "color_pop", "vignette"):
                        if bkey in thumb_incoming:
                            th_section[bkey] = bool(thumb_incoming[bkey])
                    cfg["thumbnail"] = th_section

                tmp = f"{config_path}.{os.getpid()}.tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2)
                    f.write("\n")
                os.replace(tmp, config_path)
                self._send_json(200, self._youtube_status_payload(config_path, verify_live=False))
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/youtube/auth/start":
            try:
                payload = self._read_json_body()
                config_param = payload.get("config")
                config_path, cfg, work_root, _, _, config_error = _load_cfg_and_roots(config_param)
                if config_error:
                    raise ValueError(config_error)
                yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
                client_info = YT.parse_client_secrets(yt_cfg["client_secrets_path"])
                state = secrets.token_urlsafe(24)
                code_verifier, code_challenge = YT.build_pkce_pair()
                redirect_uri = self._redirect_uri()
                auth_url = YT.build_auth_url(client_info, redirect_uri, state, code_challenge)
                now = time.time()
                with OAUTH_LOCK:
                    expired = [k for k, v in OAUTH_PENDING.items() if now - v["created_at"] > OAUTH_TTL_S]
                    for k in expired:
                        OAUTH_PENDING.pop(k, None)
                    OAUTH_PENDING[state] = {
                        "created_at": now,
                        "code_verifier": code_verifier,
                        "redirect_uri": redirect_uri,
                        "config_path": config_path,
                    }
                self._send_json(200, {"ok": True, "auth_url": auth_url, "redirect_uri": redirect_uri})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/youtube/disconnect":
            try:
                payload = self._read_json_body()
                config_param = payload.get("config")
                config_path, cfg, work_root, _, _, config_error = _load_cfg_and_roots(config_param)
                if config_error:
                    raise ValueError(config_error)
                yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
                removed = YT.disconnect(yt_cfg["token_path"])
                st = self._youtube_status_payload(config_path, verify_live=False)
                st["removed"] = removed
                self._send_json(200, st)
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/youtube/queue/enqueue":
            try:
                payload = self._read_json_body()
                config_param = payload.get("config")
                config_path, cfg, work_root, _, _, config_error = _load_cfg_and_roots(config_param)
                if config_error:
                    raise ValueError(config_error)
                run_id = str(payload.get("run_id") or "").strip()
                if not run_id:
                    raise ValueError("run_id is required")
                run_path = os.path.join(work_root, "work", run_id, "run.json")
                if not os.path.exists(run_path):
                    raise ValueError(f"Run not found: {run_id}")
                with open(run_path, "r", encoding="utf-8") as f:
                    run_data = json.load(f)
                yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
                only_raw = str(payload.get("only") or "").strip()
                only = {x.strip().zfill(2) for x in only_raw.split(",") if x.strip()} if only_raw else None
                eq = YQ.enqueue_run_clips(
                    work_root, run_data, yt_cfg, only=only, force=bool(payload.get("force"))
                )
                out = self._youtube_queue_payload(config_path)
                out["enqueued"] = eq
                self._send_json(200, out)
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/youtube/queue/thumbnail/generate":
            try:
                payload = self._read_json_body()
                item_id = str(payload.get("id") or payload.get("item_id") or "").strip()
                config_param = payload.get("config")
                config_path, cfg, work_root, output_root, yt_cfg, q_data, item = self._load_queue_item_ctx(
                    item_id, config_param
                )
                overrides = {}
                if payload.get("mode") is not None:
                    m = str(payload["mode"]).strip().lower()
                    if m not in ("edited", "best_frame"):
                        raise ValueError("mode must be 'edited' or 'best_frame'")
                    overrides["mode"] = m
                if payload.get("composition") is not None:
                    comp = str(payload["composition"]).strip().lower()
                    if comp not in TH.COMPOSITIONS:
                        raise ValueError(f"composition must be one of: {', '.join(TH.COMPOSITIONS)}")
                    overrides["composition"] = comp
                if payload.get("focal_x") is not None and str(payload["focal_x"]).strip() != "":
                    fx = int(payload["focal_x"])
                    overrides["focal_x"] = max(10, min(90, fx))
                if payload.get("candidate_idx") is not None and str(payload["candidate_idx"]).strip() != "":
                    overrides["candidate_idx"] = int(payload["candidate_idx"])
                if payload.get("headline") is not None:
                    overrides["headline"] = str(payload["headline"])
                if payload.get("text_position") is not None:
                    tp = str(payload["text_position"]).strip().lower()
                    if tp not in TH.TEXT_POSITIONS:
                        raise ValueError(f"text_position must be one of: {', '.join(TH.TEXT_POSITIONS)}")
                    overrides["text_position"] = tp
                if payload.get("accent_color") is not None:
                    ac = str(payload["accent_color"]).strip().lower()
                    if ac not in TH.ACCENT_COLORS:
                        raise ValueError(f"accent_color must be one of: {', '.join(TH.ACCENT_COLORS)}")
                    overrides["accent_color"] = ac
                for bkey in ("use_vision", "color_pop", "vignette", "text_overlay"):
                    if bkey in payload and payload[bkey] is not None:
                        overrides[bkey] = bool(payload[bkey])

                tcfg = TH.resolve_thumbnail_cfg(cfg)
                want_vision = overrides.get("use_vision", tcfg["use_vision"]) and overrides.get("candidate_idx") is None
                llm_client = None
                if want_vision:
                    llm_cfg = dict(cfg.get("llm") or {})
                    if not llm_cfg.get("base_url"):
                        llm_cfg["base_url"] = "http://127.0.0.1:8080/v1"
                    if not llm_cfg.get("model"):
                        llm_cfg["model"] = "qwen4-35b-a3b"
                    llm_cfg["retries"] = 1
                    llm_cfg["timeout_s"] = min(int(llm_cfg.get("timeout_s") or 60), 60)
                    ok_srv, _, _ = llmmod.check_server(llm_cfg)
                    if ok_srv:
                        llm_client = llmmod.LLM(llm_cfg, mock=bool(payload.get("mock_llm", False)), log=lambda *a: None)

                meta = TH.generate_for_queue_item(
                    item,
                    cfg,
                    work_root,
                    output_root=output_root,
                    llm_client=llm_client,
                    force_extract=bool(payload.get("refresh", False)),
                    overrides=overrides,
                    log=lambda *a: None,
                )
                YQ.save_queue(yt_cfg["queue_path"], q_data)
                YQ.sync_thumbnail_back_to_run(work_root, item, meta)
                out = self._youtube_queue_payload(config_path)
                out["thumbnail"] = meta
                self._send_json(200, out)
            except LookupError as e:
                self._send_json(404, {"ok": False, "error": str(e)})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/youtube/queue/action":
            try:
                payload = self._read_json_body()
                config_param = payload.get("config")
                config_path, cfg, work_root, _, output_root, config_error = _load_cfg_and_roots(config_param)
                if config_error:
                    raise ValueError(config_error)
                yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
                action = str(payload.get("action") or "").strip()
                delete_files = (
                    bool(payload["delete_files"])
                    if "delete_files" in payload
                    else bool(yt_cfg.get("delete_files_on_remove", True))
                )
                cleanup_stats = {}
                YQ.mutate_queue(
                    yt_cfg["queue_path"],
                    action,
                    item_id=payload.get("item_id"),
                    item_ids=payload.get("item_ids"),
                    batch_id=payload.get("batch_id"),
                    run_id=payload.get("run_id"),
                    delete_files=delete_files,
                    work_root=work_root,
                    output_root=output_root,
                    cleanup_stats=cleanup_stats,
                )
                out = self._youtube_queue_payload(config_path)
                out["cleanup"] = cleanup_stats
                self._send_json(200, out)
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/build":
            try:
                payload = self._read_json_body()
                argv, cmd_display, warnings = build_command(payload)
                identity, warnings = _identity_for_launch(payload, warnings)
                body = {
                    "ok": True,
                    "argv": argv,
                    "cmd_display": cmd_display,
                    "warnings": warnings,
                    "run_identity": identity,
                }
                if identity:
                    body["run_id"] = identity["run_id"]
                    body["vod_id"] = identity["vod_id"]
                    body["run_mode"] = identity["mode"]
                self._send_json(200, body)
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/run":
            try:
                payload = self._read_json_body()
                argv, cmd_display, warnings = build_command(payload)
                identity, warnings = _identity_for_launch(payload, warnings)
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
                return
            try:
                pid = RUNNER.start(argv, cmd_display, identity)
                body = {
                    "ok": True,
                    "pid": pid,
                    "argv": argv,
                    "cmd_display": cmd_display,
                    "warnings": warnings,
                    "run_identity": identity,
                }
                if identity:
                    body["run_id"] = identity["run_id"]
                    body["vod_id"] = identity["vod_id"]
                    body["run_mode"] = identity["mode"]
                self._send_json(200, body)
            except RuntimeError as e:
                self._send_json(409, {"ok": False, "error": str(e)})
            except Exception as e:
                self._send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/stop":
            stopped = RUNNER.stop()
            self._send_json(200, {"ok": True, "stopped": stopped})
            return

        if path == "/api/clear":
            RUNNER.clear()
            self._send_json(200, {"ok": True})
            return

        if path == "/api/resolve":
            payload = {}
            try:
                payload = self._read_json_body()
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object")
                res = resolve_prompt(
                    prompt=payload.get("prompt"),
                    clips_default=payload.get("clips", 6),
                    config_path_raw=payload.get("config"),
                    mock_llm=bool(payload.get("mock_llm", False)),
                )
                self._send_json(200, res)
            except ValueError as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                body = {"ok": False, "error": str(e)}
                if ytu.should_diagnose("search", e):
                    try:
                        _cp, cfg, *_rest = _load_cfg_and_roots((payload or {}).get("config"))
                        report = ytu.diagnose_failure(cfg, str(e), log=None, stage="search")
                        body["diagnosis"] = report.get("items") or []
                        body["diagnosis_text"] = report.get("text") or ""
                        body["error"] = str(e) + "\n" + body["diagnosis_text"]
                    except Exception:
                        pass
                self._send_json(500, body)
            return

        self._send_json(404, {"ok": False, "error": f"Not found: {path}"})


def create_server(host="127.0.0.1", port=8765, fallback_ephemeral=True):
    """Create ThreadingHTTPServer, falling back to ephemeral port if default 8765 is busy."""
    try:
        return ThreadingHTTPServer((host, port), GUIHandler)
    except OSError as e:
        if fallback_ephemeral and port != 0 and e.errno == errno.EADDRINUSE:
            return ThreadingHTTPServer((host, 0), GUIHandler)
        raise


def main():
    ap = argparse.ArgumentParser(description="Local web GUI for Clipper Agent (bin/run_daily.py)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765; 0 = auto)")
    ap.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    args = ap.parse_args()

    srv = create_server(args.host, args.port, fallback_ephemeral=(args.port == 8765))
    actual_host, actual_port = srv.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"Clipper Agent GUI running at {url}", flush=True)

    if not args.no_open:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    def _shutdown_handler(signum, frame):
        RUNNER.stop()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown_handler)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        RUNNER.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
