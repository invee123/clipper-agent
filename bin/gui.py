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
DEFAULT_CONFIG = os.path.join(ROOT, "config.json")
HTML_PATH = os.path.join(BIN, "gui.html")

STAGES = ["find_vod", "fetch", "pick", "download", "layout", "render", "qa", "deliver"]
COMMANDS = ["all", "check", "status", "render_example", "retitle", "retrim"] + STAGES
LAYOUT_MODES = ["auto", "smart", "face", "blur", "crop"]
MAX_LOG_LINES = 15000


def _resolve_path(raw_path, default_path=None):
    """Resolve user-provided path against ROOT if relative; expand ~."""
    s = (raw_path or "").strip()
    if not s:
        return os.path.abspath(default_path) if default_path else ""
    expanded = os.path.expanduser(s)
    if not os.path.isabs(expanded):
        expanded = os.path.join(ROOT, expanded)
    return os.path.abspath(expanded)


def _compute_next_creator(work_root, creators, first_creator):
    """Compute next daily creator matching bin/run_daily.py alternation logic."""
    keys = [c.get("key") for c in creators if c.get("key")]
    if not keys:
        return first_creator or ""
    used_path = os.path.join(work_root, "state", "used_videos.txt")
    kinds = []
    if os.path.exists(used_path):
        try:
            with open(used_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) > 1:
                        kinds.append(parts[1])
        except OSError:
            pass
    last = next((k for k in reversed(kinds) if k in keys), None)
    if last is not None:
        return keys[(keys.index(last) + 1) % len(keys)]
    if first_creator in keys:
        return first_creator
    return keys[0]


def load_meta(config_path_raw=None):
    """Load config.json defaults, creators, presets, recent runs, and examples."""
    config_path = _resolve_path(config_path_raw, DEFAULT_CONFIG)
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

    creators = []
    for c in cfg.get("creators") or []:
        if isinstance(c, dict) and c.get("key"):
            creators.append({
                "key": str(c.get("key")),
                "name": str(c.get("name") or c.get("key")),
                "facecam": str(c.get("facecam") or "real"),
                "channels": list(c.get("channels") or []),
            })

    first_creator = cfg.get("first_creator") or (creators[0]["key"] if creators else "")
    next_creator = _compute_next_creator(work_root, creators, first_creator)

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
        "config_path": DEFAULT_CONFIG,
        "loaded_config_path": config_path,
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
        "first_creator": first_creator,
        "next_creator": next_creator,
        "clip_min_s": cfg.get("clip_min_s", 12),
        "clip_max_s": cfg.get("clip_max_s", 45),
        "clip_target_s": cfg.get("clip_target_s", 28),
        "deliver_batch_size": cfg.get("deliver_batch_size", 0),
        "notify": cfg.get("notify", True),
        "llm_model": llm_cfg.get("model", ""),
        "llm_base_url": llm_cfg.get("base_url", ""),
    }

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
            runs.append({
                "run_id": rj.get("run_id") or os.path.basename(os.path.dirname(rp)),
                "manual": bool(rj.get("manual")),
                "creator": rj.get("creator") or "",
                "vod_id": vod.get("id") or "",
                "vod_title": vod.get("title") or "",
                "stages_done": stages_done,
                "total_stages": len(STAGES),
                "delivered_count": len(delivered) if isinstance(delivered, list) else 0,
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
        "creators": creators,
        "topic_presets": topic_presets,
        "fallback_streamers": fallback_streamers,
        "defaults": defaults,
        "runs": runs,
        "examples": examples,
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
        resolved_cfg = _resolve_path(config_val, DEFAULT_CONFIG)
        if resolved_cfg != os.path.abspath(DEFAULT_CONFIG):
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

    vod_val = str(payload.get("vod") or "").strip()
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
        self.logs = []
        self.base_offset = 0

    def _append_line(self, line):
        with self._lock:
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

    def start(self, argv, cmd_display):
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
            self.logs = [f"[gui] Started (pid={proc.pid}): {cmd_display}"]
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
                "total_lines": self.base_offset + len(self.logs),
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
            }


RUNNER = Runner()


class GUIHandler(BaseHTTPRequestHandler):
    server_version = "ClipperGUI/1.0"

    def log_message(self, format, *args):
        # Suppress noisy per-poll HTTP access logs in terminal.
        pass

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

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path

        if path == "/api/build":
            try:
                payload = self._read_json_body()
                argv, cmd_display, warnings = build_command(payload)
                self._send_json(200, {
                    "ok": True,
                    "argv": argv,
                    "cmd_display": cmd_display,
                    "warnings": warnings,
                })
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/run":
            try:
                payload = self._read_json_body()
                argv, cmd_display, warnings = build_command(payload)
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
                return
            try:
                pid = RUNNER.start(argv, cmd_display)
                self._send_json(200, {
                    "ok": True,
                    "pid": pid,
                    "argv": argv,
                    "cmd_display": cmd_display,
                    "warnings": warnings,
                })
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
