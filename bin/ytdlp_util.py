"""Shared yt-dlp cookie handling for the clip pipeline and the local GUI.

YouTube cookies live in a Netscape-format file (default: state/youtube-cookies.txt),
exported once with `clips cookies` from a terminal that has Full Disk Access.
This module never prints cookie values.
"""
import os
import re
import socket
import stat
import time
import json
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import datetime as dt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_COOKIES_FILE = "state/youtube-cookies.txt"
EXPORT_URL = "https://www.youtube.com"

# Hosts that are useful for YouTube playback / auth. Everything else is dropped on export.
KEEP_DOMAINS = (
    "youtube.com", "youtu.be", "ytimg.com", "ggpht.com", "googlevideo.com",
    "google.com", "googleapis.com", "gstatic.com", "googleusercontent.com",
    "accounts.google.com",
)

AUTH_COOKIE_NAMES = {
    "LOGIN_INFO", "SID", "HSID", "SSID", "APISID", "SAPISID",
    "__Secure-1PSID", "__Secure-3PSID", "__Secure-1PAPISID", "__Secure-3PAPISID",
}

CLIPS_COOKIES_HINT = (
    "From a terminal that has Full Disk Access "
    "(System Settings → Privacy & Security → Full Disk Access; enable Terminal, iTerm, or Ghostty, "
    "then quit and reopen it), run:  clips cookies"
)

COOKIES_FIX = (
    "COOKIES: YouTube cookies are missing, unreadable, or no longer valid. "
    + CLIPS_COOKIES_HINT +
    "  That writes state/youtube-cookies.txt so the GUI and the clips command "
    "do not need to read Chrome's profile."
)

_COOKIE_FAIL_RE = re.compile(
    r"could not find .*cookies? database"
    r"|could not copy .*cookies?"
    r"|operation not permitted"
    r"|permission denied"
    r"|confirm you.?re not a bot"
    r"|sign in to confirm"
    r"|please (?:log|sign) in"
    r"|cookies? (?:are|is|were) (?:no longer )?(?:valid|invalid)"
    r"|unable to (?:load|read|access).*cookies?"
    r"|http error 401",
    re.I,
)
_BOT_403_RE = re.compile(r"http error 403", re.I)
_BOT_HINT_RE = re.compile(r"bot|sign in|cookie|login", re.I)


def _work_root(cfg):
    cfg = cfg or {}
    raw = cfg.get("work_root")
    if raw:
        return os.path.abspath(os.path.expanduser(str(raw)))
    return ROOT


def cookies_path(cfg=None):
    """Absolute path of the project cookie file (may not exist yet)."""
    y = (cfg or {}).get("ytdlp") if isinstance((cfg or {}).get("ytdlp"), dict) else {}
    raw = (y or {}).get("cookies_file") or (cfg or {}).get("cookies_file") or DEFAULT_COOKIES_FILE
    p = os.path.expanduser(str(raw))
    if not os.path.isabs(p):
        p = os.path.join(_work_root(cfg), p)
    return os.path.abspath(p)


def cookies_file_ok(path):
    return bool(path) and os.path.isfile(path) and os.path.getsize(path) > 0


def ytdlp_base(cfg, client=None):
    """Common yt-dlp prefix. Uses --cookies <file> when the project file exists, else --cookies-from-browser."""
    y = (cfg or {}).get("ytdlp") if isinstance((cfg or {}).get("ytdlp"), dict) else {}
    y = y or {}
    cmd = ["yt-dlp", "--no-warnings", "--ignore-config"]
    path = cookies_path(cfg)
    if cookies_file_ok(path):
        cmd += ["--cookies", path]
    elif y.get("cookies_from_browser"):
        cmd += ["--cookies-from-browser", y["cookies_from_browser"]]
    if client and client != "default":
        cmd += ["--extractor-args", f"youtube:player_client={client}"]
    return cmd + list(y.get("extra_args") or [])


def classify_ytdlp_error(text, cfg=None):
    """Return a COOKIES error message if stderr/log text is a cookie, permission, or bot-check failure; else None."""
    if not text:
        return None
    blob = str(text)
    if _COOKIE_FAIL_RE.search(blob) or (_BOT_403_RE.search(blob) and _BOT_HINT_RE.search(blob)):
        path = cookies_path(cfg) if cfg is not None else None
        if path and cookies_file_ok(path):
            return (
                "COOKIES: the project cookie file was rejected by YouTube or could not be used. "
                "It may be expired or from a signed-out Chrome profile. " + CLIPS_COOKIES_HINT
            )
        return COOKIES_FIX
    if _BOT_403_RE.search(blob) and cookies_file_ok(cookies_path(cfg) if cfg is not None else ""):
        return (
            "COOKIES: YouTube returned HTTP 403 (the project cookie file may be expired). "
            + CLIPS_COOKIES_HINT
        )
    return None


def _keep_host(host):
    h = (host or "").lstrip(".").lower()
    return any(h == d or h.endswith("." + d) for d in KEEP_DOMAINS)


def _parse_cookie_lines(path):
    """Yield (domain, flag, path, secure, expiry, name) — never the value."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 7:
                continue
            try:
                exp = int(float(parts[4]))
            except (TypeError, ValueError):
                exp = 0
            yield parts[0], parts[1], parts[2], parts[3], exp, parts[5]


def inspect_cookies(path):
    """Status dict for a Netscape cookie file. Never includes cookie values."""
    now = time.time()
    out = {
        "path": path,
        "exists": False,
        "count": 0,
        "auth_count": 0,
        "expired_auth": 0,
        "earliest_expiry": None,
        "earliest_expiry_unix": None,
        "earliest_auth_expiry": None,
        "earliest_auth_expiry_unix": None,
        "valid": False,
        "ok": False,
        "message": "no cookie file",
    }
    if not path or not os.path.isfile(path):
        out["message"] = "no project cookie file yet; run: clips cookies"
        return out
    out["exists"] = True
    if os.path.getsize(path) <= 0:
        out["message"] = "cookie file is empty; run: clips cookies"
        return out
    expiries = []
    auth_expiries = []
    count = auth = expired_auth = 0
    try:
        for domain, _f, _p, _s, exp, name in _parse_cookie_lines(path):
            if not _keep_host(domain) and "youtube" not in (domain or "").lower() and "google" not in (domain or "").lower():
                # still count if we didn't filter yet
                pass
            count += 1
            if name in AUTH_COOKIE_NAMES or name.startswith("__Secure-") and "SID" in name:
                auth += 1
                if 0 < exp < now:
                    expired_auth += 1
                elif exp > 0:
                    auth_expiries.append(exp)
            if exp > 0:
                expiries.append(exp)
    except OSError as e:
        out["message"] = f"cannot read cookie file ({e})"
        return out
    out["count"] = count
    out["auth_count"] = auth
    out["expired_auth"] = expired_auth
    earliest = min(expiries) if expiries else None
    if earliest:
        out["earliest_expiry_unix"] = earliest
        out["earliest_expiry"] = dt.datetime.fromtimestamp(earliest).strftime("%Y-%m-%d %H:%M")
    earliest_auth = min(auth_expiries) if auth_expiries else None
    if earliest_auth:
        out["earliest_auth_expiry_unix"] = earliest_auth
        out["earliest_auth_expiry"] = dt.datetime.fromtimestamp(earliest_auth).strftime("%Y-%m-%d %H:%M")
    if count == 0:
        out["message"] = "cookie file has no usable cookies; run: clips cookies"
    elif auth == 0:
        out["message"] = "cookie file has no YouTube login cookies; run: clips cookies while signed in to YouTube in Chrome"
    elif expired_auth and expired_auth >= auth:
        out["message"] = (
            f"all login cookies in the project file have expired"
            + (f" (since {out.get('earliest_auth_expiry') or out['earliest_expiry']})" if (out.get("earliest_auth_expiry") or out["earliest_expiry"]) else "")
            + "; run: clips cookies"
        )
    else:
        out["valid"] = True
        out["ok"] = True
        # Report the earliest *login* cookie when present; short-lived non-auth
        # cookies would otherwise make a healthy file look like it expires today.
        show_exp = out.get("earliest_auth_expiry") or out.get("earliest_expiry")
        show_unix = out.get("earliest_auth_expiry_unix") or out.get("earliest_expiry_unix")
        if show_unix and show_unix < now and not out.get("earliest_auth_expiry_unix"):
            out["message"] = (
                f"{count} cookies, {auth} login; some non-login entries expired"
                + (f" (earliest {out['earliest_expiry']})" if out["earliest_expiry"] else "")
                + ". If a run fails, re-run: clips cookies"
            )
        else:
            left = ""
            if show_exp and show_unix:
                days = max(0, int((show_unix - now) / 86400))
                left = f"; earliest login expiry {show_exp} ({days}d left)"
            out["message"] = f"{count} cookies, {auth} login{left}"
    return out


def cookies_preflight(cfg):
    """If the project cookie file exists but is empty/expired/invalid, return a COOKIES error; else None."""
    path = cookies_path(cfg)
    if not os.path.isfile(path):
        return None
    st = inspect_cookies(path)
    if st.get("valid"):
        return None
    return "COOKIES: " + st.get("message") or COOKIES_FIX


def _filter_netscape(src, dest):
    """Copy only youtube/google cookies from src to dest. Returns the number of cookies kept."""
    kept = 0
    lines = ["# Netscape HTTP Cookie File", "# Written by clipper-agent (`clips cookies`). Do not share this file.", ""]
    with open(src, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw or raw.startswith("#"):
                continue
            parts = raw.split("\t")
            if len(parts) < 7:
                continue
            if not _keep_host(parts[0]):
                continue
            lines.append(raw)
            kept += 1
    tmp = dest + ".write"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)  # 0o600
    os.replace(tmp, dest)
    try:
        os.chmod(dest, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return kept


def export_cookies_from_browser(cfg, log=print, browser=None):
    """Export Chrome (or configured browser) cookies to the project file. Returns inspect_cookies() dict.

    Raises RuntimeError with a COOKIES message on failure. Never logs cookie values.
    """
    import subprocess
    dest = cookies_path(cfg)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    y = (cfg or {}).get("ytdlp") if isinstance((cfg or {}).get("ytdlp"), dict) else {}
    browser = browser or (y or {}).get("cookies_from_browser") or "chrome"
    raw_tmp = dest + ".raw"
    cmd = [
        "yt-dlp", "--no-warnings", "--ignore-config",
        "--cookies-from-browser", browser,
        "--cookies", raw_tmp,
        "--skip-download", EXPORT_URL,
    ]
    log("  $ yt-dlp --cookies-from-browser " + browser + " --cookies <project-file> --skip-download " + EXPORT_URL)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        raise RuntimeError("COOKIES: yt-dlp is not on PATH. Install it with: brew install yt-dlp")
    except Exception as e:
        raise RuntimeError("COOKIES: cookie export failed: " + str(e)[:200])
    finally:
        # If yt-dlp created the raw file but we fail later, still try to filter/chmod/clean.
        pass
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "")[-2000:]
        classified = classify_ytdlp_error(err, cfg=None)  # no file yet; talk about Chrome / FDA
        if os.path.exists(raw_tmp):
            try:
                os.remove(raw_tmp)
            except OSError:
                pass
        if classified:
            raise RuntimeError(classified)
        raise RuntimeError(
            "COOKIES: could not export cookies from " + browser + ". " + CLIPS_COOKIES_HINT
            + "  yt-dlp said: " + err.strip()[-400:]
        )
    if not os.path.isfile(raw_tmp) or os.path.getsize(raw_tmp) <= 0:
        raise RuntimeError("COOKIES: yt-dlp did not write a cookie file. " + CLIPS_COOKIES_HINT)
    try:
        n = _filter_netscape(raw_tmp, dest)
    finally:
        try:
            os.remove(raw_tmp)
        except OSError:
            pass
    if n <= 0:
        if os.path.exists(dest):
            try:
                os.remove(dest)
            except OSError:
                pass
        raise RuntimeError("COOKIES: export produced no YouTube/Google cookies. Are you signed in to YouTube in Chrome?")
    st = inspect_cookies(dest)
    if not st.get("valid"):
        raise RuntimeError("COOKIES: " + (st.get("message") or "exported file is not a usable YouTube login"))
    return st


def format_cookie_status(st, rel=None):
    loc = rel or st.get("path") or DEFAULT_COOKIES_FILE
    if not st.get("exists"):
        return f"No project cookie file at {loc}. {CLIPS_COOKIES_HINT}"
    return f"Cookie file {loc}: {st.get('message')}"


# --- failure diagnostics (cookie freshness + yt-dlp version) ---
# These checks run only after a yt-dlp-related failure, or via `clips doctor`.
# They are never a pre-flight and never auto-upgrade yt-dlp.

PROBE_VIDEO_URL = "https://www.youtube.com/watch?v=jNQXAC9IVRw"  # first YouTube video; cheap, stable
PROBE_TIMEOUT = 25
BREW_TIMEOUT = 20
GITHUB_TIMEOUT = 8
GITHUB_RELEASES = "https://api.github.com/repos/yt-dlp/yt-dlp/releases/latest"

YTDLP_STAGES = frozenset({"find_vod", "fetch", "download", "search", "gui_search"})

_STALE_RE = re.compile(
    r"sign in to confirm"
    r"|confirm you.?re not a bot"
    r"|cookies? (?:are|is|were) (?:no longer )?(?:valid|invalid)"
    r"|please (?:log|sign) in"
    r"|login required"
    r"|this video is (?:private|unavailable).{0,80}sign in",
    re.I,
)

_BREAKAGE_RE = re.compile(
    r"unable to extract"
    r"|nsig extraction failed"
    r"|requested format is not available"
    r"|signature extraction failed"
    r"|failed to extract (?:any )?player"
    r"|http error 403",
    re.I,
)

_PROXY_ENV_VARS = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy")
_CA_ENV_VARS = ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE")

_PROXY_ERR_RE = re.compile(
    r"ProxyError"
    r"|Unable to connect to proxy"
    r"|Could not find a suitable TLS CA certificate bundle"
    r"|CERTIFICATE_VERIFY_FAILED"
    r"|unable to get local issuer certificate"
    r"|HTTPS?Connection\(host=['\"](?:127\.0\.0\.1|localhost|::1)['\"],\s*port=\d+\).*Connection refused",
    re.I,
)

_YTDLP_ERR_PREFIXES = (
    "COOKIES",
    "COOKIES_STALE",
    "FETCH_FAILED",
    "DOWNLOAD_FAILED",
    "YTDLP_OUTDATED",
    "PROXY_ENV",
)


def tool_env():
    """Ensure Homebrew's yt-dlp and brew are on PATH."""
    env = os.environ.copy()
    extra = "/opt/homebrew/bin:/usr/local/bin"
    cur = env.get("PATH", "")
    if not cur.startswith(extra):
        env["PATH"] = extra + (":" + cur if cur else "")
    return env


def stale_cookie_text(text):
    """True when error text looks like expired/rejected YouTube cookies."""
    return bool(text and _STALE_RE.search(str(text)))


def breakage_text(text):
    """True when error text looks like a yt-dlp extractor/format break."""
    return bool(text and _BREAKAGE_RE.search(str(text)))


def proxy_env_error_text(text):
    """True when error text looks like a dead local proxy or missing TLS CA bundle."""
    return bool(text and _PROXY_ERR_RE.search(str(text)))


def should_diagnose(stage=None, error=None):
    """Whether a failure is from a yt-dlp-related step and should be diagnosed."""
    if stage in YTDLP_STAGES:
        return True
    t = str(error or "")
    if any(t.startswith(p) for p in _YTDLP_ERR_PREFIXES):
        return True
    if classify_ytdlp_error(t) or stale_cookie_text(t) or breakage_text(t) or proxy_env_error_text(t):
        return True
    return False


def _parse_ytdlp_version(s):
    m = re.search(r"(\d{4})\.(\d{1,2})\.(\d{1,2})", str(s or ""))
    if not m:
        return None
    return tuple(int(x) for x in m.groups())


def installed_ytdlp_version():
    """Return (version_string, path_or_none)."""
    env = tool_env()
    try:
        r = subprocess.run(
            ["yt-dlp", "--version"],
            capture_output=True, text=True, timeout=15, env=env,
        )
    except FileNotFoundError:
        return None, None
    except Exception as e:
        return f"error: {e}", None
    ver = ((r.stdout or r.stderr or "").strip().splitlines() or [""])[0].strip()
    path = None
    try:
        w = subprocess.run(["which", "yt-dlp"], capture_output=True, text=True, timeout=5, env=env)
        path = (w.stdout or "").strip() or None
    except Exception:
        path = None
    if r.returncode != 0:
        return ver or f"yt-dlp --version failed ({r.returncode})", path
    return ver or None, path


def latest_ytdlp_version():
    """Return (version_string, source) using brew first, then GitHub releases.

    Never upgrades anything. Short timeouts; returns (None, reason) on failure.
    """
    env = tool_env()
    brew_err = None
    try:
        r = subprocess.run(
            ["brew", "outdated", "--json=v2", "yt-dlp"],
            capture_output=True, text=True, timeout=BREW_TIMEOUT, env=env,
        )
        if r.returncode == 0 and (r.stdout or "").strip():
            data = json.loads(r.stdout)
            formulae = data.get("formulae") or []
            if formulae:
                cur = formulae[0].get("current_version")
                if cur:
                    return str(cur), "brew outdated"
        r2 = subprocess.run(
            ["brew", "info", "--json=v2", "yt-dlp"],
            capture_output=True, text=True, timeout=BREW_TIMEOUT, env=env,
        )
        if r2.returncode == 0 and (r2.stdout or "").strip():
            info = json.loads(r2.stdout)
            formulae = info.get("formulae") or []
            if formulae:
                stable = (formulae[0].get("versions") or {}).get("stable")
                if stable:
                    return str(stable), "brew info"
        brew_err = ((r.stderr or "") + "\n" + (r2.stderr or "")).strip()[:200] or None
    except FileNotFoundError:
        brew_err = "brew not found"
    except Exception as e:
        brew_err = str(e)[:200]

    try:
        req = urllib.request.Request(
            GITHUB_RELEASES,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "clipper-agent-doctor",
            },
        )
        with urllib.request.urlopen(req, timeout=GITHUB_TIMEOUT) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        tag = (body.get("tag_name") or body.get("name") or "").lstrip("v").strip()
        if tag:
            return tag, "github"
        return None, "github: no tag in latest release"
    except Exception as e:
        gh_err = str(e)[:200]
        if brew_err:
            return None, f"brew failed ({brew_err}); github failed ({gh_err})"
        return None, f"github failed ({gh_err})"


def probe_cookies(cfg, timeout=PROBE_TIMEOUT):
    """One cheap authenticated metadata probe. Never prints cookie values."""
    env = tool_env()
    cmd = ytdlp_base(cfg) + ["-J", "--skip-download", "--no-playlist", PROBE_VIDEO_URL]
    out = {
        "ok": False,
        "stale": False,
        "title": None,
        "error": None,
        "cmd": "yt-dlp -J --skip-download " + PROBE_VIDEO_URL,
    }
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except FileNotFoundError:
        out["error"] = "yt-dlp is not on PATH"
        return out
    except subprocess.TimeoutExpired:
        out["error"] = f"probe timed out after {timeout}s"
        return out
    except Exception as e:
        out["error"] = str(e)[:200]
        return out
    blob = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()
    if stale_cookie_text(blob) or classify_ytdlp_error(blob, cfg):
        out["stale"] = True
        out["error"] = (r.stderr or blob or "cookie probe failed")[-400:]
        out["ok"] = False
        return out
    if r.returncode != 0:
        out["error"] = (r.stderr or r.stdout or "probe failed").strip()[-400:]
        return out
    try:
        meta = json.loads(r.stdout)
        out["title"] = meta.get("title")
        out["ok"] = True
    except Exception:
        out["ok"] = True
        out["error"] = "probe succeeded but metadata JSON could not be parsed"
    return out


def _cookie_diag(cfg, error_text=None):
    """Build the cookie check result (finding or healthy status)."""
    path = cookies_path(cfg)
    st = inspect_cookies(path)
    probe = None
    if st.get("exists") and cookies_file_ok(path):
        probe = probe_cookies(cfg)
    err = str(error_text or "")
    stale_from_err = stale_cookie_text(err)
    existing_cls = classify_ytdlp_error(err, cfg)

    detail_parts = [st.get("message") or "cookie file check"]
    auth_exp = st.get("earliest_auth_expiry") or st.get("earliest_expiry")
    if auth_exp and auth_exp not in (st.get("message") or ""):
        detail_parts.append("earliest login cookie expiry " + auth_exp)
    if probe:
        if probe.get("ok"):
            title = probe.get("title") or "ok"
            detail_parts.append("probe ok (" + title + ")")
        elif probe.get("stale"):
            detail_parts.append("probe: cookies rejected or login required")
        elif probe.get("error"):
            detail_parts.append("probe: " + str(probe["error"]).replace("\n", " ")[:240])

    code = None
    if not st.get("exists") or not cookies_file_ok(path):
        code = "COOKIES"
    elif (st.get("auth_count") or 0) == 0:
        code = "COOKIES"
    elif (st.get("expired_auth") or 0) and st.get("expired_auth") >= (st.get("auth_count") or 0):
        code = "COOKIES_STALE"
    elif probe and probe.get("stale"):
        code = "COOKIES_STALE"
    elif stale_from_err:
        code = "COOKIES_STALE"
        detail_parts.append("original error looks like a stale login")
    elif existing_cls and not (probe and probe.get("ok") and st.get("valid")):
        code = "COOKIES"

    item = {
        "code": code,
        "fix": "clips cookies" if code else None,
        "detail": "; ".join(detail_parts),
        "status": st,
        "probe": ({k: probe[k] for k in ("ok", "stale", "title", "error")} if probe else None),
    }
    return item


def _ytdlp_diag(error_text=None):
    installed, path = installed_ytdlp_version()
    latest, source = latest_ytdlp_version()
    inst_t = _parse_ytdlp_version(installed)
    late_t = _parse_ytdlp_version(latest)
    outdated = False
    if inst_t and late_t and inst_t < late_t:
        outdated = True
    elif source == "brew outdated" and latest and installed and installed != latest:
        outdated = True

    broken = breakage_text(error_text)
    code = None
    parts = []
    if installed:
        parts.append("installed " + installed + ((" (" + path + ")") if path else ""))
    else:
        parts.append("yt-dlp is not on PATH")
    if latest:
        parts.append("latest " + latest + " (via " + source + ")")
    elif source:
        parts.append("could not determine latest version: " + source)

    if not installed or (installed and str(installed).startswith("error:")):
        code = "YTDLP_OUTDATED"
        parts.append("install or upgrade with: brew upgrade yt-dlp")
    elif outdated:
        code = "YTDLP_OUTDATED"
        parts.append("installed copy is behind")
    elif broken:
        code = "YTDLP_OUTDATED"
        parts.append("error matches a known yt-dlp extractor/format break")
    else:
        parts.append("up to date" if late_t and inst_t and inst_t >= late_t else "version check complete")

    return {
        "code": code,
        "fix": "brew upgrade yt-dlp" if code else None,
        "detail": "; ".join(parts),
        "installed": installed,
        "path": path,
        "latest": latest,
        "source": source,
        "outdated": outdated,
        "breakage": broken,
    }


def format_diagnosis(items, raw_error=None):
    """Human-readable 'Diagnosis:' block for the log and GUI."""
    lines = ["Diagnosis:"]
    findings = [it for it in (items or []) if it.get("code") and it.get("code") != "UNKNOWN"]
    if not findings:
        raw = (raw_error or "").strip()
        if raw:
            snippet = raw if len(raw) <= 400 else raw[:400] + "…"
            lines.append("  - No cookie or yt-dlp issue found. Raw error: " + snippet.replace("\n", " "))
        else:
            lines.append("  - No cookie or yt-dlp issue found.")
        return "\n".join(lines)
    for it in findings:
        fix = ("  Fix: " + it["fix"]) if it.get("fix") else ""
        lines.append("  - " + it["code"] + ": " + (it.get("detail") or "") + fix)
    if raw_error:
        snippet = str(raw_error).strip()
        if len(snippet) > 400:
            snippet = snippet[:400] + "…"
        lines.append("  - Original error: " + snippet.replace("\n", " "))
    return "\n".join(lines)


def _proxy_env_diag(error_text=None, env=None):
    """Detect unreachable local proxy or missing TLS CA bundle environment variables."""
    env = os.environ if env is None else env
    problems = []

    for key in _CA_ENV_VARS:
        val = str(env.get(key) or "").strip()
        if val and not os.path.isfile(val):
            problems.append(f"{key} points to missing file ({val})")

    probe_cache = {}
    for key in _PROXY_ENV_VARS:
        val = str(env.get(key) or "").strip()
        if not val:
            continue
        parsed = urllib.parse.urlparse(val if "://" in val else "http://" + val)
        host = (parsed.hostname or "").lower()
        try:
            port = parsed.port
        except ValueError:
            port = None
        if host in ("127.0.0.1", "localhost", "::1") and port:
            target = (host, port)
            if target not in probe_cache:
                try:
                    with socket.create_connection(target, timeout=1.0):
                        probe_cache[target] = "ok"
                except (ConnectionRefusedError, TimeoutError, socket.timeout):
                    probe_cache[target] = "unreachable"
                except PermissionError:
                    probe_cache[target] = "perm"
                except OSError:
                    probe_cache[target] = "oserror"
            status = probe_cache[target]
            if status == "unreachable":
                problems.append(f"{key}={val} is not reachable (connection refused/timed out)")
            elif status == "oserror" and proxy_env_error_text(error_text):
                problems.append(f"{key}={val} is not reachable")

    if not problems and proxy_env_error_text(error_text):
        problems.append("error indicates an unreachable local proxy or an untrusted/missing TLS CA bundle")

    if problems:
        return {
            "code": "PROXY_ENV",
            "fix": "Restart the GUI or terminal from a normal shell (bin/gui.sh) without stale proxy/CA env vars",
            "detail": "; ".join(problems),
            "problems": problems,
        }
    return {
        "code": None,
        "fix": None,
        "detail": "no stale proxy or CA bundle env vars detected",
        "problems": [],
    }


def diagnose_failure(cfg, error_text=None, log=None, stage=None):
    """Run both checks and return a report dict.

    report['items'] is what goes in RESULT json as `diagnosis`.
    report['text'] is the Diagnosis: block to append to the log / GUI.
    """
    env_diag = _proxy_env_diag(error_text)
    cookie = _cookie_diag(cfg, error_text)
    ytdlp = _ytdlp_diag(error_text)
    findings = []
    for it in (env_diag, cookie, ytdlp):
        if it.get("code"):
            findings.append({"code": it["code"], "fix": it.get("fix"), "detail": it.get("detail")})
    if not findings and error_text:
        raw = str(error_text).strip()
        findings.append({
            "code": "UNKNOWN",
            "fix": None,
            "detail": "No cookie or yt-dlp issue found. Raw error: " + raw.replace(chr(10), " ")[:400],
        })
    meaningful = [f for f in findings if f.get("code") not in (None, "UNKNOWN")]
    text = format_diagnosis(meaningful, error_text)
    if log:
        for line in text.splitlines():
            log(line)
    return {
        "items": findings,
        "text": text,
        "env": env_diag,
        "cookies": cookie,
        "ytdlp": ytdlp,
        "stage": stage,
    }


def format_doctor_report(report):
    """Pretty on-demand output for `clips doctor`."""
    env_diag = report.get("env") or {}
    cookie = report.get("cookies") or {}
    ytdlp = report.get("ytdlp") or {}
    st = cookie.get("status") or {}
    probe = cookie.get("probe") or {}
    loc = st.get("path") or DEFAULT_COOKIES_FILE
    lines = []
    lines.append("== cookies")
    lines.append("  File: " + loc)
    lines.append("  Status: " + (st.get("message") or cookie.get("detail") or "unknown"))
    auth_exp = st.get("earliest_auth_expiry")
    if auth_exp:
        lines.append("  Earliest login cookie expiry: " + auth_exp)
    if probe:
        if probe.get("ok"):
            lines.append("  Probe: ok (" + (probe.get("title") or PROBE_VIDEO_URL) + ")")
        elif probe.get("stale"):
            lines.append("  Probe: COOKIES_STALE — YouTube rejected the cookie file or asked for a login")
        else:
            lines.append("  Probe: failed — " + str(probe.get("error") or "unknown error").replace("\n", " ")[:300])
    else:
        lines.append("  Probe: skipped (no cookie file to test)")
    if cookie.get("code"):
        lines.append("  Finding: " + cookie["code"] + ". Fix: " + (cookie.get("fix") or "clips cookies"))
    else:
        lines.append("  Finding: none (cookies look usable)")

    lines.append("== yt-dlp")
    inst = ytdlp.get("installed") or "not found"
    lines.append("  Installed: " + inst + ((" (" + ytdlp["path"] + ")") if ytdlp.get("path") else ""))
    latest = ytdlp.get("latest")
    src = ytdlp.get("source")
    lines.append("  Latest:    " + (latest or "unknown") + ((" (via " + src + ")") if src else ""))
    if ytdlp.get("code"):
        lines.append("  Finding: " + ytdlp["code"] + ". Fix: " + (ytdlp.get("fix") or "brew upgrade yt-dlp"))
        if ytdlp.get("breakage") and not ytdlp.get("outdated"):
            lines.append("  Note: the installed version may already be current; the error still looks like an extractor break. Re-run brew upgrade or check GitHub releases.")
    else:
        lines.append("  Finding: none (yt-dlp looks current)")

    lines.append("== environment")
    lines.append("  Status: " + (env_diag.get("detail") or "unknown"))
    if env_diag.get("code"):
        lines.append("  Finding: " + env_diag["code"] + ". Fix: " + (env_diag.get("fix") or "Restart GUI from a normal shell"))
    else:
        lines.append("  Finding: none (no stale proxy or CA bundle env vars)")
    return "\n".join(lines)
