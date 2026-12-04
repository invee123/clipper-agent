#!/usr/bin/env python3
"""Direct YouTube Shorts upload & OAuth 2.0 helper (YouTube Data API v3).

Zero external dependencies beyond `requests` (already in requirements.txt) and
Python 3.12 stdlib. Implements:
  - Google OAuth 2.0 loopback flow with PKCE (RFC 8252 / S256)
  - Automatic access token refresh and token revocation
  - Live channel verification (channels.list?mine=true)
  - YouTube Data API v3 Resumable Upload Protocol (chunked with retry/resume)
  - Shorts metadata formatting (title_note ?, 100-char limit, #shorts, tags, publishAt)
"""
import base64
import datetime as dt
import hashlib
import html
import json
import os
import re
import secrets
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
YT_CHANNELS_URL = "https://www.googleapis.com/youtube/v3/channels"
YT_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
YT_UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
YT_THUMBNAILS_SET_URL = "https://www.googleapis.com/upload/youtube/v3/thumbnails/set"

PRIVACY_MODES = ("private", "unlisted", "public")
QUEUE_ORDERS = ("round_robin", "fifo")

YOUTUBE_CATEGORIES = {
    "1": "Film & Animation",
    "2": "Autos & Vehicles",
    "10": "Music",
    "15": "Pets & Animals",
    "17": "Sports",
    "19": "Travel & Events",
    "20": "Gaming",
    "22": "People & Blogs",
    "23": "Comedy",
    "24": "Entertainment",
    "25": "News & Politics",
    "26": "Howto & Style",
    "27": "Education",
    "28": "Science & Technology",
    "29": "Nonprofits & Activism",
}
DEFAULT_FALLBACK_CATEGORY_ID = "24"

CATEGORY_SCHEMA = {
    "type": "object",
    "properties": {
        "category_id": {"type": "string", "enum": list(YOUTUBE_CATEGORIES.keys())},
        "reason": {"type": "string"},
    },
    "required": ["category_id", "reason"],
    "additionalProperties": False,
}

DEFAULT_MAX_UPLOADS_PER_RUN = 6
DEFAULT_DAILY_UPLOAD_LIMIT = 100

DEFAULT_YOUTUBE_CFG = {
    "enabled": True,
    "client_secrets_path": "state/youtube_client_secret.json",
    "token_path": "state/youtube_token.json",
    "queue_path": "state/upload_queue.json",
    "privacy_status": "private",
    "category_id": "auto",
    "made_for_kids": False,
    "append_shorts_hashtag": True,
    "include_source_credit": False,
    "schedule_spacing_hours": 0,
    "schedule_delay_minutes": 30,
    "notify_subscribers": True,
    "default_language": "en",
    "max_uploads_per_run": DEFAULT_MAX_UPLOADS_PER_RUN,
    "auto_enqueue": True,
    "auto_drain_on_all": True,
    "daily_upload_limit": DEFAULT_DAILY_UPLOAD_LIMIT,
    "queue_order": "round_robin",
    "managed_storage": True,
    "auto_cleanup_after_upload": True,
    "delete_files_on_remove": True,
}

SETTINGS_KEYS = (
    "enabled",
    "privacy_status",
    "category_id",
    "made_for_kids",
    "append_shorts_hashtag",
    "include_source_credit",
    "schedule_spacing_hours",
    "schedule_delay_minutes",
    "notify_subscribers",
    "default_language",
    "max_uploads_per_run",
    "auto_enqueue",
    "auto_drain_on_all",
    "daily_upload_limit",
    "queue_order",
    "managed_storage",
    "auto_cleanup_after_upload",
    "delete_files_on_remove",
)


class YouTubeError(RuntimeError):
    """Base error for YouTube API / upload failures."""


class YouTubeAuthError(YouTubeError):
    """OAuth credential, consent, token, or channel authentication error."""


class YouTubeQuotaError(YouTubeError):
    """YouTube Data API daily quota or upload limit exceeded."""

    def __init__(self, message, reason=""):
        super().__init__(message)
        self.reason = str(reason or "")


def _resolve_path(raw_path, base_dir):
    s = str(raw_path or "").strip()
    if not s:
        return ""
    expanded = os.path.expanduser(s)
    if not os.path.isabs(expanded):
        expanded = os.path.join(base_dir, expanded)
    return os.path.abspath(expanded)


def category_name(cat_id):
    """Return human-readable YouTube category name for a numeric category ID, or ''."""
    return YOUTUBE_CATEGORIES.get(str(cat_id or "").strip(), "")


def is_valid_category_id(cat_id):
    """Return True if cat_id is one of the assignable YouTube category IDs."""
    return str(cat_id or "").strip() in YOUTUBE_CATEGORIES


def resolve_youtube_cfg(cfg, work_root):
    """Merge DEFAULT_YOUTUBE_CFG with cfg['youtube'] and resolve credential paths."""
    raw = cfg.get("youtube") if isinstance(cfg, dict) and isinstance(cfg.get("youtube"), dict) else {}
    merged = dict(DEFAULT_YOUTUBE_CFG)
    for k, v in raw.items():
        if not k.startswith("_") and v is not None:
            merged[k] = v

    merged["enabled"] = bool(merged.get("enabled", True))
    priv = str(merged.get("privacy_status") or "private").strip().lower()
    merged["privacy_status"] = priv if priv in PRIVACY_MODES else "private"
    raw_cat = str(merged.get("category_id") or "auto").strip().lower()
    if raw_cat == "auto":
        merged["category_id"] = "auto"
    elif raw_cat.isdigit():
        merged["category_id"] = raw_cat
    else:
        merged["category_id"] = "auto"
    merged["made_for_kids"] = bool(merged.get("made_for_kids", False))
    merged["append_shorts_hashtag"] = bool(merged.get("append_shorts_hashtag", True))
    merged["include_source_credit"] = bool(merged.get("include_source_credit", False))
    try:
        merged["schedule_spacing_hours"] = max(0.0, float(merged.get("schedule_spacing_hours", 0) or 0))
    except (TypeError, ValueError):
        merged["schedule_spacing_hours"] = 0.0
    try:
        merged["schedule_delay_minutes"] = max(0, int(merged.get("schedule_delay_minutes", 30) or 0))
    except (TypeError, ValueError):
        merged["schedule_delay_minutes"] = 30
    merged["notify_subscribers"] = bool(merged.get("notify_subscribers", True))
    merged["default_language"] = str(merged.get("default_language") or "en").strip()
    try:
        merged["max_uploads_per_run"] = max(1, int(merged.get("max_uploads_per_run", DEFAULT_MAX_UPLOADS_PER_RUN) or DEFAULT_MAX_UPLOADS_PER_RUN))
    except (TypeError, ValueError):
        merged["max_uploads_per_run"] = DEFAULT_MAX_UPLOADS_PER_RUN
    merged["auto_enqueue"] = bool(merged.get("auto_enqueue", True))
    merged["auto_drain_on_all"] = bool(merged.get("auto_drain_on_all", True))
    try:
        merged["daily_upload_limit"] = max(1, int(merged.get("daily_upload_limit", DEFAULT_DAILY_UPLOAD_LIMIT) or DEFAULT_DAILY_UPLOAD_LIMIT))
    except (TypeError, ValueError):
        merged["daily_upload_limit"] = DEFAULT_DAILY_UPLOAD_LIMIT
    qorder = str(merged.get("queue_order") or "round_robin").strip().lower()
    merged["queue_order"] = qorder if qorder in QUEUE_ORDERS else "round_robin"
    merged["managed_storage"] = bool(merged.get("managed_storage", True))
    merged["auto_cleanup_after_upload"] = bool(merged.get("auto_cleanup_after_upload", True))
    merged["delete_files_on_remove"] = bool(merged.get("delete_files_on_remove", True))

    merged["client_secrets_path_raw"] = str(merged.get("client_secrets_path") or DEFAULT_YOUTUBE_CFG["client_secrets_path"])
    merged["token_path_raw"] = str(merged.get("token_path") or DEFAULT_YOUTUBE_CFG["token_path"])
    merged["queue_path_raw"] = str(merged.get("queue_path") or DEFAULT_YOUTUBE_CFG["queue_path"])
    merged["client_secrets_path"] = _resolve_path(merged["client_secrets_path_raw"], work_root)
    merged["token_path"] = _resolve_path(merged["token_path_raw"], work_root)
    merged["queue_path"] = _resolve_path(merged["queue_path_raw"], work_root)
    merged["staging_dir"] = os.path.abspath(os.path.join(work_root, "state", "queued_clips"))
    return merged


def safe_settings_view(yt_cfg):
    """Return UI-safe subset of resolved YouTube config (no secret values)."""
    return {k: yt_cfg.get(k, DEFAULT_YOUTUBE_CFG.get(k)) for k in SETTINGS_KEYS}


def mask_client_id(client_id):
    """Mask middle portion of a Google OAuth client_id for safe display."""
    s = str(client_id or "").strip()
    if not s:
        return None
    if len(s) <= 18:
        return s[:4] + "..." + s[-4:]
    suffix = ".apps.googleusercontent.com"
    if s.endswith(suffix):
        head = s[: -len(suffix)]
        if len(head) > 10:
            return f"{head[:6]}...{head[-4:]}{suffix}"
        return f"{head[:4]}...{suffix}"
    return f"{s[:8]}...{s[-8:]}"


def _atomic_write_secret(path, obj):
    """Atomically write JSON with 0o600 permissions."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    payload = json.dumps(obj, indent=2) + "\n"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def parse_client_secrets(source):
    """Parse Google OAuth client secrets from a file path, raw JSON string, or dict.

    Supports Google Cloud Console 'installed', 'web', and flat {'client_id', 'client_secret'}.
    """
    data = None
    if isinstance(source, dict):
        data = source
    elif isinstance(source, (str, os.PathLike)):
        s = os.fspath(source).strip()
        if not s:
            raise YouTubeAuthError("Client secrets input is empty.")
        if s.startswith("{"):
            try:
                data = json.loads(s)
            except json.JSONDecodeError as e:
                raise YouTubeAuthError(f"Invalid client secrets JSON: {e}") from e
        else:
            path = os.path.abspath(os.path.expanduser(s))
            if not os.path.exists(path):
                raise YouTubeAuthError(f"YouTube client secrets file not found: {path}")
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                raise YouTubeAuthError(f"Failed to read client secrets ({path}): {e}") from e
    else:
        raise YouTubeAuthError("Unsupported client secrets format.")

    if not isinstance(data, dict):
        raise YouTubeAuthError("Client secrets JSON must be an object.")

    client_type = "installed"
    inner = data
    if isinstance(data.get("installed"), dict):
        client_type = "installed"
        inner = data["installed"]
    elif isinstance(data.get("web"), dict):
        client_type = "web"
        inner = data["web"]

    client_id = str(inner.get("client_id") or "").strip()
    client_secret = str(inner.get("client_secret") or "").strip()
    if not client_id or not client_secret:
        raise YouTubeAuthError(
            "Client secrets must contain non-empty 'client_id' and 'client_secret' "
            "(download Desktop App OAuth JSON from Google Cloud Console)."
        )

    redirect_uris = inner.get("redirect_uris")
    if not isinstance(redirect_uris, list):
        redirect_uris = ["http://localhost"]

    return {
        "client_type": client_type,
        "client_id": client_id,
        "client_secret": client_secret,
        "auth_uri": str(inner.get("auth_uri") or GOOGLE_AUTH_URL).strip() or GOOGLE_AUTH_URL,
        "token_uri": str(inner.get("token_uri") or GOOGLE_TOKEN_URL).strip() or GOOGLE_TOKEN_URL,
        "redirect_uris": [str(u) for u in redirect_uris if u],
    }


def save_client_secrets(path, raw_json_or_dict):
    """Validate and save OAuth client secrets to path with 0o600 permissions."""
    info = parse_client_secrets(raw_json_or_dict)
    raw_obj = None
    if isinstance(raw_json_or_dict, dict):
        raw_obj = raw_json_or_dict
    elif isinstance(raw_json_or_dict, str) and raw_json_or_dict.strip().startswith("{"):
        raw_obj = json.loads(raw_json_or_dict)

    if isinstance(raw_obj, dict) and ("installed" in raw_obj or "web" in raw_obj):
        to_write = raw_obj
    else:
        to_write = {
            info["client_type"]: {
                "client_id": info["client_id"],
                "client_secret": info["client_secret"],
                "auth_uri": info["auth_uri"],
                "token_uri": info["token_uri"],
                "redirect_uris": info["redirect_uris"] or ["http://localhost"],
            }
        }
    _atomic_write_secret(path, to_write)
    return info


def load_token(token_path):
    """Load saved OAuth token JSON if present, else None."""
    if not token_path or not os.path.exists(token_path):
        return None
    try:
        with open(token_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as e:
        raise YouTubeAuthError(f"Corrupted YouTube token file ({token_path}): {e}") from e


def save_token(token_path, token_data):
    """Save OAuth token dict atomically with 0o600 permissions."""
    _atomic_write_secret(token_path, token_data)


def build_pkce_pair():
    """Generate RFC 7636 PKCE (code_verifier, code_challenge) using S256."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_auth_url(client_info, redirect_uri, state, code_challenge):
    """Construct Google OAuth 2.0 authorization URL with PKCE and offline access."""
    params = {
        "client_id": client_info["client_id"],
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "select_account consent",
        "include_granted_scopes": "true",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    base = client_info.get("auth_uri") or GOOGLE_AUTH_URL
    return f"{base}?{urllib.parse.urlencode(params)}"


def _extract_google_error(resp):
    """Extract concise Google OAuth or Data API error message and reason."""
    reason = ""
    msg = ""
    try:
        body = resp.json()
    except Exception:
        body = None

    if isinstance(body, dict):
        if isinstance(body.get("error"), dict):
            err = body["error"]
            msg = str(err.get("message") or "")
            errors = err.get("errors")
            if isinstance(errors, list) and errors and isinstance(errors[0], dict):
                reason = str(errors[0].get("reason") or "")
        elif body.get("error"):
            reason = str(body.get("error") or "")
            desc = str(body.get("error_description") or "")
            msg = f"{reason}: {desc}" if desc else reason

    if not msg:
        text = (resp.text or "").strip()
        msg = text[:300] if text else f"HTTP {resp.status_code}"
    return msg, reason


def extract_quota_headers(resp):
    """Parse standard rate-limit / quota headers if present on an API response."""
    if resp is None or not getattr(resp, "headers", None):
        return None
    lower = {str(k).lower(): str(v).strip() for k, v in resp.headers.items() if k and v is not None}

    rem = None
    for key in ("x-ratelimit-remaining", "ratelimit-remaining", "x-quota-remaining"):
        raw = lower.get(key)
        if raw is not None and raw != "":
            try:
                val = int(float(raw))
                if val >= 0:
                    rem = val
                    break
            except (TypeError, ValueError):
                pass
    if rem is None:
        return None

    out = {"remaining": rem}
    for key in ("x-ratelimit-limit", "ratelimit-limit", "x-quota-limit"):
        raw = lower.get(key)
        if raw is not None and raw != "":
            try:
                val = int(float(raw))
                if val > 0:
                    out["limit"] = val
                    break
            except (TypeError, ValueError):
                pass
    return out


def exchange_code_for_token(client_info, code, redirect_uri, code_verifier, timeout=30):
    """Exchange OAuth authorization code + PKCE verifier for access & refresh tokens."""
    token_uri = client_info.get("token_uri") or GOOGLE_TOKEN_URL
    data = {
        "code": code,
        "client_id": client_info["client_id"],
        "client_secret": client_info["client_secret"],
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
        "code_verifier": code_verifier,
    }
    try:
        resp = requests.post(token_uri, data=data, timeout=timeout)
    except requests.RequestException as e:
        raise YouTubeAuthError(f"Network error contacting Google OAuth token endpoint: {e}") from e

    if resp.status_code != 200:
        msg, _ = _extract_google_error(resp)
        raise YouTubeAuthError(f"Google token exchange failed ({resp.status_code}): {msg}")

    payload = resp.json()
    access_token = payload.get("access_token")
    if not access_token:
        raise YouTubeAuthError("Google token response did not include an access_token.")

    now = time.time()
    expires_in = int(payload.get("expires_in") or 3600)
    return {
        "access_token": access_token,
        "refresh_token": payload.get("refresh_token") or "",
        "token_type": payload.get("token_type") or "Bearer",
        "scope": payload.get("scope") or " ".join(SCOPES),
        "expires_at": now + expires_in,
        "obtained_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def refresh_access_token(client_info, token_data, token_path=None, timeout=30):
    """Refresh an expired access token using the stored refresh_token."""
    refresh_token = (token_data or {}).get("refresh_token")
    if not refresh_token:
        raise YouTubeAuthError(
            "No refresh_token available. Please reconnect your YouTube account to grant offline access."
        )

    token_uri = client_info.get("token_uri") or GOOGLE_TOKEN_URL
    data = {
        "client_id": client_info["client_id"],
        "client_secret": client_info["client_secret"],
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }
    try:
        resp = requests.post(token_uri, data=data, timeout=timeout)
    except requests.RequestException as e:
        raise YouTubeAuthError(f"Network error refreshing YouTube token: {e}") from e

    if resp.status_code != 200:
        msg, reason = _extract_google_error(resp)
        if reason == "invalid_grant":
            raise YouTubeAuthError(
                "YouTube authorization expired or was revoked. Please reconnect your YouTube account."
            )
        raise YouTubeAuthError(f"Failed to refresh YouTube token ({resp.status_code}): {msg}")

    payload = resp.json()
    access_token = payload.get("access_token")
    if not access_token:
        raise YouTubeAuthError("Google refresh response did not include an access_token.")

    now = time.time()
    expires_in = int(payload.get("expires_in") or 3600)
    updated = dict(token_data)
    updated["access_token"] = access_token
    if payload.get("refresh_token"):
        updated["refresh_token"] = payload["refresh_token"]
    if payload.get("scope"):
        updated["scope"] = payload["scope"]
    updated["token_type"] = payload.get("token_type") or updated.get("token_type") or "Bearer"
    updated["expires_at"] = now + expires_in
    updated["refreshed_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if token_path:
        save_token(token_path, updated)
    return updated


def get_valid_access_token(client_secrets_path, token_path):
    """Return a valid (access_token, token_data), refreshing automatically if expired."""
    if not os.path.exists(client_secrets_path):
        raise YouTubeAuthError(
            f"YouTube OAuth credentials not found ({client_secrets_path}). "
            "Configure them in the GUI (YouTube Shorts card) or place your Google Desktop OAuth JSON there."
        )
    client_info = parse_client_secrets(client_secrets_path)
    token_data = load_token(token_path)
    if not token_data or not (token_data.get("access_token") or token_data.get("refresh_token")):
        raise YouTubeAuthError(
            "YouTube account is not connected yet. Connect in the GUI or run: venv/bin/python bin/run_daily.py yt_auth"
        )

    expires_at = float(token_data.get("expires_at") or 0)
    if not token_data.get("access_token") or expires_at <= time.time() + 60:
        token_data = refresh_access_token(client_info, token_data, token_path=token_path)

    return token_data["access_token"], token_data


def fetch_channel_info(access_token, timeout=20):
    """Fetch authenticated user's YouTube channel metadata via channels.list?mine=true."""
    try:
        resp = requests.get(
            YT_CHANNELS_URL,
            params={"part": "snippet,statistics", "mine": "true"},
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=timeout,
        )
    except requests.RequestException as e:
        raise YouTubeAuthError(f"Network error checking YouTube channel: {e}") from e

    if resp.status_code != 200:
        msg, reason = _extract_google_error(resp)
        if reason in ("quotaExceeded", "dailyLimitExceeded"):
            raise YouTubeQuotaError(f"YouTube API quota exceeded: {msg}", reason=reason)
        raise YouTubeAuthError(f"YouTube channel check failed ({resp.status_code}): {msg}")

    data = resp.json()
    items = data.get("items") or []
    if not items:
        raise YouTubeAuthError(
            "Signed-in Google account has no YouTube channel. Create a channel on youtube.com first."
        )
    item = items[0]
    snip = item.get("snippet") or {}
    stats = item.get("statistics") or {}
    thumbs = snip.get("thumbnails") or {}
    thumb_url = (
        (thumbs.get("default") or {}).get("url")
        or (thumbs.get("medium") or {}).get("url")
        or ""
    )
    return {
        "id": item.get("id") or "",
        "title": snip.get("title") or "",
        "custom_url": snip.get("customUrl") or "",
        "thumbnail": thumb_url,
        "subscriber_count": stats.get("subscriberCount"),
        "video_count": stats.get("videoCount"),
    }


def _iso_from_epoch(ts):
    if not ts:
        return None
    try:
        return dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError, OSError):
        return None


def _channel_names_match(expected_name, channel):
    """Return True if normalized expected_name matches channel title or custom_url."""
    norm = lambda s: re.sub(r"[^a-z0-9]+", "", str(s or "").lower())
    exp = norm(expected_name)
    if not exp or not isinstance(channel, dict):
        return True
    return exp in {norm(channel.get("title")), norm(channel.get("custom_url"))}


def get_connection_status(cfg, work_root, verify_live=True):
    """Inspect YouTube OAuth setup, token status, and (optionally) live channel connection."""
    yt_cfg = resolve_youtube_cfg(cfg, work_root)
    sec_path = yt_cfg["client_secrets_path"]
    tok_path = yt_cfg["token_path"]
    expected_channel_name = str(cfg.get("channel_name") or "").strip() if isinstance(cfg, dict) else ""

    status = {
        "enabled": yt_cfg["enabled"],
        "has_client_secrets": False,
        "client_type": None,
        "client_id_masked": None,
        "client_secrets_path": sec_path,
        "has_token": False,
        "token_path": tok_path,
        "connected": False,
        "verified_live": False,
        "channel": None,
        "expected_channel_name": expected_channel_name,
        "channel_mismatch": False,
        "scopes": [],
        "token_expires_at": None,
        "error": None,
        "warnings": [],
        "settings": safe_settings_view(yt_cfg),
    }

    client_info = None
    if os.path.exists(sec_path):
        try:
            client_info = parse_client_secrets(sec_path)
            status["has_client_secrets"] = True
            status["client_type"] = client_info["client_type"]
            status["client_id_masked"] = mask_client_id(client_info["client_id"])
            if client_info["client_type"] == "web":
                status["warnings"].append(
                    "OAuth client is type 'web'. Make sure this GUI's exact Redirect URI is listed under "
                    "Authorized redirect URIs in Google Cloud Console (or switch to a 'Desktop app' client)."
                )
        except YouTubeAuthError as e:
            status["error"] = str(e)

    token_data = None
    if os.path.exists(tok_path):
        try:
            token_data = load_token(tok_path)
            if token_data:
                status["has_token"] = True
                raw_scope = token_data.get("scope") or ""
                status["scopes"] = raw_scope.split() if isinstance(raw_scope, str) else list(raw_scope)
                status["token_expires_at"] = _iso_from_epoch(token_data.get("expires_at"))
                if isinstance(token_data.get("channel"), dict):
                    status["channel"] = token_data["channel"]
        except YouTubeAuthError as e:
            status["error"] = str(e)

    if status["has_client_secrets"] and status["has_token"]:
        if verify_live:
            try:
                access_token, refreshed_token = get_valid_access_token(sec_path, tok_path)
                channel = fetch_channel_info(access_token)
                status["connected"] = True
                status["verified_live"] = True
                status["channel"] = channel
                status["token_expires_at"] = _iso_from_epoch(refreshed_token.get("expires_at"))
                raw_scope = refreshed_token.get("scope") or ""
                status["scopes"] = raw_scope.split() if isinstance(raw_scope, str) else list(raw_scope)
                if refreshed_token.get("channel") != channel:
                    refreshed_token["channel"] = channel
                    try:
                        save_token(tok_path, refreshed_token)
                    except OSError:
                        pass
            except YouTubeError as e:
                status["connected"] = False
                status["error"] = str(e)
        else:
            has_usable = bool(token_data.get("refresh_token") or (
                token_data.get("access_token") and float(token_data.get("expires_at") or 0) > time.time() + 60
            ))
            status["connected"] = has_usable
            if not has_usable and not status["error"]:
                status["error"] = "Saved token has no refresh token and is expired; reconnect your account."

    if (
        status["connected"]
        and isinstance(status.get("channel"), dict)
        and expected_channel_name
        and not _channel_names_match(expected_channel_name, status["channel"])
    ):
        status["channel_mismatch"] = True
        actual_title = status["channel"].get("title") or status["channel"].get("custom_url") or "unknown channel"
        handle = status["channel"].get("custom_url") or ""
        handle_part = f" ({handle})" if handle else ""
        status["warnings"].append(
            f"Channel mismatch: this config expects '{expected_channel_name}', "
            f"but the saved token is connected to '{actual_title}'{handle_part}. "
            f"Click 'Reconnect account' and select the {expected_channel_name} channel."
        )

    if yt_cfg["privacy_status"] == "public":
        status["warnings"].append(
            "Unverified Google Cloud OAuth projects are locked to 'private' by YouTube until verified."
        )

    return status


def disconnect(token_path):
    """Best-effort revoke saved OAuth token with Google and remove local token file."""
    tok = None
    try:
        tok = load_token(token_path)
    except YouTubeError:
        tok = None

    if isinstance(tok, dict):
        revoke_target = tok.get("refresh_token") or tok.get("access_token")
        if revoke_target:
            try:
                requests.post(
                    GOOGLE_REVOKE_URL,
                    params={"token": revoke_target},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=10,
                )
            except requests.RequestException:
                pass

    removed = False
    if token_path and os.path.exists(token_path):
        try:
            os.remove(token_path)
            removed = True
        except OSError:
            pass
    return removed


def render_oauth_result_html(ok, title, detail, channel=None, post_message=False):
    """Render clean dark-themed HTML response for OAuth browser callback."""
    safe_title = html.escape(str(title))
    safe_detail = html.escape(str(detail))
    badge_bg = "rgba(34,197,94,0.16)" if ok else "rgba(239,68,68,0.16)"
    badge_fg = "#86efac" if ok else "#fca5a5"
    badge_txt = "Connected" if ok else "Authentication Failed"

    chan_html = ""
    if ok and isinstance(channel, dict) and channel.get("title"):
        handle = f" ({html.escape(channel['custom_url'])})" if channel.get("custom_url") else ""
        chan_html = f'<div class="chan">{html.escape(channel["title"])}{handle}</div>'

    pm_script = ""
    if post_message:
        payload = json.dumps({
            "type": "yt_oauth_done",
            "ok": bool(ok),
            "error": None if ok else str(detail),
            "channel": channel if ok else None,
        })
        auto_close = "setTimeout(function(){ window.close(); }, 1400);" if ok else ""
        pm_script = (
            "<script>"
            "try {"
            "  if (window.opener) {"
            f"    window.opener.postMessage({payload}, window.location.origin);"
            "  }"
            "} catch (e) {}"
            f"{auto_close}"
            "</script>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  body {{ margin:0; background:#0f1117; color:#e6eaf2; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
          display:flex; align-items:center; justify-content:center; min-height:100vh; padding:24px; }}
  .box {{ max-width:460px; width:100%; background:#161a23; border:1px solid #252b3b; border-radius:12px; padding:24px; text-align:center; }}
  .badge {{ display:inline-block; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:650;
            background:{badge_bg}; color:{badge_fg}; margin-bottom:12px; }}
  h1 {{ margin:0 0 8px 0; font-size:18px; }}
  .chan {{ font-size:15px; font-weight:600; color:#93c5fd; margin-bottom:10px; }}
  p {{ margin:0 0 18px 0; color:#8b95a7; font-size:13.5px; line-height:1.5; }}
  button {{ background:#1c212d; color:#e6eaf2; border:1px solid #343d52; border-radius:8px; padding:8px 16px;
            font-size:13px; cursor:pointer; }}
  button:hover {{ background:#232a39; }}
</style>
</head>
<body>
  <div class="box">
    <div class="badge">{badge_txt}</div>
    <h1>{safe_title}</h1>
    {chan_html}
    <p>{safe_detail}</p>
    <button type="button" onclick="window.close()">Close Window</button>
  </div>
  {pm_script}
</body>
</html>"""


def run_cli_oauth_flow(client_secrets_path, token_path, open_browser=True, timeout_s=180, log=print):
    """Run interactive loopback OAuth 2.0 flow on an ephemeral localhost port (CLI)."""
    client_info = parse_client_secrets(client_secrets_path)
    state = secrets.token_urlsafe(24)
    code_verifier, code_challenge = build_pkce_pair()

    outcome = {"done": threading.Event(), "code": None, "error": None}

    class _CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _write_html(self, status_code, body_str):
            raw = body_str.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/oauth2callback":
                self._write_html(404, render_oauth_result_html(False, "Not Found", "Unknown callback path."))
                return
            qs = urllib.parse.parse_qs(parsed.query)
            got_state = (qs.get("state") or [""])[0]
            if got_state != state:
                outcome["error"] = "OAuth state mismatch (possible CSRF or stale tab)."
                self._write_html(400, render_oauth_result_html(False, "State Mismatch", outcome["error"]))
                outcome["done"].set()
                return
            if qs.get("error"):
                err = (qs.get("error") or ["access_denied"])[0]
                desc = (qs.get("error_description") or [""])[0]
                outcome["error"] = f"{err}: {desc}" if desc else err
                self._write_html(400, render_oauth_result_html(False, "Sign-In Cancelled", outcome["error"]))
                outcome["done"].set()
                return
            code = (qs.get("code") or [""])[0]
            if not code:
                outcome["error"] = "Authorization response did not contain a code."
                self._write_html(400, render_oauth_result_html(False, "Missing Code", outcome["error"]))
                outcome["done"].set()
                return
            outcome["code"] = code
            self._write_html(
                200,
                render_oauth_result_html(
                    True,
                    "Authorization Received",
                    "You can close this tab and return to your terminal.",
                ),
            )
            outcome["done"].set()

    srv = HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = srv.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/oauth2callback"
    auth_url = build_auth_url(client_info, redirect_uri, state, code_challenge)

    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        log(f"Open this URL in your browser to authorize YouTube Shorts upload:\n  {auth_url}")
        if open_browser:
            try:
                webbrowser.open(auth_url)
            except Exception:
                pass
        log(f"Waiting up to {timeout_s}s for Google OAuth callback on {redirect_uri} ...")
        if not outcome["done"].wait(timeout=timeout_s):
            raise YouTubeAuthError(f"Timed out after {timeout_s}s waiting for Google OAuth callback.")
    finally:
        srv.shutdown()
        srv.server_close()

    if outcome["error"]:
        raise YouTubeAuthError(f"Google OAuth error: {outcome['error']}")

    token_data = exchange_code_for_token(client_info, outcome["code"], redirect_uri, code_verifier)
    channel = fetch_channel_info(token_data["access_token"])
    token_data["channel"] = channel
    save_token(token_path, token_data)
    log(f"Connected YouTube channel: {channel['title']} ({channel.get('custom_url') or channel['id']})")
    return channel


def _sanitize_text(text):
    """Remove angle brackets forbidden by YouTube metadata API and control chars."""
    s = str(text or "")
    s = re.sub(r"[<>]", "", s)
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", s)
    return s


def _truncate_clean(text, limit):
    s = text.strip()
    if len(s) <= limit:
        return s
    cut = s[:limit].rsplit(" ", 1)[0].strip()
    return cut if len(cut) >= limit // 2 else s[:limit].strip()


_HEURISTIC_CATEGORY_PATTERNS = (
    ("2", (
        "car", "cars", "supercar", "hypercar", "truck", "trucks", "corvette", "koenigsegg",
        "regera", "lamborghini", "ferrari", "porsche", "bugatti", "bmw", "mercedes", "mustang",
        "camaro", "tesla", "cybertruck", "motorcycle", "drift", "drifting", "dyno", "horsepower",
        "exhaust", "turbo", "engine", "durability test", "crash test", "offroad", "off-road",
        "drag race", "racecar", "f1", "nascar", "motorsport", "automotive", "vehicle", "suv",
    )),
    ("20", (
        "gaming", "gamer", "gameplay", "esports", "gta", "gta6", "gtavi", "gta5", "gtav",
        "minecraft", "fortnite", "valorant", "roblox", "cod", "warzone", "apex", "overwatch",
        "league of legends", "dota", "csgo", "cs2", "elden ring", "twitch", "speedrun",
        "boss fight", "xbox", "playstation", "ps5", "nintendo", "steam", "arc raiders",
        "tarkov", "fps", "mmorpg", "rpg", "npc",
    )),
    ("17", (
        "sport", "sports", "nba", "nfl", "mlb", "nhl", "ufc", "mma", "boxing", "soccer",
        "football", "basketball", "baseball", "hockey", "tennis", "golf", "wrestling",
        "olympics", "athlete", "touchdown", "dunk", "goal", "knockout", "championship",
        "workout", "gym", "marathon",
    )),
    ("10", (
        "music", "song", "songs", "album", "concert", "festival", "dj", "rap", "rapper",
        "hiphop", "hip-hop", "singer", "singing", "guitar", "piano", "drums", "beat",
        "remix", "freestyle", "lyrics", "spotify", "band", "tour",
    )),
    ("15", (
        "pet", "pets", "animal", "animals", "dog", "dogs", "puppy", "cat", "cats",
        "kitten", "wildlife", "zoo", "horse", "bird", "fish", "aquarium",
    )),
    ("28", (
        "tech", "technology", "science", "ai", "artificial intelligence", "llm", "robot",
        "robotics", "rocket", "spacex", "nasa", "physics", "chemistry", "biology",
        "coding", "programming", "software", "hardware", "iphone", "android", "gpu", "cpu",
        "computer", "engineering", "experiment", "gadget",
    )),
    ("26", (
        "howto", "how to", "tutorial", "diy", "recipe", "cooking", "baking", "makeup",
        "fashion", "skincare", "hairstyle", "style", "outfit", "craft", "woodworking",
        "repair", "guide", "lifehack",
    )),
    ("27", (
        "education", "educational", "lesson", "lecture", "explained", "explain", "history",
        "documentary", "math", "science class", "university", "learn", "learning", "study",
    )),
    ("25", (
        "news", "politics", "political", "election", "president", "congress", "government",
        "breaking news", "journalist", "economy", "stock market", "geopolitics", "court",
    )),
    ("1", (
        "film", "movie", "movies", "cinema", "anime", "animation", "animated", "cartoon",
        "trailer", "short film", "cgi", "vfx", "pixar", "disney",
    )),
    ("19", (
        "travel", "vacation", "trip", "flight", "airport", "hotel", "resort", "city",
        "country", "island", "hiking", "camping", "road trip", "vlog", "tourist",
    )),
    ("23", (
        "comedy", "standup", "stand-up", "comedian", "skit", "parody", "satire", "prank",
        "pranks", "roast", "joke", "jokes",
    )),
    ("29", (
        "nonprofit", "charity", "activism", "donate", "donation", "fundraiser", "volunteer",
        "humanitarian",
    )),
)

_CATEGORY_NAME_TO_ID = {name.lower(): cid for cid, name in YOUTUBE_CATEGORIES.items()}


def heuristic_video_category(item, fallback_category_id=DEFAULT_FALLBACK_CATEGORY_ID):
    """Deterministically infer a valid YouTube category ID from clip metadata text."""
    fb_id = str(fallback_category_id or DEFAULT_FALLBACK_CATEGORY_ID).strip()
    if not is_valid_category_id(fb_id):
        fb_id = DEFAULT_FALLBACK_CATEGORY_ID

    if not isinstance(item, dict):
        return {
            "category_id": fb_id,
            "category_name": category_name(fb_id),
            "source": "heuristic",
            "reason": "Default category (no clip metadata)",
        }

    parts = [
        item.get("title_note"),
        item.get("title"),
        item.get("hook"),
        item.get("desc"),
        item.get("story"),
        item.get("why"),
        item.get("topic"),
        item.get("vod_title"),
        item.get("vod_channel"),
        item.get("creator"),
    ]
    tags = item.get("tags") or []
    if isinstance(tags, (list, tuple)):
        parts.extend(str(t).lstrip("#") for t in tags)
    elif tags:
        parts.append(str(tags))

    blob = " ".join(str(p) for p in parts if p).lower()
    blob_norm = re.sub(r"[^a-z0-9]+", " ", blob).strip()

    best_id = None
    best_hits = 0
    best_terms = []
    if blob_norm:
        for cid, keywords in _HEURISTIC_CATEGORY_PATTERNS:
            hits = []
            for kw in keywords:
                if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", blob_norm):
                    hits.append(kw)
            if len(hits) > best_hits:
                best_hits = len(hits)
                best_id = cid
                best_terms = hits

    if best_id and best_hits > 0:
        sample = ", ".join(best_terms[:3])
        return {
            "category_id": best_id,
            "category_name": category_name(best_id),
            "source": "heuristic",
            "reason": f"Matched keywords: {sample}",
        }

    return {
        "category_id": fb_id,
        "category_name": category_name(fb_id),
        "source": "heuristic",
        "reason": "No domain-specific match; using default Entertainment category",
    }


def _validate_category_reply(obj):
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    raw = obj.get("category_id")
    if isinstance(raw, int) and not isinstance(raw, bool):
        cid = str(raw)
    else:
        s = str(raw or "").strip()
        if s.lower() in _CATEGORY_NAME_TO_ID:
            cid = _CATEGORY_NAME_TO_ID[s.lower()]
        else:
            m = re.match(r"^(\d+)", s)
            cid = m.group(1) if m else s
    if not is_valid_category_id(cid):
        raise ValueError(f"category_id must be one of {list(YOUTUBE_CATEGORIES.keys())}, got {raw!r}")
    reason = re.sub(r"\s+", " ", str(obj.get("reason") or "")).strip()[:160]
    return {"category_id": cid, "reason": reason}


def classify_video_category(
    item,
    cfg=None,
    llm_client=None,
    image_path=None,
    fallback_category_id=DEFAULT_FALLBACK_CATEGORY_ID,
    log=None,
):
    """Classify a clip's YouTube category via AI (with optional frame) and heuristic fallback."""
    fb = heuristic_video_category(item, fallback_category_id=fallback_category_id)
    src = item if isinstance(item, dict) else {}

    active_client = llm_client
    if active_client is None:
        llm_cfg = cfg.get("llm") if isinstance(cfg, dict) and isinstance(cfg.get("llm"), dict) else None
        if not llm_cfg or not llm_cfg.get("base_url") or not llm_cfg.get("model"):
            return fb
        try:
            import llm as llmmod
            ok, msg, _ = llmmod.check_server(llm_cfg)
            if not ok:
                if log:
                    log(f"    category classifier: LLM unavailable ({msg}); using heuristic ({fb['category_id']} {fb['category_name']})")
                return fb
            active_client = llmmod.LLM(llm_cfg, log=log or (lambda *a: None))
        except Exception as e:
            if log:
                log(f"    category classifier: LLM check failed ({e}); using heuristic ({fb['category_id']} {fb['category_name']})")
            return fb

    cat_lines = "\n".join(f"  {cid}: {name}" for cid, name in YOUTUBE_CATEGORIES.items())
    tags_val = src.get("tags") or []
    tags_str = " ".join(str(t) for t in tags_val) if isinstance(tags_val, (list, tuple)) else str(tags_val)
    evidence_lines = [
        f"Title: {src.get('title_note') or src.get('title') or '(none)'}",
        f"On-screen hook: {src.get('hook') or '(none)'}",
        f"Description: {src.get('desc') or '(none)'}",
        f"Story/Why: {src.get('story') or src.get('why') or '(none)'}",
        f"Hashtags: {tags_str or '(none)'}",
        f"Inferred topic: {src.get('topic') or '(none)'}",
        f"Source video title: {src.get('vod_title') or '(none)'}",
        f"Source channel/creator: {src.get('vod_channel') or src.get('creator') or '(none)'}",
    ]
    if src.get("transcript"):
        evidence_lines.append(f"Transcript excerpt: {str(src['transcript'])[:600]}")

    has_image = bool(image_path and os.path.isfile(image_path))
    img_note = " A frame from the video is attached to help identify what is shown on screen." if has_image else ""
    prompt = (
        "Choose the single best YouTube Data API video category for this vertical Short based on its actual contents."
        f"{img_note}\n\n"
        "Valid YouTube categories:\n"
        f"{cat_lines}\n\n"
        "Guidelines:\n"
        "- Prefer the most specific accurate category: cars/supercars/durability tests/trucks -> 2 (Autos & Vehicles), "
        "video game footage/playthroughs -> 20 (Gaming), sports/MMA/basketball -> 17 (Sports), "
        "songs/concerts/music -> 10 (Music), pets/animals -> 15 (Pets & Animals), "
        "tech/AI/science/engineering -> 28 (Science & Technology), tutorials/cooking/DIY -> 26 (Howto & Style), "
        "stand-up/skits/pranks -> 23 (Comedy), general IRL stunts/reactions/streamer moments -> 24 (Entertainment).\n"
        "- Do not pick 20 (Gaming) unless the clip is actually about video games.\n\n"
        "Clip evidence:\n"
        + "\n".join(evidence_lines)
        + '\n\nReply with ONLY JSON: {"category_id":"2","reason":"short explanation"}'
    )

    user_parts = prompt
    if has_image:
        try:
            import llm as llmmod
            user_parts = [{"type": "text", "text": prompt}, llmmod.image_part(image_path)]
        except Exception:
            user_parts = prompt

    try:
        got = active_client.chat_json(
            "categorize_video",
            "You classify YouTube Shorts into the single best YouTube category ID. Answer only with JSON.",
            user_parts,
            _validate_category_reply,
            schema=CATEGORY_SCHEMA,
            mock_fn=lambda: {"category_id": fb["category_id"], "reason": fb["reason"]},
            max_tokens=300,
            reasoning_effort="none",
        )
        cid = got["category_id"]
        return {
            "category_id": cid,
            "category_name": category_name(cid),
            "source": "llm",
            "reason": got.get("reason") or "Classified by AI",
        }
    except Exception as e:
        if log:
            log(f"    category classifier: AI failed ({e}); using heuristic ({fb['category_id']} {fb['category_name']})")
        return fb


def build_video_metadata(pick, yt_cfg, vod_info=None, publish_at=None, privacy_override=None, category_override=None):
    """Build YouTube Data API v3 videos.insert JSON body from a pipeline pick."""
    raw_title = pick.get("title_note") or pick.get("title") or "Short Clip"
    title = re.sub(r"\s+", " ", _sanitize_text(raw_title)).strip()
    title = _truncate_clean(title, 100) or "Short Clip"

    raw_tags = pick.get("tags") or []
    hashtags = []
    seen_hash = set()
    for t in raw_tags:
        s = re.sub(r"\s+", "", _sanitize_text(str(t))).strip()
        if not s:
            continue
        if not s.startswith("#"):
            s = "#" + s
        low = s.lower()
        if low not in seen_hash:
            seen_hash.add(low)
            hashtags.append(s)

    if yt_cfg.get("append_shorts_hashtag", True) and "#shorts" not in seen_hash:
        hashtags.insert(0, "#shorts")
        seen_hash.add("#shorts")

    # API tags array (without leading '#'), capped cleanly under YouTube's 500-char total budget
    api_tags = []
    seen_api = set()
    tag_chars = 0
    for h in hashtags:
        clean = h.lstrip("#").strip()
        if not clean:
            continue
        low = clean.lower()
        if low in seen_api:
            continue
        cost = len(clean) + (3 if " " in clean else 1)
        if tag_chars + cost > 450:
            break
        seen_api.add(low)
        api_tags.append(clean)
        tag_chars += cost

    desc_parts = []
    raw_desc = _sanitize_text(pick.get("desc") or "").strip()
    if raw_desc:
        desc_parts.append(raw_desc)
    if hashtags:
        desc_parts.append(" ".join(hashtags))
    if yt_cfg.get("include_source_credit") and isinstance(vod_info, dict) and vod_info.get("url"):
        desc_parts.append(f"Source: {vod_info['url']}")
    description = "\n\n".join(desc_parts)
    if len(description) > 5000:
        description = description[:5000].rstrip()

    privacy = (privacy_override or yt_cfg.get("privacy_status") or "private").strip().lower()
    if privacy not in PRIVACY_MODES:
        privacy = "private"

    status_obj = {
        "privacyStatus": "private" if publish_at else privacy,
        "selfDeclaredMadeForKids": bool(yt_cfg.get("made_for_kids", False)),
        "embeddable": True,
    }
    if publish_at:
        status_obj["publishAt"] = publish_at

    raw_cat_ov = str(category_override or "").strip()
    raw_pick_cat = str(pick.get("category_id") or "").strip()
    raw_cfg_cat = str(yt_cfg.get("category_id") or "").strip()
    if raw_cat_ov.isdigit():
        cat_id = raw_cat_ov
    elif raw_pick_cat.isdigit():
        cat_id = raw_pick_cat
    elif raw_cfg_cat.isdigit():
        cat_id = raw_cfg_cat
    else:
        cat_id = heuristic_video_category(pick)["category_id"]

    snippet_obj = {
        "title": title,
        "description": description,
        "tags": api_tags,
        "categoryId": cat_id,
    }
    lang = str(yt_cfg.get("default_language") or "").strip()
    if lang:
        snippet_obj["defaultLanguage"] = lang

    body = {
        "snippet": snippet_obj,
        "status": status_obj,
    }
    notify_subscribers = bool(yt_cfg.get("notify_subscribers", True))
    return body, notify_subscribers


def compute_schedule_times(count, spacing_hours, delay_minutes=30, now_utc=None):
    """Return list of ISO-8601 UTC publishAt timestamps spaced by spacing_hours (or [None]*count)."""
    if count <= 0:
        return []
    spacing = float(spacing_hours or 0)
    if spacing <= 0:
        return [None] * count
    base = now_utc or dt.datetime.now(dt.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=dt.timezone.utc)
    start = base + dt.timedelta(minutes=max(0, int(delay_minutes or 0)))
    return [
        (start + dt.timedelta(hours=spacing * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for i in range(count)
    ]


def _query_upload_offset(upload_uri, access_token, total_size, timeout=30):
    """Query Google resumable upload session for currently received byte offset."""
    resp = requests.put(
        upload_uri,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Length": "0",
            "Content-Range": f"bytes */{total_size}",
        },
        timeout=timeout,
    )
    if resp.status_code in (200, 201):
        return total_size, resp
    if resp.status_code == 308:
        rng = resp.headers.get("Range") or ""
        m = re.search(r"bytes=0-(\d+)", rng)
        return (int(m.group(1)) + 1 if m else 0), None
    msg, _ = _extract_google_error(resp)
    raise YouTubeError(f"Failed to query upload progress ({resp.status_code}): {msg}")


def upload_video(
    access_token,
    video_path,
    metadata_body,
    notify_subscribers=True,
    log=None,
    chunk_size=8 * 1024 * 1024,
    max_retries=4,
    retry_base_sleep=2.0,
):
    """Upload an MP4 file to YouTube via the Resumable Upload Protocol."""
    if not video_path or not os.path.exists(video_path):
        raise YouTubeError(f"Video file not found: {video_path}")
    total_size = os.path.getsize(video_path)
    if total_size <= 0:
        raise YouTubeError(f"Video file is empty: {video_path}")

    # Google requires chunk sizes to be a multiple of 256 KB (262144 bytes)
    unit = 262144
    chunk_size = max(unit, (int(chunk_size) // unit) * unit)

    init_headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Length": str(total_size),
        "X-Upload-Content-Type": "video/mp4",
    }
    init_params = {
        "uploadType": "resumable",
        "part": "snippet,status",
        "notifySubscribers": "true" if notify_subscribers else "false",
    }
    try:
        init_resp = requests.post(
            YT_UPLOAD_URL,
            params=init_params,
            headers=init_headers,
            json=metadata_body,
            timeout=60,
        )
    except requests.RequestException as e:
        raise YouTubeError(f"Network error initiating YouTube upload: {e}") from e

    if init_resp.status_code not in (200, 201):
        msg, reason = _extract_google_error(init_resp)
        if reason in ("quotaExceeded", "uploadLimitExceeded", "dailyLimitExceeded"):
            raise YouTubeQuotaError(f"YouTube upload quota/limit reached ({reason}): {msg}", reason=reason)
        if init_resp.status_code in (401, 403) and reason in ("authError", "unauthorized", "forbidden"):
            raise YouTubeAuthError(f"YouTube upload unauthorized ({init_resp.status_code}): {msg}")
        raise YouTubeError(f"YouTube upload init failed ({init_resp.status_code}): {msg}")

    upload_uri = init_resp.headers.get("Location")
    if not upload_uri:
        raise YouTubeError("YouTube upload init response missing Location header.")

    offset = 0
    retries = 0
    final_resp = None
    mb_total = total_size / (1024 * 1024)

    with open(video_path, "rb") as f:
        while offset < total_size:
            f.seek(offset)
            chunk = f.read(chunk_size)
            if not chunk:
                break
            end = offset + len(chunk) - 1
            headers = {
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "video/mp4",
                "Content-Length": str(len(chunk)),
                "Content-Range": f"bytes {offset}-{end}/{total_size}",
            }
            try:
                resp = requests.put(upload_uri, headers=headers, data=chunk, timeout=180)
            except requests.RequestException as e:
                retries += 1
                if retries > max_retries:
                    raise YouTubeError(f"Upload failed after {max_retries} network retries: {e}") from e
                sleep_s = retry_base_sleep * (2 ** (retries - 1))
                if log:
                    log(f"    upload network hiccup ({e}); retrying in {sleep_s:.0f}s ...")
                time.sleep(sleep_s)
                try:
                    offset, done_resp = _query_upload_offset(upload_uri, access_token, total_size)
                    if done_resp is not None:
                        final_resp = done_resp
                        break
                except YouTubeError:
                    pass
                continue

            if resp.status_code in (200, 201):
                final_resp = resp
                offset = total_size
                break

            if resp.status_code == 308:
                retries = 0
                rng = resp.headers.get("Range") or ""
                m = re.search(r"bytes=0-(\d+)", rng)
                offset = int(m.group(1)) + 1 if m else (end + 1)
                if log:
                    pct = int(round(100.0 * offset / total_size))
                    log(f"    uploaded {offset / (1024 * 1024):.1f}/{mb_total:.1f} MB ({pct}%)")
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                msg, reason = _extract_google_error(resp)
                if reason in ("quotaExceeded", "uploadLimitExceeded", "dailyLimitExceeded"):
                    raise YouTubeQuotaError(f"YouTube upload quota/limit reached ({reason}): {msg}", reason=reason)
                retries += 1
                if retries > max_retries:
                    raise YouTubeError(f"Upload failed after {max_retries} retries ({resp.status_code}): {msg}")
                sleep_s = retry_base_sleep * (2 ** (retries - 1))
                if log:
                    log(f"    upload HTTP {resp.status_code} ({msg}); retrying in {sleep_s:.0f}s ...")
                time.sleep(sleep_s)
                offset, done_resp = _query_upload_offset(upload_uri, access_token, total_size)
                if done_resp is not None:
                    final_resp = done_resp
                    break
                continue

            msg, reason = _extract_google_error(resp)
            if reason in ("quotaExceeded", "uploadLimitExceeded", "dailyLimitExceeded"):
                raise YouTubeQuotaError(f"YouTube upload quota/limit reached ({reason}): {msg}", reason=reason)
            raise YouTubeError(f"YouTube upload chunk rejected ({resp.status_code}): {msg}")

    if final_resp is None:
        raise YouTubeError("Upload loop ended without a completion response from YouTube.")

    data = final_resp.json()
    vid = data.get("id")
    if not vid:
        raise YouTubeError(f"YouTube upload response missing video id: {data}")

    st = data.get("status") or {}
    snip = data.get("snippet") or {}
    cat_id = str(snip.get("categoryId") or metadata_body["snippet"]["categoryId"])
    result = {
        "video_id": vid,
        "url": f"https://youtube.com/shorts/{vid}",
        "studio_url": f"https://studio.youtube.com/video/{vid}/edit",
        "title": snip.get("title") or metadata_body["snippet"]["title"],
        "privacy_status": st.get("privacyStatus") or metadata_body["status"]["privacyStatus"],
        "category_id": cat_id,
        "category_name": category_name(cat_id),
        "publish_at": st.get("publishAt") or metadata_body["status"].get("publishAt"),
        "uploaded_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    quota_hint = extract_quota_headers(final_resp) or extract_quota_headers(init_resp)
    if quota_hint:
        result["quota_hint"] = quota_hint
    return result


def wait_for_video_processing(access_token, video_id, timeout_s=120, poll_s=6, log=None):
    """Poll videos.list?part=processingDetails until processingStatus is 'succeeded' or timeout."""
    deadline = time.time() + max(0.0, float(timeout_s or 0))
    step = max(2.0, float(poll_s or 6))
    last_status = "unknown"
    while True:
        try:
            resp = requests.get(
                YT_VIDEOS_URL,
                params={"part": "processingDetails", "id": video_id},
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=20,
            )
        except requests.RequestException as e:
            if time.time() >= deadline:
                raise YouTubeError(f"Network error checking video processing for {video_id}: {e}") from e
            time.sleep(min(step, max(0.5, deadline - time.time())))
            continue

        if resp.status_code != 200:
            msg, reason = _extract_google_error(resp)
            if reason in ("quotaExceeded", "dailyLimitExceeded"):
                raise YouTubeQuotaError(f"YouTube API quota exceeded checking processing: {msg}", reason=reason)
            if resp.status_code in (401, 403) and reason in ("authError", "unauthorized", "forbidden"):
                raise YouTubeAuthError(f"YouTube unauthorized checking processing ({resp.status_code}): {msg}")
            raise YouTubeError(f"YouTube videos.list failed ({resp.status_code}): {msg}")

        items = (resp.json() or {}).get("items") or []
        if items:
            pd = items[0].get("processingDetails") or {}
            status = str(pd.get("processingStatus") or "unknown").strip().lower()
            last_status = status
            if status == "succeeded":
                return status
            if status in ("failed", "terminated"):
                return status
        if time.time() >= deadline:
            return last_status
        if log:
            log(f"    waiting for YouTube processing ({video_id}: {last_status})...")
        time.sleep(min(step, max(0.5, deadline - time.time())))


def upload_thumbnail(
    access_token,
    video_id,
    image_path,
    wait_for_processing=True,
    processing_wait_s=120,
    processing_poll_s=6,
    log=None,
):
    """Set a custom thumbnail for a YouTube video/Short via thumbnails.set."""
    if not video_id:
        raise YouTubeError("video_id is required to upload thumbnail")
    if not image_path or not os.path.exists(image_path):
        raise YouTubeError(f"Thumbnail file not found: {image_path}")
    size = os.path.getsize(image_path)
    if size <= 0:
        raise YouTubeError(f"Thumbnail file is empty: {image_path}")
    if size > 50 * 1024 * 1024:
        raise YouTubeError(f"Thumbnail file exceeds 50 MB YouTube limit ({size} bytes)")

    low = str(image_path).lower()
    if low.endswith(".png"):
        mime = "image/png"
    elif low.endswith((".jpg", ".jpeg")):
        mime = "image/jpeg"
    else:
        raise YouTubeError(f"Unsupported thumbnail format (expected .jpg/.jpeg/.png): {image_path}")

    if wait_for_processing and int(processing_wait_s or 0) > 0:
        proc_status = wait_for_video_processing(
            access_token,
            video_id,
            timeout_s=processing_wait_s,
            poll_s=processing_poll_s,
            log=log,
        )
        if proc_status in ("failed", "terminated"):
            return {
                "ok": False,
                "status": proc_status,
                "error": f"YouTube video processing {proc_status}; skipped thumbnails.set",
            }
        if proc_status != "succeeded" and log:
            log(f"    processing status after wait was {proc_status!r}; attempting thumbnails.set anyway")

    with open(image_path, "rb") as f:
        img_bytes = f.read()

    try:
        resp = requests.post(
            YT_THUMBNAILS_SET_URL,
            params={"videoId": video_id, "uploadType": "media"},
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": mime,
            },
            data=img_bytes,
            timeout=60,
        )
    except requests.RequestException as e:
        raise YouTubeError(f"Network error uploading YouTube thumbnail: {e}") from e

    if resp.status_code not in (200, 201):
        msg, reason = _extract_google_error(resp)
        if reason in ("quotaExceeded", "uploadLimitExceeded", "dailyLimitExceeded"):
            raise YouTubeQuotaError(f"YouTube thumbnail quota exceeded ({reason}): {msg}", reason=reason)
        if resp.status_code == 401 or reason in ("authError", "unauthorized"):
            raise YouTubeAuthError(f"YouTube thumbnail unauthorized ({resp.status_code}): {msg}")
        if resp.status_code == 403:
            raise YouTubeError(
                f"YouTube rejected custom thumbnail (403: {msg}). "
                "Make sure your channel is phone-verified at https://www.youtube.com/verify."
            )
        raise YouTubeError(f"YouTube thumbnails.set failed ({resp.status_code}): {msg}")

    data = resp.json() if resp.text else {}
    return {
        "ok": True,
        "video_id": video_id,
        "uploaded_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "items": data.get("items") if isinstance(data, dict) else None,
    }
