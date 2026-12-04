#!/usr/bin/env python3
"""Persistent YouTube Shorts upload queue, Pacific-Time quota tracker, and batch planner.

Decouples clip generation from YouTube's Data API v3 upload limits (100 videos.insert
calls/day dedicated quota bucket, resetting at 00:00 America/Los_Angeles) so users can
generate unlimited clips/runs at once and drain batches automatically across days.
"""
from collections import defaultdict, deque
import datetime as dt
import json
import os
import secrets
import shutil
import tempfile
from zoneinfo import ZoneInfo

import thumbnails as TH
import youtube_upload as YT

PT_TZ = ZoneInfo("America/Los_Angeles")


def pt_now(now_utc=None):
    """Return current (or given) datetime in America/Los_Angeles (Pacific Time)."""
    base = now_utc or dt.datetime.now(dt.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=dt.timezone.utc)
    return base.astimezone(PT_TZ)


def pt_date_str(now_utc=None):
    """Return YYYY-MM-DD date string in Pacific Time."""
    return pt_now(now_utc).date().isoformat()


def _format_duration_human(seconds):
    secs = max(0, int(seconds))
    h, rem = divmod(secs, 3600)
    m, _ = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m"
    return f"{m}m"


def next_pt_reset_info(now_utc=None):
    """Return Pacific Time date and exact UTC reset info for next midnight PT."""
    now_pt = pt_now(now_utc)
    today_pt = now_pt.date()
    next_midnight_pt = dt.datetime.combine(
        today_pt + dt.timedelta(days=1),
        dt.time(0, 0, 0),
        tzinfo=PT_TZ,
    )
    reset_utc = next_midnight_pt.astimezone(dt.timezone.utc)
    now_as_utc = now_pt.astimezone(dt.timezone.utc)
    secs = max(0, int((reset_utc - now_as_utc).total_seconds()))
    return {
        "pt_date": today_pt.isoformat(),
        "next_reset_utc": reset_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds_until_reset": secs,
        "human_until_reset": _format_duration_human(secs),
    }


def _empty_queue():
    return {
        "version": 1,
        "paused": False,
        "quota_blocked_until_pt_date": None,
        "quota_block_reason": None,
        "quota_block_error": None,
        "api_quota_hint": None,
        "daily_uploads_by_pt_date": {},
        "items": [],
        "batches": [],
    }


def load_queue(queue_path):
    """Load persistent upload queue JSON, returning normalized structure."""
    if not queue_path or not os.path.exists(queue_path):
        return _empty_queue()
    try:
        with open(queue_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError):
        return _empty_queue()
    if not isinstance(raw, dict):
        return _empty_queue()

    out = _empty_queue()
    out["version"] = int(raw.get("version") or 1)
    out["paused"] = bool(raw.get("paused", False))
    out["quota_blocked_until_pt_date"] = raw.get("quota_blocked_until_pt_date") or None
    out["quota_block_reason"] = raw.get("quota_block_reason") or None
    out["quota_block_error"] = raw.get("quota_block_error") or None
    if isinstance(raw.get("api_quota_hint"), dict):
        out["api_quota_hint"] = dict(raw["api_quota_hint"])
    if isinstance(raw.get("daily_uploads_by_pt_date"), dict):
        out["daily_uploads_by_pt_date"] = {
            str(k): int(v) for k, v in raw["daily_uploads_by_pt_date"].items() if isinstance(v, (int, float)) and v >= 0
        }
    if isinstance(raw.get("items"), list):
        out["items"] = [x for x in raw["items"] if isinstance(x, dict) and x.get("id")]
    if isinstance(raw.get("batches"), list):
        out["batches"] = [x for x in raw["batches"] if isinstance(x, dict)]
    return out


def save_queue(queue_path, data):
    """Atomically write upload queue JSON."""
    parent = os.path.dirname(os.path.abspath(queue_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{queue_path}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, queue_path)


def daily_quota_status(queue_data, yt_cfg, now_utc=None):
    """Compute today's Pacific-Time upload usage and remaining quota slots."""
    reset = next_pt_reset_info(now_utc)
    pt_d = reset["pt_date"]
    limit = max(1, int(yt_cfg.get("daily_upload_limit") or YT.DEFAULT_DAILY_UPLOAD_LIMIT))

    by_date = queue_data.get("daily_uploads_by_pt_date") or {}
    recorded = int(by_date.get(pt_d) or 0)
    item_count = sum(
        1 for it in (queue_data.get("items") or [])
        if it.get("status") == "uploaded" and it.get("uploaded_pt_date") == pt_d
    )
    used_today = max(recorded, item_count)
    quota_blocked_today = (queue_data.get("quota_blocked_until_pt_date") == pt_d)

    api_hint = queue_data.get("api_quota_hint")
    has_api_hint = (
        isinstance(api_hint, dict)
        and api_hint.get("pt_date") == pt_d
        and isinstance(api_hint.get("remaining"), int)
        and not isinstance(api_hint.get("remaining"), bool)
        and api_hint["remaining"] >= 0
    )
    if has_api_hint:
        hint_limit = api_hint.get("limit")
        if isinstance(hint_limit, int) and not isinstance(hint_limit, bool) and hint_limit > 0:
            limit = hint_limit
        remaining_today = 0 if quota_blocked_today else max(0, int(api_hint["remaining"]))
        quota_source = "youtube_limit_error" if quota_blocked_today else "youtube_api"
    else:
        remaining_today = 0 if quota_blocked_today else max(0, limit - used_today)
        quota_source = "youtube_limit_error" if quota_blocked_today else "local_estimate"

    return {
        "daily_limit": limit,
        "used_today": used_today,
        "remaining_today": remaining_today,
        "quota_blocked_today": quota_blocked_today,
        "quota_block_reason": queue_data.get("quota_block_reason") if quota_blocked_today else None,
        "quota_block_error": queue_data.get("quota_block_error") if quota_blocked_today else None,
        "quota_source": quota_source,
        "pt_date": pt_d,
        "next_reset_utc": reset["next_reset_utc"],
        "seconds_until_reset": reset["seconds_until_reset"],
        "human_until_reset": reset["human_until_reset"],
    }


def resolve_item_mp4(item):
    """Return first existing MP4 file path for a queue item, or None."""
    for key in ("file_path", "fallback_path"):
        p = item.get(key)
        if p and os.path.exists(p):
            return p
    return None


def resolve_item_thumb(item):
    """Return first existing thumbnail image path for a queue item, or None."""
    for key in ("thumb_path", "thumb_fallback_path"):
        p = item.get(key)
        if p and os.path.isfile(p):
            return p
    mp4 = resolve_item_mp4(item)
    if mp4:
        stem, _ = os.path.splitext(mp4)
        for ext in (".jpg", ".jpeg", ".png"):
            cand = stem + ext
            if os.path.isfile(cand):
                return cand
    return None


def order_pending_items(items, mode="round_robin"):
    """Order pending items by priority desc, then 'round_robin' across creators/runs or 'fifo'."""
    pending = [it for it in (items or []) if it.get("status") == "pending"]
    if not pending:
        return []

    by_prio = defaultdict(list)
    for it in pending:
        try:
            prio = int(it.get("priority") or 0)
        except (TypeError, ValueError):
            prio = 0
        by_prio[prio].append(it)

    ordered = []
    for prio in sorted(by_prio.keys(), reverse=True):
        tier = sorted(
            by_prio[prio],
            key=lambda x: (
                str(x.get("enqueued_at") or ""),
                str(x.get("run_id") or ""),
                str(x.get("clip_n") or ""),
            ),
        )
        if mode == "fifo":
            ordered.extend(tier)
            continue

        # Round-robin across creator (or run_id when creator missing), preserving FIFO within each bucket
        buckets = {}
        bucket_order = []
        for it in tier:
            bkey = str(it.get("creator") or it.get("run_id") or "default")
            if bkey not in buckets:
                buckets[bkey] = deque()
                bucket_order.append(bkey)
            buckets[bkey].append(it)

        active = deque(bucket_order)
        while active:
            bkey = active.popleft()
            q = buckets[bkey]
            if q:
                ordered.append(q.popleft())
            if q:
                active.append(bkey)

    return ordered


def _compact_plan_item(item):
    mp4 = resolve_item_mp4(item)
    thumb = resolve_item_thumb(item)
    thumb_meta = item.get("thumbnail") if isinstance(item.get("thumbnail"), dict) else {}
    file_size = None
    if mp4:
        try:
            file_size = os.path.getsize(mp4)
        except OSError:
            file_size = None
    return {
        "id": item.get("id"),
        "run_id": item.get("run_id"),
        "clip_n": item.get("clip_n"),
        "creator": item.get("creator") or "",
        "vod_id": item.get("vod_id") or "",
        "vod_url": item.get("vod_url") or "",
        "vod_title": item.get("vod_title") or "",
        "vod_channel": item.get("vod_channel") or "",
        "title": item.get("title_note") or item.get("title") or item.get("id"),
        "file_exists": mp4 is not None,
        "file_size": file_size,
        "thumb_exists": thumb is not None,
        "thumb_mode": thumb_meta.get("mode"),
        "thumb_headline": thumb_meta.get("headline"),
        "thumb_updated_at": thumb_meta.get("updated_at"),
        "category_id": item.get("category_id"),
        "category_name": item.get("category_name"),
        "category_source": item.get("category_source"),
        "category_reason": item.get("category_reason"),
        "priority": int(item.get("priority") or 0),
        "status": item.get("status") or "pending",
        "attempts": int(item.get("attempts") or 0),
        "last_error": item.get("last_error"),
    }


def plan_upload_batches(queue_data, yt_cfg, now_utc=None, connected=None):
    """Build multi-day batch forecast, quota status, counts, and clear user instruction."""
    quota = daily_quota_status(queue_data, yt_cfg, now_utc=now_utc)
    order_mode = yt_cfg.get("queue_order") or "round_robin"
    paused = bool(queue_data.get("paused", False))
    all_items = queue_data.get("items") or []

    counts = {
        "pending": sum(1 for x in all_items if x.get("status") == "pending"),
        "uploaded": sum(1 for x in all_items if x.get("status") == "uploaded"),
        "failed": sum(1 for x in all_items if x.get("status") == "failed"),
        "skipped": sum(1 for x in all_items if x.get("status") == "skipped"),
        "total": len(all_items),
    }

    ordered = order_pending_items(all_items, mode=order_mode)
    plan = []
    if ordered:
        today_date = dt.date.fromisoformat(quota["pt_date"])
        limit = quota["daily_limit"]
        rem = quota["remaining_today"]
        max_per_run = max(1, int(yt_cfg.get("max_uploads_per_run") or limit))

        idx = 0
        day_offset = 0 if rem > 0 else 1
        day_remaining = rem if rem > 0 else limit
        batch_num = 1
        while idx < len(ordered):
            if day_remaining <= 0:
                day_offset += 1
                day_remaining = limit
            slot_cap = min(day_remaining, max_per_run)
            chunk = ordered[idx: idx + slot_cap]
            idx += len(chunk)
            day_remaining -= len(chunk)
            target_date = today_date + dt.timedelta(days=day_offset)
            if day_offset == 0:
                label = f"Batch {batch_num} — Today ({target_date.isoformat()} PT)"
            elif day_offset == 1:
                label = f"Batch {batch_num} — Tomorrow ({target_date.isoformat()} PT)"
            else:
                label = f"Batch {batch_num} — In {day_offset} days ({target_date.isoformat()} PT)"
            plan.append({
                "batch_number": batch_num,
                "pt_date": target_date.isoformat(),
                "label": label,
                "can_run_now": (day_offset == 0 and not paused and rem > 0),
                "count": len(chunk),
                "items": [_compact_plan_item(x) for x in chunk],
            })
            batch_num += 1

    # Human-readable instruction telling the user exact state and next action
    if connected is False:
        instruction = (
            f"{counts['pending']} clip(s) queued. Connect your YouTube account in the GUI (or run `yt_auth`) "
            "before draining batches."
        )
    elif counts["pending"] == 0:
        if counts["failed"] > 0:
            instruction = f"No pending clips, but {counts['failed']} clip(s) failed — inspect errors and click Retry Failed."
        else:
            instruction = (
                f"Queue is empty. {quota['remaining_today']}/{quota['daily_limit']} upload slots remaining today "
                f"(resets in {quota['human_until_reset']} at midnight PT)."
            )
    elif paused:
        instruction = (
            f"Queue is paused with {counts['pending']} pending clip(s) across {len(plan)} batch(es). "
            "Resume the queue when ready to upload."
        )
    elif quota["remaining_today"] > 0:
        b1 = plan[0]
        today_batches = [b for b in plan if b.get("pt_date") == quota["pt_date"]]
        future_batches = [b for b in plan if b.get("pt_date") != quota["pt_date"]]
        if len(plan) == 1:
            instruction = (
                f"Ready to upload Batch 1 ({b1['count']} clip(s)) now — {quota['remaining_today']}/{quota['daily_limit']} "
                "slots available today."
            )
        elif not future_batches:
            instruction = (
                f"Ready to upload Batch 1 ({b1['count']} clip(s)) now; {len(today_batches) - 1} more batch(es) "
                f"({counts['pending'] - b1['count']} clip(s)) can also be submitted today "
                f"({quota['remaining_today']}/{quota['daily_limit']} slots left today)."
            )
        else:
            instruction = (
                f"Ready to upload Batch 1 ({b1['count']} clip(s)) now ({len(today_batches)} batch(es) fit today); "
                f"{len(future_batches)} more batch(es) scheduled for future day(s) ({quota['daily_limit']}/day, resets at midnight PT)."
            )
    elif quota.get("quota_blocked_today"):
        err_snip = str(quota.get("quota_block_error") or "YouTube reported upload limit reached")[:160]
        instruction = (
            f"YouTube upload limit reached today ({err_snip}). "
            f"{counts['pending']} clip(s) remain in queue across {len(plan)} batch(es) — "
            f"retry after reset in {quota['human_until_reset']} (00:00 PT) or clear the quota block."
        )
    else:
        instruction = (
            f"Daily limit reached ({quota['used_today']}/{quota['daily_limit']} used today). "
            f"{counts['pending']} clip(s) are scheduled across {len(plan)} batch(es) starting in "
            f"{quota['human_until_reset']} (00:00 PT)."
        )

    recent_batches = list(reversed((queue_data.get("batches") or [])[-10:]))
    return {
        "quota": quota,
        "paused": paused,
        "order_mode": order_mode,
        "counts": counts,
        "plan": plan,
        "pending_items": [_compact_plan_item(x) for x in ordered],
        "instruction": instruction,
        "recent_batches": recent_batches,
    }


def _find_delivered_mp4(run_data, pick):
    """Locate delivered MP4 path for a pick if available."""
    delivered_to = run_data.get("delivered_to")
    title = pick.get("title")
    render_out = (pick.get("render") or {}).get("out")
    if not delivered_to or not os.path.isdir(delivered_to):
        return None
    if title:
        direct = os.path.join(delivered_to, f"{title}.mp4")
        if os.path.exists(direct):
            return direct
    target_names = set()
    if title:
        target_names.add(f"{title}.mp4")
    if render_out:
        target_names.add(os.path.basename(render_out))
    for root, _, files in os.walk(delivered_to):
        for name in target_names:
            if name in files:
                return os.path.join(root, name)
    return None


def enqueue_run_clips(work_root, run_data, yt_cfg, only=None, force=False):
    """Add eligible rendered/delivered clips from a run into the persistent upload queue."""
    queue_path = yt_cfg["queue_path"]
    q = load_queue(queue_path)
    run_id = run_data.get("run_id") or "unknown"
    creator = run_data.get("creator") or ""
    vod = run_data.get("vod") if isinstance(run_data.get("vod"), dict) else {}
    vod_channel = vod.get("channel") or ""
    topic_name = (
        (run_data.get("inferred_topic") or {}).get("name")
        or ((run_data.get("overrides") or {}).get("topic") or "")
    )
    picks = run_data.get("picks") if isinstance(run_data.get("picks"), list) else []

    by_id = {it["id"]: it for it in q["items"]}
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    added = 0
    updated = 0
    skipped_uploaded = 0

    sorted_picks = sorted(
        picks,
        key=lambda p: int(p["n"]) if str(p.get("n", "")).isdigit() else 0,
    )
    for p in sorted_picks:
        if not isinstance(p, dict) or not p.get("render") or (p.get("qa") or {}).get("spec_errors"):
            continue
        clip_n = str(p.get("n") or "").zfill(2)
        if only and clip_n not in only:
            continue

        delivered_mp4 = _find_delivered_mp4(run_data, p)
        render_out = (p.get("render") or {}).get("out")
        render_mp4 = render_out if (render_out and os.path.exists(render_out)) else None
        primary_path = delivered_mp4 or render_mp4
        if not primary_path:
            continue
        fallback_path = render_mp4 if (render_mp4 and render_mp4 != primary_path) else (
            delivered_mp4 if (delivered_mp4 and delivered_mp4 != primary_path) else None
        )

        # Locate matching thumbnail JPEG in delivered folder or work/out
        deliv_thumb = None
        if delivered_mp4:
            cand_dt = os.path.splitext(delivered_mp4)[0] + ".jpg"
            if os.path.isfile(cand_dt):
                deliv_thumb = cand_dt
        pick_thumb_out = (p.get("thumbnail") or {}).get("out") if isinstance(p.get("thumbnail"), dict) else None
        render_thumb = pick_thumb_out if (pick_thumb_out and os.path.isfile(pick_thumb_out)) else None
        if not render_thumb and render_mp4:
            cand_rt = os.path.splitext(render_mp4)[0] + ".jpg"
            if os.path.isfile(cand_rt):
                render_thumb = cand_rt
        thumb_primary = deliv_thumb or render_thumb
        thumb_fallback = render_thumb if (render_thumb and render_thumb != thumb_primary) else (
            deliv_thumb if (deliv_thumb and deliv_thumb != thumb_primary) else None
        )
        pick_thumb_meta = p.get("thumbnail") if isinstance(p.get("thumbnail"), dict) else None

        item_id = f"{run_id}:{clip_n}"
        existing = by_id.get(item_id)
        pick_yt = p.get("youtube") if isinstance(p.get("youtube"), dict) else None

        if not force:
            if pick_yt and pick_yt.get("video_id"):
                if existing and existing.get("status") != "uploaded":
                    existing["status"] = "uploaded"
                    existing["youtube"] = pick_yt
                    updated += 1
                skipped_uploaded += 1
                continue
            if existing and existing.get("status") == "uploaded":
                skipped_uploaded += 1
                continue

        meta_fields = {
            "run_id": run_id,
            "clip_n": clip_n,
            "creator": creator,
            "vod_id": vod.get("id") or "",
            "vod_url": vod.get("url") or "",
            "vod_title": vod.get("title") or "",
            "vod_channel": vod_channel,
            "topic": topic_name,
            "title": p.get("title") or f"Clip {clip_n}",
            "title_note": p.get("title_note"),
            "hook": p.get("hook") or "",
            "desc": p.get("desc") or "",
            "story": p.get("story") or "",
            "why": p.get("why") or "",
            "thumb_options": list(p.get("thumb_options") or []),
            "tags": list(p.get("tags") or []),
            "file_path": primary_path,
            "fallback_path": fallback_path,
        }
        pick_cat = str(p.get("category_id") or "").strip()
        if pick_cat.isdigit() and YT.is_valid_category_id(pick_cat):
            meta_fields["category_id"] = pick_cat
            meta_fields["category_name"] = YT.category_name(pick_cat)
            meta_fields["category_source"] = p.get("category_source") or "pick"
            if p.get("category_reason"):
                meta_fields["category_reason"] = p.get("category_reason")
        if thumb_primary:
            meta_fields["thumb_path"] = thumb_primary
            meta_fields["thumb_fallback_path"] = thumb_fallback
        if pick_thumb_meta:
            meta_fields["thumbnail"] = {
                k: v for k, v in pick_thumb_meta.items()
                if k in ("mode", "composition", "focal_x", "source", "selected_idx", "t", "headline", "text_position", "accent_color", "reason", "file_size", "updated_at")
            }

        if existing:
            existing.update(meta_fields)
            if force:
                for ck in ("category_id", "category_name", "category_source", "category_reason"):
                    if ck not in meta_fields:
                        existing.pop(ck, None)
            if force or existing.get("status") in ("failed", "skipped"):
                existing["status"] = "pending"
                existing["attempts"] = 0
                existing["last_error"] = None
                if force:
                    existing["youtube"] = None
            updated += 1
        else:
            item = {
                "id": item_id,
                **meta_fields,
                "status": "pending",
                "priority": 0,
                "enqueued_at": now_iso,
                "attempts": 0,
                "last_error": None,
                "uploaded_pt_date": None,
                "batch_id": None,
                "youtube": None,
            }
            q["items"].append(item)
            by_id[item_id] = item
            added += 1

    save_queue(queue_path, q)
    total_pending = sum(1 for it in q["items"] if it.get("status") == "pending")
    return {
        "added": added,
        "updated": updated,
        "skipped_uploaded": skipped_uploaded,
        "total_pending": total_pending,
    }


def sync_uploaded_back_to_run(work_root, item, yt_result):
    """Mirror a successful queue upload back onto work/<run_id>/run.json (best effort)."""
    run_id = item.get("run_id")
    if not run_id:
        return False
    run_path = os.path.join(work_root, "work", run_id, "run.json")
    if not os.path.exists(run_path):
        return False
    try:
        with open(run_path, "r", encoding="utf-8") as f:
            rj = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(rj, dict):
        return False

    picks = rj.get("picks")
    if not isinstance(picks, list):
        return False

    target_n = str(item.get("clip_n") or "").zfill(2)
    changed = False
    for p in picks:
        if isinstance(p, dict) and str(p.get("n") or "").zfill(2) == target_n:
            p["youtube"] = yt_result
            changed = True
            break
    if not changed:
        return False

    eligible_picks = [
        p for p in picks
        if isinstance(p, dict) and p.get("render") and not (p.get("qa") or {}).get("spec_errors")
    ]
    rj["uploaded"] = [
        p["youtube"] for p in eligible_picks if (p.get("youtube") or {}).get("video_id")
    ]
    if eligible_picks and all((p.get("youtube") or {}).get("video_id") for p in eligible_picks):
        rj.setdefault("stages", {})["upload"] = "done"

    tmp = f"{run_path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rj, f, indent=1)
    os.replace(tmp, run_path)
    return True


def sync_thumbnail_back_to_run(work_root, item, thumb_meta):
    """Mirror updated thumbnail metadata back onto work/<run_id>/run.json (best effort)."""
    run_id = item.get("run_id")
    if not run_id or not isinstance(thumb_meta, dict):
        return False
    run_path = os.path.join(work_root, "work", str(run_id), "run.json")
    if not os.path.exists(run_path):
        return False
    try:
        with open(run_path, "r", encoding="utf-8") as f:
            rj = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    picks = rj.get("picks") if isinstance(rj, dict) else None
    if not isinstance(picks, list):
        return False
    target_n = str(item.get("clip_n") or "").zfill(2)
    changed = False
    for p in picks:
        if isinstance(p, dict) and str(p.get("n") or "").zfill(2) == target_n:
            p["thumbnail"] = dict(thumb_meta)
            changed = True
            break
    if not changed:
        return False
    rj.setdefault("stages", {})["thumbnail"] = "done"
    tmp = f"{run_path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rj, f, indent=1)
    os.replace(tmp, run_path)
    return True


def _format_bytes(num_bytes):
    n = max(0, int(num_bytes or 0))
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"


def _is_strictly_inside(child_real, parent_real):
    if not child_real or not parent_real:
        return False
    try:
        return os.path.commonpath([child_real, parent_real]) == parent_real and child_real != parent_real
    except ValueError:
        return False


def _is_safe_managed_file(path, work_root, output_root=None, exts=(".mp4",)):
    if not path or not os.path.isfile(path) or not str(path).lower().endswith(exts):
        return False
    real_p = os.path.realpath(path)
    allowed = [
        os.path.realpath(os.path.join(work_root, "state", "queued_clips")),
        os.path.realpath(os.path.join(work_root, "work")),
    ]
    if output_root:
        allowed.append(os.path.realpath(os.path.expanduser(str(output_root))))
    return any(_is_strictly_inside(real_p, root) for root in allowed)


def is_safe_mp4_path(path, work_root, output_root=None):
    """Verify path is an existing .mp4 strictly inside app-managed directories."""
    return _is_safe_managed_file(path, work_root, output_root=output_root, exts=(".mp4",))


def is_safe_thumb_path(path, work_root, output_root=None):
    """Verify path is an existing thumbnail image strictly inside app-managed directories."""
    return _is_safe_managed_file(path, work_root, output_root=output_root, exts=(".jpg", ".jpeg", ".png"))


_is_safe_mp4_path = is_safe_mp4_path


def delete_item_files(item, work_root, output_root=None):
    """Safely delete local MP4 and thumbnail files associated with a queue item; return (files_deleted, bytes_freed)."""
    if not isinstance(item, dict) or not work_root:
        return 0, 0
    staging_root = os.path.realpath(os.path.join(work_root, "state", "queued_clips"))
    seen = set()
    files_deleted = 0
    bytes_freed = 0

    candidates = []
    for key in ("file_path", "fallback_path"):
        if item.get(key):
            candidates.append((item[key], is_safe_mp4_path))
            stem, _ = os.path.splitext(item[key])
            candidates.append((stem + ".jpg", is_safe_thumb_path))
    for key in ("thumb_path", "thumb_fallback_path"):
        if item.get(key):
            candidates.append((item[key], is_safe_thumb_path))

    for raw, validator in candidates:
        real_p = os.path.realpath(raw)
        if real_p in seen:
            continue
        seen.add(real_p)
        if not validator(raw, work_root, output_root=output_root):
            continue
        try:
            sz = os.path.getsize(real_p)
            os.remove(real_p)
            files_deleted += 1
            bytes_freed += sz
            parent = os.path.dirname(real_p)
            if _is_strictly_inside(parent, staging_root) and os.path.isdir(parent) and not os.listdir(parent):
                os.rmdir(parent)
        except OSError:
            pass

    if item.get("id"):
        cache_dir = TH.queue_item_cache_dir(work_root, item["id"])
        if os.path.isdir(cache_dir) and _is_strictly_inside(os.path.realpath(cache_dir), staging_root):
            bytes_freed += _dir_size_bytes(cache_dir)
            try:
                shutil.rmtree(cache_dir)
            except OSError:
                pass

    return files_deleted, bytes_freed


def _dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def cleanup_finished_run_work(work_root, run_id, queue_data):
    """Delete heavy intermediate work/<run_id>/ subdirs once no pending/failed items remain for that run."""
    if not work_root or not run_id:
        return 0, 0
    still_active = any(
        it.get("run_id") == run_id and it.get("status") in ("pending", "failed")
        for it in (queue_data.get("items") or [])
    )
    if still_active:
        return 0, 0

    run_dir = os.path.join(work_root, "work", str(run_id))
    dirs_removed = 0
    bytes_freed = 0
    if os.path.isdir(run_dir):
        for sub in ("sections", "clips", "frames", "qa", "thumbs", "out", "src"):
            sub_path = os.path.join(run_dir, sub)
            if os.path.isdir(sub_path):
                bytes_freed += _dir_size_bytes(sub_path)
                try:
                    shutil.rmtree(sub_path)
                    dirs_removed += 1
                except OSError:
                    pass

    staged_dir = os.path.join(work_root, "state", "queued_clips", str(run_id))
    if os.path.isdir(staged_dir):
        try:
            if not os.listdir(staged_dir):
                os.rmdir(staged_dir)
        except OSError:
            pass

    return dirs_removed, bytes_freed


def compute_storage_stats(queue_data, yt_cfg, work_root):
    """Summarize disk footprint of queued MP4s and heavy intermediate work directories."""
    seen_files = set()
    queued_files = 0
    queued_bytes = 0
    run_ids = set()
    for it in (queue_data.get("items") or []):
        if it.get("run_id"):
            run_ids.add(str(it["run_id"]))
        if it.get("status") not in ("pending", "failed"):
            continue
        p = resolve_item_mp4(it)
        if p:
            rp = os.path.realpath(p)
            if rp not in seen_files:
                seen_files.add(rp)
                try:
                    queued_bytes += os.path.getsize(rp)
                    queued_files += 1
                except OSError:
                    pass

    work_bytes = 0
    for rid in run_ids:
        run_dir = os.path.join(work_root, "work", rid)
        if os.path.isdir(run_dir):
            for sub in ("sections", "clips", "frames", "qa", "thumbs", "out", "src"):
                sp = os.path.join(run_dir, sub)
                if os.path.isdir(sp):
                    work_bytes += _dir_size_bytes(sp)

    total_bytes = queued_bytes + work_bytes
    return {
        "managed_storage": bool(yt_cfg.get("managed_storage", True)),
        "auto_cleanup_after_upload": bool(yt_cfg.get("auto_cleanup_after_upload", True)),
        "delete_files_on_remove": bool(yt_cfg.get("delete_files_on_remove", True)),
        "queued_files": queued_files,
        "queued_bytes": queued_bytes,
        "work_bytes": work_bytes,
        "total_bytes": total_bytes,
        "human_queued": _format_bytes(queued_bytes),
        "human_work": _format_bytes(work_bytes),
        "human_total": _format_bytes(total_bytes),
    }


def mutate_queue(
    queue_path,
    action,
    item_id=None,
    item_ids=None,
    batch_id=None,
    run_id=None,
    delete_files=False,
    work_root=None,
    output_root=None,
    cleanup_stats=None,
):
    """Apply an item-level or batch-level queue management action.

    Preserves daily_uploads_by_pt_date so deleting items or history never resets today's PT quota.
    """
    q = load_queue(queue_path)
    act = str(action or "").strip().lower()
    ids = [str(x) for x in (item_ids or []) if x]
    if not ids and item_id:
        ids = [str(item_id)]
    id_set = set(ids)
    removed_items = []

    if act == "pause":
        q["paused"] = True
    elif act == "resume":
        q["paused"] = False
    elif act == "clear_done":
        q["items"] = [it for it in q["items"] if it.get("status") not in ("uploaded", "skipped")]
    elif act == "clear_pending":
        removed_items = [it for it in q["items"] if it.get("status") in ("pending", "failed")]
        q["items"] = [it for it in q["items"] if it.get("status") not in ("pending", "failed")]
    elif act == "clear_history":
        q["batches"] = []
    elif act == "delete_history_batch":
        bid = str(batch_id or "").strip()
        if not bid:
            raise ValueError("batch_id is required for delete_history_batch")
        before = len(q["batches"])
        q["batches"] = [b for b in q["batches"] if str(b.get("batch_id") or "") != bid]
        if len(q["batches"]) == before:
            raise ValueError(f"Batch history record not found: {bid}")
    elif act == "delete_run":
        rid = str(run_id or "").strip()
        if not rid:
            raise ValueError("run_id is required for delete_run")
        removed_items = [
            it for it in q["items"]
            if it.get("run_id") == rid and it.get("status") in ("pending", "failed")
        ]
        if not removed_items:
            raise ValueError(f"No pending/failed queue items found for run: {rid}")
        rem_ids = {it["id"] for it in removed_items}
        q["items"] = [it for it in q["items"] if it.get("id") not in rem_ids]
    elif act in ("delete_batch", "remove_items"):
        if not id_set:
            raise ValueError("item_ids is required")
        removed_items = [it for it in q["items"] if it.get("id") in id_set]
        if not removed_items:
            raise ValueError("No matching queue items found to delete")
        q["items"] = [it for it in q["items"] if it.get("id") not in id_set]
    elif act in ("skip_batch", "skip_items"):
        if not id_set:
            raise ValueError("item_ids is required")
        matched = 0
        for it in q["items"]:
            if it.get("id") in id_set:
                it["status"] = "skipped"
                matched += 1
        if not matched:
            raise ValueError("No matching queue items found to skip")
    elif act == "prioritize_batch":
        if not id_set:
            raise ValueError("item_ids is required")
        max_prio = max((int(it.get("priority") or 0) for it in q["items"]), default=0)
        matched = 0
        for it in q["items"]:
            if it.get("id") in id_set:
                it["priority"] = max_prio + 1
                matched += 1
        if not matched:
            raise ValueError("No matching queue items found to prioritize")
    elif act == "retry":
        if not item_id or item_id == "all_failed":
            for it in q["items"]:
                if it.get("status") == "failed":
                    it["status"] = "pending"
                    it["attempts"] = 0
                    it["last_error"] = None
        else:
            hit = next((it for it in q["items"] if it.get("id") == item_id), None)
            if not hit:
                raise ValueError(f"Queue item not found: {item_id}")
            hit["status"] = "pending"
            hit["attempts"] = 0
            hit["last_error"] = None
    elif act == "remove":
        removed_items = [it for it in q["items"] if it.get("id") == item_id]
        if not removed_items:
            raise ValueError(f"Queue item not found: {item_id}")
        q["items"] = [it for it in q["items"] if it.get("id") != item_id]
    elif act == "skip":
        hit = next((it for it in q["items"] if it.get("id") == item_id), None)
        if not hit:
            raise ValueError(f"Queue item not found: {item_id}")
        hit["status"] = "skipped"
    elif act == "prioritize":
        hit = next((it for it in q["items"] if it.get("id") == item_id), None)
        if not hit:
            raise ValueError(f"Queue item not found: {item_id}")
        max_prio = max((int(it.get("priority") or 0) for it in q["items"]), default=0)
        hit["priority"] = max_prio + 1
    elif act == "clear_quota_block":
        q["quota_blocked_until_pt_date"] = None
        q["quota_block_reason"] = None
        q["quota_block_error"] = None
        q["api_quota_hint"] = None
    else:
        raise ValueError(f"Unsupported queue action: {action}")

    save_queue(queue_path, q)

    stats = {"files_deleted": 0, "bytes_freed": 0, "runs_cleaned": 0}
    if delete_files and work_root and removed_items:
        affected_runs = set()
        for it in removed_items:
            fd, bf = delete_item_files(it, work_root, output_root=output_root)
            stats["files_deleted"] += fd
            stats["bytes_freed"] += bf
            if it.get("run_id"):
                affected_runs.add(it["run_id"])
        for rid in affected_runs:
            dr, bf_w = cleanup_finished_run_work(work_root, rid, q)
            if dr > 0:
                stats["runs_cleaned"] += 1
            stats["bytes_freed"] += bf_w

    if isinstance(cleanup_stats, dict):
        cleanup_stats.update(stats)
    return q


def _enrich_item_for_category(work_root, item):
    """Return a shallow copy of item enriched with run.json metadata when available."""
    enriched = dict(item) if isinstance(item, dict) else {}
    run_id = enriched.get("run_id")
    if not work_root or not run_id:
        return enriched
    need_run = any(not enriched.get(k) for k in ("vod_channel", "topic", "hook", "story", "why"))
    if not need_run:
        return enriched
    run_path = os.path.join(work_root, "work", str(run_id), "run.json")
    if not os.path.isfile(run_path):
        return enriched
    try:
        with open(run_path, "r", encoding="utf-8") as f:
            rj = json.load(f)
    except (OSError, json.JSONDecodeError):
        return enriched
    if not isinstance(rj, dict):
        return enriched

    vod = rj.get("vod") if isinstance(rj.get("vod"), dict) else {}
    if not enriched.get("vod_channel") and vod.get("channel"):
        enriched["vod_channel"] = vod["channel"]
    if not enriched.get("vod_title") and vod.get("title"):
        enriched["vod_title"] = vod["title"]
    if not enriched.get("topic"):
        topic_name = (
            (rj.get("inferred_topic") or {}).get("name")
            or ((rj.get("overrides") or {}).get("topic") or "")
        )
        if topic_name:
            enriched["topic"] = topic_name

    target_n = str(enriched.get("clip_n") or "").zfill(2)
    for p in (rj.get("picks") or []):
        if isinstance(p, dict) and str(p.get("n") or "").zfill(2) == target_n:
            for k in ("hook", "story", "why", "desc"):
                if not enriched.get(k) and p.get(k):
                    enriched[k] = p[k]
            break
    return enriched


def _extract_category_frame(mp4_path, thumb_path=None):
    """Best-effort extract a ~360px JPEG frame for vision category classification."""
    try:
        import cv2
    except ImportError:
        return None, False

    img = None
    try:
        if thumb_path and os.path.isfile(thumb_path):
            img = cv2.imread(thumb_path)
        if img is None and mp4_path and os.path.isfile(mp4_path):
            cap = cv2.VideoCapture(mp4_path)
            try:
                if cap.isOpened():
                    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    if n_frames > 2:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames // 2)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    if ok and frame is not None:
                        img = frame
            finally:
                cap.release()
        if img is None or getattr(img, "size", 0) == 0:
            return None, False

        h, w = img.shape[:2]
        if w > 360 and w > 0:
            nh = max(1, int(round(h * (360.0 / w))))
            img = cv2.resize(img, (360, nh), interpolation=cv2.INTER_AREA)

        fd, tmp_path = tempfile.mkstemp(prefix="yt_cat_", suffix=".jpg")
        os.close(fd)
        if cv2.imwrite(tmp_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 85]):
            return tmp_path, True
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    except Exception:
        pass
    return None, False


def _get_category_llm_client(cfg, llm_state, log=None):
    """Lazily check and instantiate the local LLM client once per drain_queue call."""
    if llm_state is None:
        llm_state = {"checked": False, "client": None}
    if llm_state.get("checked"):
        return llm_state.get("client")
    llm_state["checked"] = True
    if llm_state.get("client") is not None:
        return llm_state["client"]

    llm_cfg = cfg.get("llm") if isinstance(cfg, dict) and isinstance(cfg.get("llm"), dict) else None
    if not llm_cfg or not llm_cfg.get("base_url") or not llm_cfg.get("model"):
        return None
    try:
        import llm as llmmod
        ok, msg, _ = llmmod.check_server(llm_cfg)
        if not ok:
            if log:
                log(f"    category classifier: LLM unavailable ({msg}); using heuristic fallback")
            return None
        llm_state["client"] = llmmod.LLM(llm_cfg, log=log or (lambda *a: None))
    except Exception as e:
        if log:
            log(f"    category classifier: LLM check failed ({e}); using heuristic fallback")
        llm_state["client"] = None
    return llm_state["client"]


def _resolve_item_category(
    it,
    cfg,
    yt_cfg,
    work_root,
    mp4_path=None,
    thumb_path=None,
    category_override=None,
    llm_client=None,
    llm_state=None,
    log=None,
):
    """Resolve (category_id, category_name, source, reason) for a queued clip."""
    raw_ov = str(category_override or "").strip()
    if raw_ov and raw_ov.lower() != "auto" and raw_ov.isdigit():
        return raw_ov, YT.category_name(raw_ov), "override", "Explicit category override"

    cfg_cat = str(yt_cfg.get("category_id") or "auto").strip()
    if raw_ov.lower() != "auto" and cfg_cat.lower() != "auto" and cfg_cat.isdigit():
        return cfg_cat, YT.category_name(cfg_cat), "config", "Configured fixed category"

    existing_id = str(it.get("category_id") or "").strip()
    existing_src = str(it.get("category_source") or "").strip().lower()
    if existing_id.isdigit() and YT.is_valid_category_id(existing_id) and existing_src in ("llm", "manual"):
        return (
            existing_id,
            it.get("category_name") or YT.category_name(existing_id),
            existing_src,
            it.get("category_reason") or "",
        )

    active_llm = llm_client
    if active_llm is None:
        active_llm = _get_category_llm_client(cfg, llm_state, log=log)

    enriched = _enrich_item_for_category(work_root, it)
    tmp_img = None
    created_tmp = False
    try:
        if active_llm is not None:
            tmp_img, created_tmp = _extract_category_frame(mp4_path, thumb_path=thumb_path)
        res = YT.classify_video_category(
            enriched,
            cfg=cfg,
            llm_client=active_llm,
            image_path=tmp_img,
            log=log,
        )
        return res["category_id"], res["category_name"], res["source"], res["reason"]
    finally:
        if created_tmp and tmp_img and os.path.exists(tmp_img):
            try:
                os.remove(tmp_img)
            except OSError:
                pass


def drain_queue(
    cfg,
    work_root,
    run_id_filter=None,
    only_filter=None,
    item_ids=None,
    max_count=None,
    privacy_override=None,
    category_override=None,
    schedule_hours_override=None,
    order_override=None,
    dry_run=False,
    ignore_paused=False,
    force_reupload=False,
    llm_client=None,
    log=print,
):
    """Upload the next available daily batch from the persistent queue within PT quota."""
    yt_cfg = YT.resolve_youtube_cfg(cfg, work_root)
    queue_path = yt_cfg["queue_path"]
    q = load_queue(queue_path)
    quota = daily_quota_status(q, yt_cfg)
    order_mode = order_override or yt_cfg.get("queue_order") or "round_robin"

    if q.get("paused") and not ignore_paused and not dry_run:
        plan = plan_upload_batches(q, yt_cfg)
        log(f"  upload queue is paused ({plan['counts']['pending']} pending). Resume to upload.")
        return {
            "ok": True,
            "paused": True,
            "quota_exhausted": False,
            "quota_hit": False,
            "batch": None,
            "uploaded_items": [],
            "failed_items": [],
            "uploaded_count": 0,
            "deferred_count": plan["counts"]["pending"],
            "quota": quota,
            "plan": plan,
        }

    ordered = order_pending_items(q["items"], mode=order_mode)
    if run_id_filter:
        ordered = [it for it in ordered if it.get("run_id") == run_id_filter]
    if only_filter:
        only_norm = {str(x).strip().zfill(2) for x in only_filter}
        ordered = [it for it in ordered if str(it.get("clip_n") or "").zfill(2) in only_norm]
    wanted_ids = [str(x).strip() for x in (item_ids or []) if str(x).strip()]
    if wanted_ids:
        wanted_set = set(wanted_ids)
        ordered = [it for it in ordered if str(it.get("id") or "") in wanted_set]

    if not ordered:
        plan = plan_upload_batches(q, yt_cfg)
        log("  no pending clips in upload queue.")
        return {
            "ok": True,
            "paused": bool(q.get("paused")),
            "quota_exhausted": False,
            "quota_hit": False,
            "batch": None,
            "uploaded_items": [],
            "failed_items": [],
            "uploaded_count": 0,
            "deferred_count": 0,
            "quota": quota,
            "plan": plan,
        }

    remaining = quota["remaining_today"]
    spacing_hours = (
        float(schedule_hours_override)
        if schedule_hours_override is not None
        else float(yt_cfg.get("schedule_spacing_hours") or 0)
    )
    llm_state = {"checked": llm_client is not None, "client": llm_client}

    if dry_run:
        preview_cap = remaining if remaining > 0 else quota["daily_limit"]
        if max_count is not None:
            preview_cap = min(preview_cap, max(1, int(max_count)))
        elif wanted_ids:
            preview_cap = min(preview_cap, len(ordered))
        else:
            preview_cap = min(preview_cap, max(1, int(yt_cfg.get("max_uploads_per_run") or preview_cap)))
        batch_items = ordered[:preview_cap]
        sched_times = YT.compute_schedule_times(
            len(batch_items), spacing_hours, delay_minutes=yt_cfg.get("schedule_delay_minutes", 30)
        )
        when_note = (
            f"today ({quota['pt_date']} PT)"
            if remaining > 0
            else f"next reset ({quota['human_until_reset']} until midnight PT)"
        )
        log(f"  queue dry-run: {len(batch_items)} clip(s) in next batch ({when_note}), {len(ordered)} matching pending:")
        for it, pub_at in zip(batch_items, sched_times):
            mp4 = resolve_item_mp4(it)
            mb = (os.path.getsize(mp4) / (1024 * 1024)) if mp4 else 0.0
            thumb_file = resolve_item_thumb(it)
            cat_id, cat_name, cat_src, _ = _resolve_item_category(
                it,
                cfg,
                yt_cfg,
                work_root,
                mp4_path=mp4,
                thumb_path=thumb_file,
                category_override=category_override,
                llm_client=llm_client,
                llm_state=llm_state,
                log=log,
            )
            vod_info = {"url": it["vod_url"]} if it.get("vod_url") else None
            body, notify_subs = YT.build_video_metadata(
                it,
                yt_cfg,
                vod_info=vod_info,
                publish_at=pub_at,
                privacy_override=privacy_override,
                category_override=cat_id,
            )
            snip, st = body["snippet"], body["status"]
            sched_str = f" publishAt={st['publishAt']}" if st.get("publishAt") else ""
            missing_note = "" if mp4 else " [FILE MISSING]"
            tmode = (it.get("thumbnail") or {}).get("mode") or "edited"
            thumb_note = f"thumb=yes ({tmode})" if thumb_file else "thumb=none"
            cat_label = f"{cat_id} ({cat_name}, {cat_src})" if cat_name else f"{cat_id} ({cat_src})"
            log(
                f"    [{it['id']}] ({mb:.1f} MB){missing_note} -> title={snip['title']!r} "
                f"privacy={st['privacyStatus']} category={cat_label}{sched_str} tags={len(snip.get('tags') or [])} notify={notify_subs} {thumb_note}"
            )
        plan = plan_upload_batches(q, yt_cfg)
        log(f"  next: {plan['instruction']}")
        return {
            "ok": True,
            "dry_run": True,
            "paused": bool(q.get("paused")),
            "quota_exhausted": remaining <= 0,
            "quota_hit": False,
            "batch": None,
            "uploaded_items": [],
            "failed_items": [],
            "uploaded_count": 0,
            "deferred_count": len(ordered),
            "quota": quota,
            "plan": plan,
        }

    if remaining <= 0:
        plan = plan_upload_batches(q, yt_cfg)
        log(
            f"  daily YouTube upload limit reached ({quota['used_today']}/{quota['daily_limit']} used on {quota['pt_date']} PT). "
            f"{len(ordered)} clip(s) remain queued — resets in {quota['human_until_reset']} (00:00 PT)."
        )
        return {
            "ok": True,
            "paused": bool(q.get("paused")),
            "quota_exhausted": True,
            "quota_hit": False,
            "batch": None,
            "uploaded_items": [],
            "failed_items": [],
            "uploaded_count": 0,
            "deferred_count": len(ordered),
            "quota": quota,
            "plan": plan,
        }

    if max_count is not None:
        cap = min(remaining, max(1, int(max_count)))
    elif wanted_ids:
        cap = min(remaining, len(ordered))
    else:
        cap = min(remaining, max(1, int(yt_cfg.get("max_uploads_per_run") or remaining)))
    batch_items = ordered[:cap]
    sched_times = YT.compute_schedule_times(
        len(batch_items), spacing_hours, delay_minutes=yt_cfg.get("schedule_delay_minutes", 30)
    )

    pt_d = quota["pt_date"]
    seq = sum(1 for b in (q.get("batches") or []) if b.get("pt_date") == pt_d) + 1
    batch_id = f"{pt_d}-b{seq:02d}"
    batch_rec = {
        "batch_id": batch_id,
        "pt_date": pt_d,
        "started_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ended_at": None,
        "planned_count": len(batch_items),
        "uploaded_count": 0,
        "failed_count": 0,
        "returned_count": 0,
        "quota_hit": False,
        "error": None,
        "items": [],
    }

    try:
        access_token, _ = YT.get_valid_access_token(yt_cfg["client_secrets_path"], yt_cfg["token_path"])
    except Exception as e:
        err_msg = str(e)
        for it in batch_items:
            it["status"] = "pending"
            it["attempts"] = int(it.get("attempts") or 0) + 1
            it["last_error"] = err_msg
            batch_rec["items"].append({"id": it["id"], "status": "returned", "error": err_msg})
        batch_rec["failed_count"] = len(batch_items)
        batch_rec["returned_count"] = len(batch_items)
        batch_rec["error"] = err_msg
        batch_rec["ended_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        q["batches"].append(batch_rec)
        if len(q["batches"]) > 100:
            q["batches"] = q["batches"][-100:]
        save_queue(queue_path, q)
        log(f"  batch {batch_id} FAILED before upload ({err_msg}) — returned all {len(batch_items)} clip(s) to queue.")
        plan = plan_upload_batches(q, yt_cfg)
        return {
            "ok": False,
            "error": err_msg,
            "paused": bool(q.get("paused")),
            "quota_exhausted": False,
            "quota_hit": False,
            "batch": batch_rec,
            "uploaded_items": [],
            "failed_items": list(batch_items),
            "returned_items": list(batch_items),
            "uploaded_count": 0,
            "failed_count": len(batch_items),
            "returned_count": len(batch_items),
            "deferred_count": plan["counts"]["pending"],
            "quota": plan["quota"],
            "plan": plan,
        }

    uploaded_items = []
    failed_items = []
    returned_items = []
    quota_hit = False
    batch_error = None
    total_cleanup = {"files_deleted": 0, "bytes_freed": 0, "runs_cleaned": 0}

    log(f"  draining batch {batch_id}: {len(batch_items)} clip(s) (order={order_mode}, {remaining}/{quota['daily_limit']} slots left today)")
    for idx_in_batch, (it, pub_at) in enumerate(zip(batch_items, sched_times)):
        mp4 = resolve_item_mp4(it)
        if not mp4:
            err_msg = "MP4 file not found on disk"
            it["attempts"] = int(it.get("attempts") or 0) + 1
            it["last_error"] = err_msg
            it["status"] = "pending"
            failed_items.append(it)
            returned_items.append(it)
            batch_rec["failed_count"] += 1
            batch_rec["returned_count"] += 1
            batch_rec["items"].append({"id": it["id"], "status": "returned", "error": err_msg})
            save_queue(queue_path, q)
            log(f"    [{it['id']}] FAILED: MP4 file not found ({it.get('file_path')}) — returned to queue.")
            continue

        thumb_file = resolve_item_thumb(it)
        cat_id, cat_name, cat_src, cat_reason = _resolve_item_category(
            it,
            cfg,
            yt_cfg,
            work_root,
            mp4_path=mp4,
            thumb_path=thumb_file,
            category_override=category_override,
            llm_client=llm_client,
            llm_state=llm_state,
            log=log,
        )
        it["category_id"] = cat_id
        it["category_name"] = cat_name
        it["category_source"] = cat_src
        it["category_reason"] = cat_reason

        vod_info = {"url": it["vod_url"]} if it.get("vod_url") else None
        body, notify_subs = YT.build_video_metadata(
            it,
            yt_cfg,
            vod_info=vod_info,
            publish_at=pub_at,
            privacy_override=privacy_override,
            category_override=cat_id,
        )
        mb = os.path.getsize(mp4) / (1024 * 1024)
        sched_note = f" (scheduled {pub_at})" if pub_at else ""
        cat_note = f"{cat_id}:{cat_name} [{cat_src}]" if cat_name else f"{cat_id} [{cat_src}]"
        log(f"    uploading [{it['id']}] ({mb:.1f} MB, {body['status']['privacyStatus']}, cat={cat_note}{sched_note}): {body['snippet']['title']!r}")

        try:
            res = YT.upload_video(access_token, mp4, body, notify_subscribers=notify_subs, log=log)
        except YT.YouTubeQuotaError as e:
            err_msg = str(e)
            quota_hit = True
            batch_error = err_msg
            q["quota_blocked_until_pt_date"] = pt_d
            q["quota_block_reason"] = getattr(e, "reason", "") or "quotaExceeded"
            q["quota_block_error"] = err_msg
            batch_rec["quota_hit"] = True
            batch_rec["error"] = err_msg
            for rem_idx, rem_it in enumerate(batch_items[idx_in_batch:]):
                rem_it["status"] = "pending"
                if rem_idx == 0:
                    rem_it["last_error"] = err_msg
                returned_items.append(rem_it)
                batch_rec["returned_count"] += 1
                batch_rec["items"].append({
                    "id": rem_it["id"],
                    "status": "returned",
                    "error": err_msg if rem_idx == 0 else "Deferred after quota/limit hit — returned to queue",
                })
            save_queue(queue_path, q)
            log(
                f"    QUOTA REACHED: {err_msg} — returned {len(batch_items) - idx_in_batch} "
                "un-uploaded clip(s) to queue until 00:00 PT."
            )
            break
        except YT.YouTubeAuthError as e:
            err_msg = str(e)
            batch_error = err_msg
            batch_rec["error"] = err_msg
            for rem_idx, rem_it in enumerate(batch_items[idx_in_batch:]):
                rem_it["status"] = "pending"
                if rem_idx == 0:
                    rem_it["attempts"] = int(rem_it.get("attempts") or 0) + 1
                    rem_it["last_error"] = err_msg
                    failed_items.append(rem_it)
                    batch_rec["failed_count"] += 1
                returned_items.append(rem_it)
                batch_rec["returned_count"] += 1
                batch_rec["items"].append({
                    "id": rem_it["id"],
                    "status": "returned",
                    "error": err_msg if rem_idx == 0 else "Batch stopped after auth error — returned to queue",
                })
            save_queue(queue_path, q)
            log(
                f"    AUTH ERROR: {err_msg} — stopped batch and returned "
                f"{len(batch_items) - idx_in_batch} un-uploaded clip(s) to queue."
            )
            break
        except (YT.YouTubeError, Exception) as e:
            err_msg = str(e)
            it["attempts"] = int(it.get("attempts") or 0) + 1
            it["last_error"] = err_msg
            it["status"] = "pending"
            failed_items.append(it)
            returned_items.append(it)
            batch_rec["failed_count"] += 1
            batch_rec["returned_count"] += 1
            batch_rec["items"].append({"id": it["id"], "status": "returned", "error": err_msg})
            save_queue(queue_path, q)
            log(f"    [{it['id']}] upload error (attempt {it['attempts']}, returned to queue): {err_msg}")
            continue

        quota_hint = res.pop("quota_hint", None)
        if isinstance(quota_hint, dict) and isinstance(quota_hint.get("remaining"), int) and not isinstance(quota_hint.get("remaining"), bool):
            q["api_quota_hint"] = {
                **quota_hint,
                "pt_date": pt_d,
                "observed_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }

        tcfg = TH.resolve_thumbnail_cfg(cfg)
        res.setdefault("category_id", cat_id)
        res.setdefault("category_name", cat_name or YT.category_name(cat_id))
        if tcfg.get("upload_to_youtube", True) and thumb_file:
            try:
                th_res = YT.upload_thumbnail(
                    access_token,
                    res["video_id"],
                    thumb_file,
                    wait_for_processing=True,
                    processing_wait_s=tcfg.get("processing_wait_s", 120),
                    processing_poll_s=tcfg.get("processing_poll_s", 6),
                    log=log,
                )
                if th_res.get("ok"):
                    res["thumbnail"] = {
                        "ok": True,
                        "uploaded_at": th_res.get("uploaded_at"),
                        "mode": (it.get("thumbnail") or {}).get("mode") or tcfg.get("mode"),
                    }
                    log(f"    thumbnail set for [{it['id']}]")
                else:
                    res["thumbnail"] = {"ok": False, "error": th_res.get("error") or "thumbnail upload skipped"}
                    log(f"    thumbnail upload skipped for [{it['id']}] (video still uploaded): {res['thumbnail']['error']}")
            except Exception as te:
                res["thumbnail"] = {"ok": False, "error": str(te)[:300]}
                log(f"    thumbnail upload failed for [{it['id']}] (video still uploaded): {res['thumbnail']['error']}")

        it["status"] = "uploaded"
        it["last_error"] = None
        it["uploaded_pt_date"] = pt_d
        it["batch_id"] = batch_id
        it["youtube"] = res
        q["daily_uploads_by_pt_date"][pt_d] = int(q["daily_uploads_by_pt_date"].get(pt_d) or 0) + 1
        uploaded_items.append(it)
        batch_rec["uploaded_count"] += 1
        batch_rec["items"].append({"id": it["id"], "status": "uploaded", "video_id": res["video_id"], "url": res["url"]})
        save_queue(queue_path, q)
        sync_uploaded_back_to_run(work_root, it, res)
        log(f"    uploaded [{it['id']}] -> {res['url']} (Studio: {res['studio_url']})")

        if yt_cfg.get("auto_cleanup_after_upload", True):
            fd, bf = delete_item_files(it, work_root, output_root=cfg.get("output_root"))
            dr, bf_w = cleanup_finished_run_work(work_root, it.get("run_id"), q)
            it["cleaned_up"] = True
            total_cleanup["files_deleted"] += fd
            total_cleanup["bytes_freed"] += bf + bf_w
            if dr > 0:
                total_cleanup["runs_cleaned"] += 1
            save_queue(queue_path, q)
            if (bf + bf_w) > 0:
                log(f"    auto-cleanup freed {_format_bytes(bf + bf_w)}")

    batch_ok = (len(failed_items) == 0 and not batch_error and not (quota_hit and len(uploaded_items) == 0))
    summary_err = batch_error or (failed_items[0].get("last_error") if failed_items else None)
    if not batch_ok and summary_err and not batch_rec.get("error"):
        batch_rec["error"] = summary_err

    batch_rec["ended_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    q["batches"].append(batch_rec)
    if len(q["batches"]) > 100:
        q["batches"] = q["batches"][-100:]
    save_queue(queue_path, q)

    plan = plan_upload_batches(q, yt_cfg)
    log(f"  {plan['instruction']}")
    return {
        "ok": batch_ok,
        "error": summary_err,
        "paused": bool(q.get("paused")),
        "quota_exhausted": False,
        "quota_hit": quota_hit,
        "batch": batch_rec,
        "uploaded_items": uploaded_items,
        "failed_items": failed_items,
        "returned_items": returned_items,
        "uploaded_count": len(uploaded_items),
        "failed_count": len(failed_items),
        "returned_count": len(returned_items),
        "deferred_count": plan["counts"]["pending"],
        "cleanup": total_cleanup,
        "quota": plan["quota"],
        "plan": plan,
    }
