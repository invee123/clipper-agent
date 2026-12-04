#!/usr/bin/env python3
"""Tests for YouTube quota tracking, multi-batch same-day planning, and return-to-queue on failure."""
import datetime as dt
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(REPO_ROOT, "bin")
sys.path.insert(0, BIN)

import run_daily  # noqa: E402
import youtube_queue as YQ  # noqa: E402
import youtube_upload as YT  # noqa: E402


class _FakeResp:
    def __init__(self, status_code=200, headers=None, json_data=None, text=""):
        self.status_code = status_code
        self.headers = headers or {}
        self._json = json_data
        self.text = text

    def json(self):
        return self._json


class YouTubeQueueQuotaAndFailureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.queue_path = os.path.join(self.root, "state", "upload_queue.json")
        self.secrets_path = os.path.join(self.root, "state", "client_secret.json")
        self.token_path = os.path.join(self.root, "state", "token.json")
        self.output_root = os.path.join(self.root, "output")
        os.makedirs(os.path.dirname(self.queue_path), exist_ok=True)
        os.makedirs(self.output_root, exist_ok=True)
        self.cfg = {
            "work_root": self.root,
            "output_root": self.output_root,
            "youtube": {
                "enabled": True,
                "client_secrets_path": self.secrets_path,
                "token_path": self.token_path,
                "queue_path": self.queue_path,
                "auto_cleanup_after_upload": True,
            },
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _make_clip_file(self, name):
        path = os.path.join(self.root, "state", "queued_clips", "run1", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"MP4DATA" * 16)
        return path

    def _make_item(self, item_id, idx, file_path=None, creator="creatorA"):
        return {
            "id": item_id,
            "run_id": "run1",
            "clip_n": f"{idx:02d}",
            "creator": creator,
            "vod_id": "vid123",
            "vod_url": "https://www.youtube.com/watch?v=vid123",
            "vod_title": "Test VOD",
            "title": f"Clip {idx}",
            "title_note": None,
            "desc": "Desc",
            "tags": ["#shorts"],
            "file_path": file_path,
            "fallback_path": None,
            "status": "pending",
            "priority": 0,
            "enqueued_at": f"2026-12-02T10:{idx:02d}:00Z",
            "attempts": 0,
            "last_error": None,
            "uploaded_pt_date": None,
            "batch_id": None,
            "youtube": None,
        }

    def test_defaults_100_daily_and_6_per_run(self):
        yt_cfg = YT.resolve_youtube_cfg({}, self.root)
        self.assertEqual(YT.DEFAULT_DAILY_UPLOAD_LIMIT, 100)
        self.assertEqual(YT.DEFAULT_MAX_UPLOADS_PER_RUN, 6)
        self.assertEqual(yt_cfg["daily_upload_limit"], 100)
        self.assertEqual(yt_cfg["max_uploads_per_run"], 6)

    def test_plan_places_multiple_batches_today_and_rolls_over(self):
        now_utc = dt.datetime(2026, 12, 2, 18, 0, 0, tzinfo=dt.timezone.utc)
        pt_d = YQ.pt_date_str(now_utc)
        items = [self._make_item(f"run1:{i:02d}", i) for i in range(1, 16)]
        q = {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {pt_d: 6},
            "items": items,
            "batches": [],
        }

        # With default 100/day limit (94 remaining) and 6 per batch, all 3 batches fit Today.
        yt_cfg = YT.resolve_youtube_cfg(self.cfg, self.root)
        summary = YQ.plan_upload_batches(q, yt_cfg, now_utc=now_utc, connected=True)
        self.assertEqual(summary["quota"]["daily_limit"], 100)
        self.assertEqual(summary["quota"]["used_today"], 6)
        self.assertEqual(summary["quota"]["remaining_today"], 94)
        self.assertEqual(len(summary["plan"]), 3)
        self.assertTrue(all(b["pt_date"] == pt_d for b in summary["plan"]))
        self.assertTrue(summary["plan"][0]["can_run_now"])
        self.assertEqual([b["count"] for b in summary["plan"]], [6, 6, 3])
        self.assertIn("can also be submitted today", summary["instruction"])

        # With daily_upload_limit=14 and 6 already used (8 remaining today),
        # Batch 1 (6) and Batch 2 (2) fit Today, and Batch 3 (6) + Batch 4 (1) roll to Tomorrow.
        cfg_cap = {
            **self.cfg,
            "youtube": {**self.cfg["youtube"], "daily_upload_limit": 14, "max_uploads_per_run": 6},
        }
        yt_cfg_cap = YT.resolve_youtube_cfg(cfg_cap, self.root)
        summary_cap = YQ.plan_upload_batches(q, yt_cfg_cap, now_utc=now_utc, connected=True)
        tomorrow_d = (dt.date.fromisoformat(pt_d) + dt.timedelta(days=1)).isoformat()
        self.assertEqual(
            [(b["pt_date"], b["count"], b["can_run_now"]) for b in summary_cap["plan"]],
            [
                (pt_d, 6, True),
                (pt_d, 2, True),
                (tomorrow_d, 6, False),
                (tomorrow_d, 1, False),
            ],
        )
        self.assertIn("2 batch(es) fit today", summary_cap["instruction"])
        self.assertIn("2 more batch(es) scheduled for future day(s)", summary_cap["instruction"])

    def test_drain_returns_to_pending_after_repeated_youtube_errors(self):
        p1 = self._make_clip_file("c1.mp4")
        p2 = self._make_clip_file("c2.mp4")
        q = {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [
                self._make_item("run1:01", 1, file_path=p1),
                self._make_item("run1:02", 2, file_path=p2),
            ],
            "batches": [],
        }
        YQ.save_queue(self.queue_path, q)

        with mock.patch.object(YT, "get_valid_access_token", return_value=("tok", {})), \
             mock.patch.object(YT, "upload_video", side_effect=YT.YouTubeError("transient 500")):
            for attempt in range(1, 5):
                res = YQ.drain_queue(self.cfg, self.root, log=lambda *a: None)
                self.assertFalse(res["ok"])
                self.assertEqual(res["uploaded_count"], 0)
                self.assertEqual(res["failed_count"], 2)
                self.assertEqual(res["returned_count"], 2)

                loaded = YQ.load_queue(self.queue_path)
                for it in loaded["items"]:
                    self.assertEqual(it["status"], "pending")
                    self.assertEqual(it["attempts"], attempt)
                    self.assertIn("transient 500", it["last_error"])

        self.assertTrue(os.path.exists(p1))
        self.assertTrue(os.path.exists(p2))
        self.assertEqual(YQ.load_queue(self.queue_path)["daily_uploads_by_pt_date"], {})

    def test_drain_partial_batch_failure_and_missing_mp4_return_to_pending(self):
        p1 = self._make_clip_file("c1.mp4")
        p2 = self._make_clip_file("c2.mp4")
        missing_p3 = os.path.join(self.root, "state", "queued_clips", "run1", "missing.mp4")
        q = {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [
                self._make_item("run1:01", 1, file_path=p1),
                self._make_item("run1:02", 2, file_path=p2),
                self._make_item("run1:03", 3, file_path=missing_p3),
            ],
            "batches": [],
        }
        YQ.save_queue(self.queue_path, q)

        def fake_upload(access_token, mp4, body, notify_subscribers=True, log=None):
            if mp4 == p1:
                return {
                    "video_id": "vid_ok_1",
                    "url": "https://youtube.com/shorts/vid_ok_1",
                    "studio_url": "https://studio.youtube.com/video/vid_ok_1/edit",
                    "title": body["snippet"]["title"],
                    "privacy_status": "private",
                    "publish_at": None,
                    "uploaded_at": "2026-12-02T18:00:00Z",
                }
            raise YT.YouTubeError("upload chunk rejected")

        with mock.patch.object(YT, "get_valid_access_token", return_value=("tok", {})), \
             mock.patch.object(YT, "upload_video", side_effect=fake_upload):
            res = YQ.drain_queue(self.cfg, self.root, log=lambda *a: None)

        self.assertFalse(res["ok"])
        self.assertEqual(res["uploaded_count"], 1)
        self.assertEqual(res["failed_count"], 2)
        self.assertEqual(res["returned_count"], 2)
        self.assertFalse(os.path.exists(p1))  # uploaded & auto-cleaned
        self.assertTrue(os.path.exists(p2))   # failed & preserved

        loaded = YQ.load_queue(self.queue_path)
        by_id = {it["id"]: it for it in loaded["items"]}
        self.assertEqual(by_id["run1:01"]["status"], "uploaded")
        self.assertEqual(by_id["run1:02"]["status"], "pending")
        self.assertIn("upload chunk rejected", by_id["run1:02"]["last_error"])
        self.assertEqual(by_id["run1:03"]["status"], "pending")
        self.assertIn("MP4 file not found", by_id["run1:03"]["last_error"])

    def test_drain_auth_errors_return_all_remaining_clips_to_pending(self):
        p1 = self._make_clip_file("c1.mp4")
        p2 = self._make_clip_file("c2.mp4")
        q = {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [
                self._make_item("run1:01", 1, file_path=p1),
                self._make_item("run1:02", 2, file_path=p2),
            ],
            "batches": [],
        }
        YQ.save_queue(self.queue_path, q)

        # Pre-flight token refresh failure returns whole batch
        with mock.patch.object(YT, "get_valid_access_token", side_effect=YT.YouTubeAuthError("token expired")):
            res_pre = YQ.drain_queue(self.cfg, self.root, log=lambda *a: None)
        self.assertFalse(res_pre["ok"])
        self.assertIn("token expired", res_pre["error"])
        self.assertEqual(res_pre["returned_count"], 2)
        self.assertEqual(res_pre["failed_count"], 2)
        loaded = YQ.load_queue(self.queue_path)
        self.assertTrue(all(it["status"] == "pending" for it in loaded["items"]))
        self.assertEqual(loaded["batches"][-1]["returned_count"], 2)

        # Mid-batch YouTubeAuthError stops batch and returns remaining clips
        with mock.patch.object(YT, "get_valid_access_token", return_value=("tok", {})), \
             mock.patch.object(YT, "upload_video", side_effect=YT.YouTubeAuthError("unauthorized 401")):
            res_mid = YQ.drain_queue(self.cfg, self.root, log=lambda *a: None)
        self.assertFalse(res_mid["ok"])
        self.assertIn("unauthorized 401", res_mid["error"])
        self.assertEqual(res_mid["returned_count"], 2)
        self.assertEqual(res_mid["failed_count"], 1)
        loaded2 = YQ.load_queue(self.queue_path)
        self.assertTrue(all(it["status"] == "pending" for it in loaded2["items"]))
        self.assertEqual(loaded2["batches"][-1]["returned_count"], 2)

    def test_drain_quota_error_returns_items_and_clear_quota_block_resets(self):
        p1 = self._make_clip_file("c1.mp4")
        p2 = self._make_clip_file("c2.mp4")
        q = {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [
                self._make_item("run1:01", 1, file_path=p1),
                self._make_item("run1:02", 2, file_path=p2),
            ],
            "batches": [],
        }
        YQ.save_queue(self.queue_path, q)

        with mock.patch.object(YT, "get_valid_access_token", return_value=("tok", {})), \
             mock.patch.object(
                 YT,
                 "upload_video",
                 side_effect=YT.YouTubeQuotaError("The user has exceeded the number of videos they may upload.", reason="uploadLimitExceeded"),
             ):
            res = YQ.drain_queue(self.cfg, self.root, log=lambda *a: None)

        self.assertFalse(res["ok"])
        self.assertTrue(res["quota_hit"])
        self.assertEqual(res["returned_count"], 2)
        self.assertEqual(res["quota"]["remaining_today"], 0)
        self.assertTrue(res["quota"]["quota_blocked_today"])
        self.assertEqual(res["quota"]["quota_block_reason"], "uploadLimitExceeded")
        self.assertEqual(res["quota"]["quota_source"], "youtube_limit_error")

        loaded = YQ.load_queue(self.queue_path)
        self.assertTrue(all(it["status"] == "pending" for it in loaded["items"]))
        self.assertIsNotNone(loaded["quota_blocked_until_pt_date"])
        self.assertIn("exceeded", loaded["quota_block_error"])

        cleared = YQ.mutate_queue(self.queue_path, "clear_quota_block")
        self.assertIsNone(cleared["quota_blocked_until_pt_date"])
        self.assertIsNone(cleared["quota_block_reason"])
        self.assertIsNone(cleared["quota_block_error"])
        self.assertIsNone(cleared["api_quota_hint"])
        yt_cfg = YT.resolve_youtube_cfg(self.cfg, self.root)
        st_after = YQ.daily_quota_status(cleared, yt_cfg)
        self.assertFalse(st_after["quota_blocked_today"])
        self.assertEqual(st_after["remaining_today"], 100)

    def test_extract_quota_headers_and_api_quota_hint_sync(self):
        self.assertIsNone(YT.extract_quota_headers(_FakeResp(headers={"Content-Type": "application/json"})))
        hint = YT.extract_quota_headers(_FakeResp(headers={"X-RateLimit-Limit": "100", "X-RateLimit-Remaining": "42"}))
        self.assertEqual(hint, {"remaining": 42, "limit": 100})

        p1 = self._make_clip_file("c1.mp4")
        q = {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [self._make_item("run1:01", 1, file_path=p1)],
            "batches": [],
        }
        YQ.save_queue(self.queue_path, q)

        init_resp = _FakeResp(
            status_code=200,
            headers={"Location": "https://upload.example/session"},
        )
        final_resp = _FakeResp(
            status_code=200,
            headers={"X-RateLimit-Limit": "50", "X-RateLimit-Remaining": "49"},
            json_data={
                "id": "yt_hdr_1",
                "snippet": {"title": "Clip 1"},
                "status": {"privacyStatus": "private"},
            },
        )
        with mock.patch.object(YT, "get_valid_access_token", return_value=("tok", {})), \
             mock.patch.object(YT.requests, "post", return_value=init_resp), \
             mock.patch.object(YT.requests, "put", return_value=final_resp):
            res = YQ.drain_queue(self.cfg, self.root, log=lambda *a: None)

        self.assertTrue(res["ok"])
        self.assertEqual(res["uploaded_count"], 1)
        self.assertEqual(res["quota"]["daily_limit"], 50)
        self.assertEqual(res["quota"]["remaining_today"], 49)
        self.assertEqual(res["quota"]["quota_source"], "youtube_api")
        # Ensure internal quota_hint was stripped from stored item metadata
        loaded = YQ.load_queue(self.queue_path)
        self.assertNotIn("quota_hint", loaded["items"][0]["youtube"])


class _FakeLLM:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.calls = []

    def chat_json(self, task, system, user_parts, validate, schema=None, mock_fn=None, max_tokens=None, reasoning_effort=None):
        self.calls.append({"task": task, "user_parts": user_parts, "schema": schema})
        if self.error is not None:
            raise self.error
        return validate(self.reply)


class AutoUploadAndCategoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.queue_path = os.path.join(self.root, "state", "upload_queue.json")
        self.secrets_path = os.path.join(self.root, "state", "client_secret.json")
        self.token_path = os.path.join(self.root, "state", "token.json")
        self.output_root = os.path.join(self.root, "output")
        os.makedirs(os.path.dirname(self.queue_path), exist_ok=True)
        os.makedirs(self.output_root, exist_ok=True)
        self.cfg = {
            "work_root": self.root,
            "output_root": self.output_root,
            "youtube": {
                "client_secrets_path": self.secrets_path,
                "token_path": self.token_path,
                "queue_path": self.queue_path,
                "auto_cleanup_after_upload": True,
            },
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _make_clip_file(self, name):
        path = os.path.join(self.root, "state", "queued_clips", "run1", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"MP4DATA" * 16)
        return path

    def test_defaults_enable_private_autoupload_and_auto_category(self):
        yt_cfg = YT.resolve_youtube_cfg({}, self.root)
        self.assertTrue(yt_cfg["enabled"])
        self.assertEqual(yt_cfg["privacy_status"], "private")
        self.assertEqual(yt_cfg["category_id"], "auto")

        for fn in ("config.cars.json", "config.gaming.json"):
            cfg_path = os.path.join(REPO_ROOT, fn)
            self.assertTrue(os.path.exists(cfg_path), f"missing {cfg_path}")
            with open(cfg_path, "r", encoding="utf-8") as f:
                repo_cfg = json.load(f)
            self.assertEqual(repo_cfg["youtube"]["privacy_status"], "private")

    def test_heuristic_video_category_domains_and_default(self):
        car = YT.heuristic_video_category({
            "title": "WhistlinDiesel Found $3M in the Trunk",
            "vod_title": "Koenigsegg Regera Durability Test #1",
            "tags": ["#shorts", "#Hypercar", "#Koenigsegg"],
        })
        self.assertEqual(car["category_id"], "2")
        self.assertEqual(car["category_name"], "Autos & Vehicles")
        self.assertEqual(car["source"], "heuristic")

        game = YT.heuristic_video_category({
            "title": "Insane Clutch in Ranked Valorant",
            "tags": ["#shorts", "#gaming", "#valorant"],
        })
        self.assertEqual(game["category_id"], "20")

        sport = YT.heuristic_video_category({
            "title": "Last Second NBA Game Winner Dunk",
            "tags": ["#shorts", "#nba", "#basketball"],
        })
        self.assertEqual(sport["category_id"], "17")

        tech = YT.heuristic_video_category({
            "title": "Testing a New AI Coding Robot",
            "tags": ["#shorts", "#technology", "#robotics"],
        })
        self.assertEqual(tech["category_id"], "28")

        generic = YT.heuristic_video_category({
            "title": "He Actually Said That Live",
            "desc": "Nobody expected that reaction.",
            "creator": "kai",
            "tags": ["#shorts"],
        })
        self.assertEqual(generic["category_id"], "24")
        self.assertEqual(generic["category_name"], "Entertainment")

    def test_classify_video_category_llm_vision_and_fallback(self):
        img_path = os.path.join(self.root, "frame.jpg")
        with open(img_path, "wb") as f:
            f.write(b"\xff\xd8\xff\xd9")

        fake_llm = _FakeLLM(reply={"category_id": "2", "reason": "Shows a supercar durability test"})
        res = YT.classify_video_category(
            {"title": "Supercar Doors Trapped Him", "desc": "Testing a hypercar"},
            llm_client=fake_llm,
            image_path=img_path,
        )
        self.assertEqual(res["category_id"], "2")
        self.assertEqual(res["category_name"], "Autos & Vehicles")
        self.assertEqual(res["source"], "llm")
        self.assertEqual(res["reason"], "Shows a supercar durability test")
        self.assertEqual(len(fake_llm.calls), 1)
        parts = fake_llm.calls[0]["user_parts"]
        self.assertIsInstance(parts, list)
        self.assertEqual(parts[1]["type"], "image_url")

        # Text-only call without image_path
        fake_llm_text = _FakeLLM(reply={"category_id": 17, "reason": "NBA highlights"})
        res_text = YT.classify_video_category({"title": "Buzzer Beater"}, llm_client=fake_llm_text)
        self.assertEqual(res_text["category_id"], "17")
        self.assertEqual(res_text["category_name"], "Sports")
        self.assertIsInstance(fake_llm_text.calls[0]["user_parts"], str)

        # Error falls back cleanly to heuristic without raising
        failing_llm = _FakeLLM(error=RuntimeError("llm down"))
        res_fb = YT.classify_video_category(
            {"title": "Minecraft Speedrun Record", "tags": ["#minecraft"]},
            llm_client=failing_llm,
            log=lambda *a: None,
        )
        self.assertEqual(res_fb["category_id"], "20")
        self.assertEqual(res_fb["source"], "heuristic")

    def test_build_video_metadata_category_precedence_and_private_default(self):
        yt_cfg = YT.resolve_youtube_cfg({}, self.root)
        pick = {
            "title": "Supercar Exhaust Caught Fire",
            "desc": "Hypercar durability test",
            "tags": ["#shorts", "#supercar"],
        }
        body, _ = YT.build_video_metadata(pick, yt_cfg)
        self.assertEqual(body["status"]["privacyStatus"], "private")
        self.assertNotEqual(body["snippet"]["categoryId"], "auto")
        self.assertEqual(body["snippet"]["categoryId"], "2")

        # pick.category_id overrides auto config
        body_pick, _ = YT.build_video_metadata({**pick, "category_id": "23"}, yt_cfg)
        self.assertEqual(body_pick["snippet"]["categoryId"], "23")

        # category_override takes highest precedence
        body_ov, _ = YT.build_video_metadata({**pick, "category_id": "23"}, yt_cfg, category_override="28")
        self.assertEqual(body_ov["snippet"]["categoryId"], "28")

        # fixed numeric config category_id is used when pick has no category_id and no override
        yt_fixed = YT.resolve_youtube_cfg({"youtube": {"category_id": "10"}}, self.root)
        body_fixed, _ = YT.build_video_metadata(pick, yt_fixed)
        self.assertEqual(body_fixed["snippet"]["categoryId"], "10")

    def test_drain_queue_auto_categorizes_private_upload_and_respects_dry_run(self):
        p1 = self._make_clip_file("c1.mp4")
        item = {
            "id": "run1:01",
            "run_id": "run1",
            "clip_n": "01",
            "creator": "other",
            "vod_id": "7THYN-y_Z7o",
            "vod_url": "https://www.youtube.com/watch?v=7THYN-y_Z7o",
            "vod_title": "Koenigsegg Regera Durability Test #1",
            "vod_channel": "WhistlinDiesel",
            "topic": "Koenigsegg Regera Durability Test",
            "title": "Doors Slammed Shut on a $3M Car",
            "title_note": None,
            "hook": "TRAPPED INSIDE",
            "desc": "The hypercar locked him inside.",
            "tags": ["#shorts", "#Koenigsegg"],
            "file_path": p1,
            "fallback_path": None,
            "status": "pending",
            "priority": 0,
            "enqueued_at": "2026-12-03T10:00:00Z",
            "attempts": 0,
            "last_error": None,
            "uploaded_pt_date": None,
            "batch_id": None,
            "youtube": None,
        }
        YQ.save_queue(self.queue_path, {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [item],
            "batches": [],
        })

        fake_llm = _FakeLLM(reply={"category_id": "2", "reason": "Automotive durability test"})

        # Dry-run classifies for preview without mutating queue file on disk
        dry_res = YQ.drain_queue(self.cfg, self.root, dry_run=True, llm_client=fake_llm, log=lambda *a: None)
        self.assertTrue(dry_res["ok"])
        self.assertTrue(dry_res["dry_run"])
        before_upload = YQ.load_queue(self.queue_path)
        self.assertIsNone(before_upload["items"][0].get("category_id"))

        captured = []

        def fake_upload(access_token, mp4, body, notify_subscribers=True, log=None):
            captured.append(body)
            return {
                "video_id": "vid_cat_2",
                "url": "https://youtube.com/shorts/vid_cat_2",
                "studio_url": "https://studio.youtube.com/video/vid_cat_2/edit",
                "title": body["snippet"]["title"],
                "privacy_status": body["status"]["privacyStatus"],
                "category_id": body["snippet"]["categoryId"],
                "category_name": YT.category_name(body["snippet"]["categoryId"]),
                "publish_at": None,
                "uploaded_at": "2026-12-03T12:00:00Z",
            }

        with mock.patch.object(YT, "get_valid_access_token", return_value=("tok", {})), \
             mock.patch.object(YT, "upload_video", side_effect=fake_upload):
            res = YQ.drain_queue(self.cfg, self.root, llm_client=fake_llm, log=lambda *a: None)

        self.assertTrue(res["ok"])
        self.assertEqual(res["uploaded_count"], 1)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["status"]["privacyStatus"], "private")
        self.assertEqual(captured[0]["snippet"]["categoryId"], "2")

        loaded = YQ.load_queue(self.queue_path)
        it = loaded["items"][0]
        self.assertEqual(it["status"], "uploaded")
        self.assertEqual(it["category_id"], "2")
        self.assertEqual(it["category_name"], "Autos & Vehicles")
        self.assertEqual(it["category_source"], "llm")
        self.assertEqual(it["youtube"]["category_id"], "2")
        self.assertEqual(it["youtube"]["privacy_status"], "private")

    def test_drain_queue_fixed_category_skips_llm(self):
        p1 = self._make_clip_file("c2.mp4")
        cfg_fixed = {
            **self.cfg,
            "youtube": {**self.cfg["youtube"], "category_id": "20"},
        }
        YQ.save_queue(self.queue_path, {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [{
                "id": "run1:02",
                "run_id": "run1",
                "clip_n": "02",
                "creator": "other",
                "title": "Supercar Test",
                "desc": "Hypercar clip",
                "tags": ["#shorts"],
                "file_path": p1,
                "status": "pending",
                "priority": 0,
                "enqueued_at": "2026-12-03T10:01:00Z",
            }],
            "batches": [],
        })

        fake_llm = _FakeLLM(reply={"category_id": "2", "reason": "Should not be called"})
        captured = []

        def fake_upload(access_token, mp4, body, notify_subscribers=True, log=None):
            captured.append(body)
            return {
                "video_id": "vid_fixed",
                "url": "https://youtube.com/shorts/vid_fixed",
                "studio_url": "https://studio.youtube.com/video/vid_fixed/edit",
                "title": body["snippet"]["title"],
                "privacy_status": body["status"]["privacyStatus"],
                "publish_at": None,
                "uploaded_at": "2026-12-03T12:05:00Z",
            }

        with mock.patch.object(YT, "get_valid_access_token", return_value=("tok", {})), \
             mock.patch.object(YT, "upload_video", side_effect=fake_upload):
            res = YQ.drain_queue(cfg_fixed, self.root, llm_client=fake_llm, log=lambda *a: None)

        self.assertTrue(res["ok"])
        self.assertEqual(len(fake_llm.calls), 0)
        self.assertEqual(captured[0]["snippet"]["categoryId"], "20")
        loaded = YQ.load_queue(self.queue_path)
        self.assertEqual(loaded["items"][0]["category_source"], "config")
        self.assertEqual(loaded["items"][0]["youtube"]["category_id"], "20")

    def test_cli_category_flag_and_gui_markup(self):
        args = run_daily.parse_cli(["upload_queue", "--category", "2"])
        self.assertEqual(args.category, "2")
        args_auto = run_daily.parse_cli(["all", "--category", "auto"])
        self.assertEqual(args_auto.category, "auto")

        gui_html_path = os.path.join(BIN, "gui.html")
        with open(gui_html_path, "r", encoding="utf-8") as f:
            html_txt = f.read()
        self.assertIn('id="f-yt-cfg-enabled" checked', html_txt)
        self.assertIn('<option value="auto">auto — Auto (AI per video)</option>', html_txt)


if __name__ == "__main__":
    unittest.main()
