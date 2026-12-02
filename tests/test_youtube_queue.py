#!/usr/bin/env python3
"""Tests for YouTube quota tracking, multi-batch same-day planning, and return-to-queue on failure."""
import datetime as dt
import os
import sys
import tempfile
import unittest
from unittest import mock

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
sys.path.insert(0, BIN)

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


if __name__ == "__main__":
    unittest.main()
