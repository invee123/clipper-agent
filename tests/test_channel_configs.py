#!/usr/bin/env python3
"""Tests for multi-channel configs, GUI profile switching, and multiselect bulk upload."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(REPO_ROOT, "bin")
if BIN not in sys.path:
    sys.path.insert(0, BIN)

import gui  # noqa: E402
import youtube_queue as YQ  # noqa: E402
import youtube_upload as YT  # noqa: E402


class TestChannelConfigs(unittest.TestCase):
    def test_cars_and_gaming_configs_parse_and_isolate_youtube_state(self):
        cars_path = os.path.join(REPO_ROOT, "config.cars.json")
        gaming_path = os.path.join(REPO_ROOT, "config.gaming.json")
        self.assertTrue(os.path.exists(cars_path))
        self.assertTrue(os.path.exists(gaming_path))

        with open(cars_path, "r", encoding="utf-8") as f:
            cars_cfg = json.load(f)
        with open(gaming_path, "r", encoding="utf-8") as f:
            gaming_cfg = json.load(f)

        self.assertEqual(cars_cfg.get("channel_name"), "RedlineRidesTV")
        self.assertEqual(gaming_cfg.get("channel_name"), "HotMicGamingTV")
        self.assertEqual(cars_cfg.get("creators"), [])
        self.assertEqual(gaming_cfg.get("creators"), [])
        self.assertEqual(cars_cfg.get("min_vod_s"), 600)
        self.assertEqual(gaming_cfg.get("min_vod_s"), 3600)
        self.assertEqual(cars_cfg.get("clip_max_s"), 60)
        self.assertEqual(gaming_cfg.get("clip_max_s"), 120)

        yt_cars = YT.resolve_youtube_cfg(cars_cfg, REPO_ROOT)
        yt_gaming = YT.resolve_youtube_cfg(gaming_cfg, REPO_ROOT)
        self.assertFalse(yt_cars["enabled"])
        self.assertFalse(yt_cars["auto_drain_on_all"])
        self.assertTrue(yt_cars["auto_enqueue"])
        self.assertFalse(yt_gaming["enabled"])
        self.assertFalse(yt_gaming["auto_drain_on_all"])
        self.assertTrue(yt_gaming["auto_enqueue"])

        self.assertEqual(yt_cars["category_id"], "2")
        self.assertEqual(yt_gaming["category_id"], "20")
        self.assertEqual(os.path.basename(yt_cars["token_path"]), "youtube_token_cars.json")
        self.assertEqual(os.path.basename(yt_cars["queue_path"]), "upload_queue_cars.json")
        self.assertEqual(os.path.basename(yt_gaming["token_path"]), "youtube_token_gaming.json")
        self.assertEqual(os.path.basename(yt_gaming["queue_path"]), "upload_queue_gaming.json")
        self.assertNotEqual(yt_cars["token_path"], yt_gaming["token_path"])
        self.assertNotEqual(yt_cars["queue_path"], yt_gaming["queue_path"])

    def test_gui_load_meta_and_profile_discovery(self):
        cars_meta = gui.load_meta("config.cars.json")
        gaming_meta = gui.load_meta("config.gaming.json")

        self.assertIsNone(cars_meta["config_error"])
        self.assertIsNone(gaming_meta["config_error"])
        self.assertEqual(cars_meta["creators"], [])
        self.assertEqual(gaming_meta["creators"], [])
        self.assertEqual(cars_meta["defaults"]["channel_name"], "RedlineRidesTV")
        self.assertEqual(gaming_meta["defaults"]["channel_name"], "HotMicGamingTV")

        profile_files = [p["file"] for p in cars_meta["config_profiles"]]
        self.assertNotIn("config.json", profile_files)
        self.assertEqual(profile_files, ["config.cars.json", "config.gaming.json"])
        for p in cars_meta["config_profiles"]:
            self.assertFalse(p["label"].startswith("Default ("))
        for fn in profile_files:
            self.assertNotIn(".bak", fn)

        default_meta = gui.load_meta("")
        self.assertIsNone(default_meta["config_error"])
        self.assertTrue(default_meta["defaults"]["loaded_config_path"].endswith("config.cars.json"))
        self.assertEqual(default_meta["defaults"]["channel_name"], "RedlineRidesTV")

    def test_drain_queue_item_ids_multiselect_and_skip_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "youtube": {
                    "enabled": False,
                    "client_secrets_path": "state/cs.json",
                    "token_path": "state/tok.json",
                    "queue_path": "state/queue.json",
                    "category_id": "20",
                    "max_uploads_per_run": 1,
                    "daily_upload_limit": 100,
                    "auto_cleanup_after_upload": False,
                },
                "thumbnail": {"upload_to_youtube": False},
            }
            yt_cfg = YT.resolve_youtube_cfg(cfg, tmp)
            items = []
            for idx, (rid, cn) in enumerate([
                ("run1", "01"),
                ("run1", "02"),
                ("run2", "01"),
                ("run2", "02"),
            ]):
                mp4 = os.path.join(tmp, "state", "queued_clips", rid, f"clip_{cn}.mp4")
                os.makedirs(os.path.dirname(mp4), exist_ok=True)
                with open(mp4, "wb") as f:
                    f.write(b"MP4DATA" * 8)
                items.append({
                    "id": f"{rid}:{cn}",
                    "run_id": rid,
                    "clip_n": cn,
                    "creator": "custom",
                    "vod_id": f"vid{idx}",
                    "vod_url": f"https://www.youtube.com/watch?v=vid{idx}",
                    "vod_title": f"VOD {idx}",
                    "title": f"Clip {rid} {cn}",
                    "desc": "desc",
                    "tags": ["#shorts"],
                    "file_path": mp4,
                    "fallback_path": None,
                    "status": "pending",
                    "priority": 0,
                    "enqueued_at": f"2026-12-03T10:0{idx}:00Z",
                    "attempts": 0,
                    "last_error": None,
                    "uploaded_pt_date": None,
                    "batch_id": None,
                    "youtube": None,
                })
            YQ.save_queue(yt_cfg["queue_path"], {
                "version": 1,
                "paused": False,
                "quota_blocked_until_pt_date": None,
                "quota_block_reason": None,
                "quota_block_error": None,
                "api_quota_hint": None,
                "daily_uploads_by_pt_date": {},
                "items": items,
                "batches": [],
            })

            q_before = YQ.load_queue(yt_cfg["queue_path"])
            plan = YQ.plan_upload_batches(q_before, yt_cfg)
            self.assertEqual(len(plan["pending_items"]), 4)
            self.assertEqual(plan["pending_items"][0]["vod_id"], "vid0")
            self.assertEqual(plan["pending_items"][0]["vod_title"], "VOD 0")
            self.assertEqual(plan["pending_items"][0]["vod_url"], "https://www.youtube.com/watch?v=vid0")
            self.assertEqual(plan["pending_items"][0]["vod_channel"], "")

            uploaded_ids = []

            def fake_upload(token, mp4_path, body, notify_subscribers=True, log=None):
                vid = f"yt_{len(uploaded_ids) + 1}"
                uploaded_ids.append(os.path.basename(mp4_path))
                return {
                    "video_id": vid,
                    "url": f"https://youtube.com/shorts/{vid}",
                    "studio_url": f"https://studio.youtube.com/video/{vid}/edit",
                }

            with mock.patch("youtube_upload.get_valid_access_token", return_value=("tok", {})), \
                 mock.patch("youtube_upload.upload_video", side_effect=fake_upload):
                res = YQ.drain_queue(cfg, tmp, item_ids=["run1:02", "run2:01"], log=lambda *a: None)

            self.assertTrue(res["ok"])
            self.assertEqual(res["uploaded_count"], 2)
            self.assertEqual([it["id"] for it in res["uploaded_items"]], ["run1:02", "run2:01"])

            q_after = YQ.load_queue(yt_cfg["queue_path"])
            by_id = {it["id"]: it["status"] for it in q_after["items"]}
            self.assertEqual(by_id["run1:01"], "pending")
            self.assertEqual(by_id["run1:02"], "uploaded")
            self.assertEqual(by_id["run2:01"], "uploaded")
            self.assertEqual(by_id["run2:02"], "pending")

            q_skipped = YQ.mutate_queue(yt_cfg["queue_path"], "skip_items", item_ids=["run1:01", "run2:02"])
            by_id_skip = {it["id"]: it["status"] for it in q_skipped["items"]}
            self.assertEqual(by_id_skip["run1:01"], "skipped")
            self.assertEqual(by_id_skip["run2:02"], "skipped")

    def test_gui_build_command_item_ids_and_multiselect_markup(self):
        argv, disp, _ = gui.build_command({
            "cmd": "upload_queue",
            "item_ids": ["run1:01", "run2:03", "run1:01"],
            "use_wrapper": False,
        })
        self.assertIn("--item-ids", argv)
        idx = argv.index("--item-ids")
        self.assertEqual(argv[idx + 1], "run1:01,run2:03")
        self.assertIn("--item-ids run1:01,run2:03", disp)

        with open(os.path.join(REPO_ROOT, "bin", "gui.html"), "r", encoding="utf-8") as f:
            html = f.read()
        for token in (
            "ytQueueSelectAll",
            "btnQueueUploadSelected",
            "btnQueueSkipSelected",
            "btnQueueDeleteSelected",
            "ytQueueList",
            "btnClipPreviewToggleSelect",
            "clipChannelSelect",
            "ytQueueChannelPill",
            "groupQueueItemsByVideo",
            "queue-group",
            "queue-group-cb",
            "channel_mismatch",
            "resetYouTubeLoadingUI",
        ):
            self.assertIn(token, html)

        argv_cfg, disp_cfg, _ = gui.build_command({
            "cmd": "all",
            "config": "config.cars.json",
            "use_wrapper": False,
        })
        self.assertIn("--config", argv_cfg)
        self.assertEqual(argv_cfg[argv_cfg.index("--config") + 1], "config.cars.json")
        self.assertIn("--config config.cars.json", disp_cfg)
        for old_token in (
            "Drain next batch now",
            "Skip batch",
            "Delete batch",
            "btnClipPreviewTop",
            "btnQueueDrainNow",
            "ytBatchPlan",
        ):
            self.assertNotIn(old_token, html)

    def test_oauth_prompt_selects_account_and_detects_channel_mismatch(self):
        import urllib.parse

        auth_url = YT.build_auth_url(
            {"client_id": "cid", "auth_uri": YT.GOOGLE_AUTH_URL},
            "http://127.0.0.1:8765/api/youtube/oauth/callback",
            "state123",
            "challenge123",
        )
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(auth_url).query)
        self.assertEqual(qs.get("prompt"), ["select_account consent"])

        with tempfile.TemporaryDirectory() as tmp:
            sec_path = os.path.join(tmp, "state", "cs.json")
            tok_path = os.path.join(tmp, "state", "tok.json")
            os.makedirs(os.path.dirname(sec_path), exist_ok=True)
            with open(sec_path, "w", encoding="utf-8") as f:
                json.dump({"installed": {"client_id": "cid", "client_secret": "csec"}}, f)
            with open(tok_path, "w", encoding="utf-8") as f:
                json.dump({
                    "access_token": "tok",
                    "refresh_token": "ref",
                    "expires_at": 9999999999,
                    "channel": {
                        "id": "UCCxUY0ekql8dHc3nzG3hdxQ",
                        "title": "RedlineRidesTV",
                        "custom_url": "@redlineridestv",
                    },
                }, f)

            cfg_gaming = {
                "channel_name": "HotMicGamingTV",
                "youtube": {
                    "client_secrets_path": sec_path,
                    "token_path": tok_path,
                    "privacy_status": "private",
                },
            }
            st_mismatch = YT.get_connection_status(cfg_gaming, tmp, verify_live=False)
            self.assertTrue(st_mismatch["connected"])
            self.assertTrue(st_mismatch["channel_mismatch"])
            self.assertEqual(st_mismatch["expected_channel_name"], "HotMicGamingTV")
            self.assertTrue(
                any("HotMicGamingTV" in w and "RedlineRidesTV" in w for w in st_mismatch["warnings"]),
                st_mismatch["warnings"],
            )

            cfg_cars = {
                "channel_name": "RedlineRidesTV",
                "youtube": {
                    "client_secrets_path": sec_path,
                    "token_path": tok_path,
                    "privacy_status": "private",
                },
            }
            st_match = YT.get_connection_status(cfg_cars, tmp, verify_live=False)
            self.assertTrue(st_match["connected"])
            self.assertFalse(st_match["channel_mismatch"])
            self.assertFalse(any("Channel mismatch" in w for w in st_match["warnings"]))


if __name__ == "__main__":
    unittest.main()
