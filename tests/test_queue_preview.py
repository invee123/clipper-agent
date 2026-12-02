#!/usr/bin/env python3
"""Tests for queued clip preview video endpoint, Range parsing, and UI markup."""
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.parse

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
sys.path.insert(0, BIN)

import gui  # noqa: E402
import youtube_queue as YQ  # noqa: E402


class ParseByteRangeTest(unittest.TestCase):
    def test_valid_ranges(self):
        self.assertIsNone(gui.parse_byte_range(None, 100))
        self.assertIsNone(gui.parse_byte_range("", 100))
        self.assertIsNone(gui.parse_byte_range("items=0-10", 100))
        self.assertIsNone(gui.parse_byte_range("bytes=0-10, 20-30", 100))
        self.assertEqual(gui.parse_byte_range("bytes=0-15", 100), (0, 15))
        self.assertEqual(gui.parse_byte_range("BYTES=16-", 100), (16, 99))
        self.assertEqual(gui.parse_byte_range("bytes=-10", 100), (90, 99))
        self.assertEqual(gui.parse_byte_range("bytes=-500", 100), (0, 99))
        self.assertEqual(gui.parse_byte_range("bytes=10-500", 100), (10, 99))

    def test_invalid_or_unsatisfiable_ranges(self):
        for bad in ("bytes=-", "bytes=abc-def", "bytes=-0", "bytes=100-", "bytes=200-300", "bytes=20-10"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    gui.parse_byte_range(bad, 100)
        with self.assertRaises(ValueError):
            gui.parse_byte_range("bytes=0-10", 0)


class QueueVideoEndpointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.output_root = os.path.join(self.root, "output")
        self.outside_dir = os.path.join(self.root, "outside")
        os.makedirs(self.output_root, exist_ok=True)
        os.makedirs(self.outside_dir, exist_ok=True)

        self.cfg_path = os.path.join(self.root, "config.json")
        self.queue_path = os.path.join(self.root, "state", "upload_queue.json")
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "work_root": self.root,
                    "output_root": self.output_root,
                    "youtube": {
                        "queue_path": self.queue_path,
                    },
                },
                f,
            )

        self.clip_bytes = b"0123456789ABCDEF" * 8  # 128 bytes
        self.staged_mp4 = os.path.join(self.root, "state", "queued_clips", "run1", "clip01.mp4")
        os.makedirs(os.path.dirname(self.staged_mp4), exist_ok=True)
        with open(self.staged_mp4, "wb") as f:
            f.write(self.clip_bytes)

        self.fallback_bytes = b"FALLBACK-MP4-DATA-" * 4  # 72 bytes
        self.fallback_mp4 = os.path.join(self.root, "work", "run2", "out", "clip02.mp4")
        os.makedirs(os.path.dirname(self.fallback_mp4), exist_ok=True)
        with open(self.fallback_mp4, "wb") as f:
            f.write(self.fallback_bytes)

        self.outside_mp4 = os.path.join(self.outside_dir, "secret.mp4")
        with open(self.outside_mp4, "wb") as f:
            f.write(b"OUTSIDE-DATA")

        q_data = {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [
                {
                    "id": "run1:01",
                    "run_id": "run1",
                    "clip_n": "01",
                    "creator": "creatorA",
                    "title": "Clip One",
                    "desc": "Clip one desc",
                    "tags": ["#shorts"],
                    "file_path": self.staged_mp4,
                    "fallback_path": None,
                    "status": "pending",
                    "priority": 0,
                    "enqueued_at": "2026-12-02T10:00:00Z",
                },
                {
                    "id": "run2:02",
                    "run_id": "run2",
                    "clip_n": "02",
                    "creator": "creatorB",
                    "title": "Clip Two Fallback",
                    "file_path": os.path.join(self.root, "state", "queued_clips", "run2", "missing.mp4"),
                    "fallback_path": self.fallback_mp4,
                    "status": "pending",
                    "priority": 0,
                    "enqueued_at": "2026-12-02T10:01:00Z",
                },
                {
                    "id": "run3:03",
                    "run_id": "run3",
                    "clip_n": "03",
                    "creator": "creatorC",
                    "title": "Missing Clip",
                    "file_path": os.path.join(self.root, "state", "queued_clips", "run3", "missing.mp4"),
                    "fallback_path": None,
                    "status": "pending",
                    "priority": 0,
                    "enqueued_at": "2026-12-02T10:02:00Z",
                },
                {
                    "id": "run4:04",
                    "run_id": "run4",
                    "clip_n": "04",
                    "creator": "creatorD",
                    "title": "Outside Clip",
                    "file_path": self.outside_mp4,
                    "fallback_path": None,
                    "status": "pending",
                    "priority": 0,
                    "enqueued_at": "2026-12-02T10:03:00Z",
                },
            ],
            "batches": [],
        }
        YQ.save_queue(self.queue_path, q_data)

        self.srv = gui.create_server("127.0.0.1", 0, fallback_ephemeral=False)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def _request(self, method, path, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, headers=headers or {})
            resp = conn.getresponse()
            body = resp.read()
            return resp.status, dict(resp.getheaders()), body
        finally:
            conn.close()

    def _video_path(self, item_id):
        qs = urllib.parse.urlencode({"id": item_id, "config": self.cfg_path})
        return f"/api/youtube/queue/video?{qs}"

    def test_queue_payload_includes_file_size(self):
        qs = urllib.parse.urlencode({"config": self.cfg_path})
        status, _, body = self._request("GET", f"/api/youtube/queue?{qs}")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertTrue(data["ok"])
        items = data["plan"][0]["items"]
        by_id = {it["id"]: it for it in items}
        self.assertTrue(by_id["run1:01"]["file_exists"])
        self.assertEqual(by_id["run1:01"]["file_size"], len(self.clip_bytes))
        self.assertTrue(by_id["run2:02"]["file_exists"])
        self.assertEqual(by_id["run2:02"]["file_size"], len(self.fallback_bytes))
        self.assertFalse(by_id["run3:03"]["file_exists"])
        self.assertIsNone(by_id["run3:03"]["file_size"])

    def test_video_full_get_and_head(self):
        path = self._video_path("run1:01")
        status, headers, body = self._request("GET", path)
        lower_hdrs = {k.lower(): v for k, v in headers.items()}
        self.assertEqual(status, 200)
        self.assertEqual(lower_hdrs.get("content-type"), "video/mp4")
        self.assertEqual(lower_hdrs.get("accept-ranges"), "bytes")
        self.assertEqual(int(lower_hdrs.get("content-length")), len(self.clip_bytes))
        self.assertEqual(body, self.clip_bytes)

        h_status, h_headers, h_body = self._request("HEAD", path)
        h_lower = {k.lower(): v for k, v in h_headers.items()}
        self.assertEqual(h_status, 200)
        self.assertEqual(h_lower.get("content-type"), "video/mp4")
        self.assertEqual(h_lower.get("accept-ranges"), "bytes")
        self.assertEqual(int(h_lower.get("content-length")), len(self.clip_bytes))
        self.assertEqual(h_body, b"")

    def test_video_byte_ranges_and_416(self):
        path = self._video_path("run1:01")
        total = len(self.clip_bytes)

        for rng, expected_range, expected_slice in (
            ("bytes=0-15", f"bytes 0-15/{total}", self.clip_bytes[:16]),
            ("bytes=16-", f"bytes 16-{total - 1}/{total}", self.clip_bytes[16:]),
            ("bytes=-10", f"bytes {total - 10}-{total - 1}/{total}", self.clip_bytes[-10:]),
        ):
            with self.subTest(rng=rng):
                status, headers, body = self._request("GET", path, headers={"Range": rng})
                lower_hdrs = {k.lower(): v for k, v in headers.items()}
                self.assertEqual(status, 206)
                self.assertEqual(lower_hdrs.get("content-range"), expected_range)
                self.assertEqual(int(lower_hdrs.get("content-length")), len(expected_slice))
                self.assertEqual(body, expected_slice)

        status, headers, body = self._request("GET", path, headers={"Range": "bytes=999999-"})
        lower_hdrs = {k.lower(): v for k, v in headers.items()}
        self.assertEqual(status, 416)
        self.assertEqual(lower_hdrs.get("content-range"), f"bytes */{total}")
        self.assertEqual(body, b"")

    def test_video_fallback_errors_and_safety(self):
        # Fallback inside work/<run_id>/out/ works when primary path is missing.
        status, _, body = self._request("GET", self._video_path("run2:02"))
        self.assertEqual(status, 200)
        self.assertEqual(body, self.fallback_bytes)

        # Missing id query param -> 400
        status, _, _ = self._request("GET", "/api/youtube/queue/video")
        self.assertEqual(status, 400)

        # Unknown id -> 404
        status, _, _ = self._request("GET", self._video_path("does_not_exist:01"))
        self.assertEqual(status, 404)

        # Missing MP4 -> 404
        status, _, _ = self._request("GET", self._video_path("run3:03"))
        self.assertEqual(status, 404)

        # Path outside work_root and output_root -> 404
        status, _, _ = self._request("GET", self._video_path("run4:04"))
        self.assertEqual(status, 404)

    def test_gui_html_includes_preview_modal(self):
        status, _, body = self._request("GET", "/")
        self.assertEqual(status, 200)
        html = body.decode("utf-8")
        self.assertIn("clipPreviewModal", html)
        self.assertIn("/api/youtube/queue/video", html)
        self.assertIn('<section class="card" id="ytQueueSection">', html)
        self.assertIn('id="ytConfigDefaultsDetails"', html)
        self.assertIn('id="ytRunOverridesDetails"', html)
        self.assertIn('id="ytQueueMsgBanner"', html)
        self.assertLess(html.index('id="ytQueueSection"'), html.index('id="youtubeDrawer"'))


if __name__ == "__main__":
    unittest.main()
