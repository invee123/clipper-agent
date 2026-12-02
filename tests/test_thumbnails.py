#!/usr/bin/env python3
"""Tests for Shorts thumbnail extraction, scoring, Anton editing, YouTube thumbnails.set, and GUI endpoints."""
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
import wave
from unittest import mock

import cv2
import numpy as np

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
sys.path.insert(0, BIN)

for _ff in ("/opt/homebrew/opt/ffmpeg-full/bin", "/opt/homebrew/bin", "/usr/local/bin"):
    if os.path.isdir(_ff) and _ff not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _ff + ":" + os.environ.get("PATH", "")

import gui  # noqa: E402
import render as R  # noqa: E402
import thumbnails as TH  # noqa: E402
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


class ThumbnailCoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_resolve_thumbnail_cfg_defaults_and_clamping(self):
        dflt = TH.resolve_thumbnail_cfg({})
        self.assertTrue(dflt["enabled"])
        self.assertEqual(dflt["mode"], "edited")
        self.assertTrue(dflt["upload_to_youtube"])
        self.assertEqual(dflt["num_candidates"], 8)
        self.assertEqual(dflt["text_max_words"], 4)

        clamped = TH.resolve_thumbnail_cfg({
            "thumbnail": {
                "mode": "INVALID_MODE",
                "num_candidates": 99,
                "text_max_words": 1,
                "processing_wait_s": -5,
                "processing_poll_s": 0,
                "jpeg_quality": 100,
            }
        })
        self.assertEqual(clamped["mode"], "edited")
        self.assertEqual(clamped["num_candidates"], 12)
        self.assertEqual(clamped["text_max_words"], 2)
        self.assertEqual(clamped["processing_wait_s"], 0)
        self.assertEqual(clamped["processing_poll_s"], 2)
        self.assertEqual(clamped["jpeg_quality"], 98)

    def test_choose_candidate_timestamps_peaks_flash_and_hook_avoidance(self):
        wav_path = os.path.join(self.root, "peak.wav")
        sr = 8000
        dur_s = 14
        samples = np.full(sr * dur_s, 100, dtype=np.int16)
        # Put a strong audio peak around t=9.25s
        samples[int(9.0 * sr):int(9.5 * sr)] = 20000
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples.tobytes())

        ts_clean = TH.choose_candidate_timestamps(
            dur=14.0, num_candidates=8, wav_path=wav_path, has_flash=True, from_rendered_mp4=False
        )
        self.assertEqual(len(ts_clean), 8)
        self.assertEqual(ts_clean, sorted(ts_clean))
        self.assertTrue(any(abs(t - 0.45) <= 0.1 for t in ts_clean), f"expected flash ~0.45s in {ts_clean}")
        self.assertTrue(any(abs(t - 9.25) <= 0.5 for t in ts_clean), f"expected audio peak ~9.25s in {ts_clean}")

        ts_mp4 = TH.choose_candidate_timestamps(
            dur=18.0, num_candidates=6, wav_path=None, has_flash=False, from_rendered_mp4=True, hook_seconds=3.0
        )
        self.assertEqual(len(ts_mp4), 6)
        self.assertTrue(all(t >= 3.29 for t in ts_mp4), f"MP4 timestamps should avoid hook_seconds: {ts_mp4}")

    def test_score_candidate_frames_prefers_sharp_over_blurry_and_penalizes_black(self):
        p_black = os.path.join(self.root, "black.jpg")
        p_blur = os.path.join(self.root, "blur.jpg")
        p_sharp = os.path.join(self.root, "sharp.jpg")

        black = np.zeros((TH.OUT_H, TH.OUT_W, 3), dtype=np.uint8)
        cv2.imwrite(p_black, black)

        # Textured colorful frame with genuine luminance variation
        sharp = np.zeros((TH.OUT_H, TH.OUT_W, 3), dtype=np.uint8)
        sharp[:, :] = (40, 70, 120)
        cv2.rectangle(sharp, (0, 0), (TH.OUT_W, TH.OUT_H // 2), (180, 210, 235), -1)
        for y in range(200, 1700, 40):
            cv2.line(sharp, (100, y), (980, y + 15), (255, 220, 40), 4)
        cv2.rectangle(sharp, (300, 500), (780, 1200), (40, 200, 255), -1)
        cv2.imwrite(p_sharp, sharp)

        blurry = cv2.GaussianBlur(sharp, (35, 35), 12)
        cv2.imwrite(p_blur, blurry)

        cands = [
            {"idx": 0, "t": 1.0, "path": p_black},
            {"idx": 1, "t": 3.0, "path": p_blur},
            {"idx": 2, "t": 5.0, "path": p_sharp},
        ]
        TH.score_candidate_frames(cands, yunet=None, audio_peak_t=5.0)
        self.assertTrue(cands[0]["is_bad"])
        self.assertFalse(cands[2]["is_bad"])
        self.assertGreater(cands[2]["heuristic_score"], cands[1]["heuristic_score"])
        self.assertGreater(cands[1]["heuristic_score"], cands[0]["heuristic_score"])

    def test_derive_thumbnail_headline_and_profanity_mask(self):
        h1 = TH.derive_thumbnail_headline("WhistlinDiesel Found $3M in the Trunk", "HE FOUND WHAT", max_words=4)
        words1 = h1.split()
        self.assertTrue(2 <= len(words1) <= 4)
        self.assertEqual(h1, h1.upper())
        self.assertLessEqual(len(h1), 26)

        h2 = TH.derive_thumbnail_headline("This shit broke right away", "NO WAY", max_words=4)
        self.assertNotIn("SHIT", h2)
        self.assertIn("SH*T", h2)

    def test_pick_safe_text_position_avoids_faces(self):
        # Face sitting squarely inside the top band (y=220..460)
        faces_top = [[350, 210, 320, 280, 0.92]]
        self.assertNotEqual(TH.pick_safe_text_position(faces_top, requested="auto"), "top")
        self.assertNotEqual(TH.pick_safe_text_position(faces_top, requested="top"), "top")

        # Face sitting inside bottom band (y=1260..1500) -> top is safe
        faces_bot = [[350, 1240, 320, 280, 0.92]]
        self.assertEqual(TH.pick_safe_text_position(faces_bot, requested="auto"), "top")

    def test_build_contact_sheet_and_render_edited_vs_best_frame(self):
        src_img = np.zeros((TH.OUT_H, TH.OUT_W, 3), dtype=np.uint8)
        src_img[:, :] = (65, 95, 145)
        cv2.rectangle(src_img, (200, 520), (880, 1420), (200, 160, 60), -1)
        cv2.circle(src_img, (540, 960), 180, (255, 255, 255), 6)

        cand_paths = []
        cands = []
        for i in range(4):
            fp = os.path.join(self.root, f"cand_{i}.jpg")
            cv2.imwrite(fp, src_img)
            cand_paths.append(fp)
            cands.append({"idx": i, "t": i * 2.0 + 1.0, "path": fp})

        sheet = os.path.join(self.root, "sheet.jpg")
        TH.build_contact_sheet(cands, sheet)
        self.assertTrue(os.path.isfile(sheet))
        sh_im = cv2.imread(sheet)
        self.assertIsNotNone(sh_im)
        self.assertEqual(sh_im.shape[:2], (480, 270 * 4))

        fonts_dir = R.find_fonts_dir("auto", "Anton")
        out_edited = os.path.join(self.root, "out_edited.jpg")
        TH.render_thumbnail_image(
            cand_paths[0],
            out_edited,
            mode="edited",
            headline="FOUND $3M TRUNK",
            text_position="top",
            accent_color="yellow",
            color_pop=True,
            vignette=True,
            text_overlay=True,
            fonts_dir=fonts_dir,
            font_name="Anton",
        )
        self.assertTrue(os.path.isfile(out_edited))
        self.assertLess(os.path.getsize(out_edited), 1_800_000)
        ed_im = cv2.imread(out_edited)
        self.assertEqual(ed_im.shape[:2], (TH.OUT_H, TH.OUT_W))

        out_clean = os.path.join(self.root, "out_best.jpg")
        TH.render_thumbnail_image(
            cand_paths[0],
            out_clean,
            mode="best_frame",
            headline="IGNORED TEXT",
            text_position="top",
            color_pop=True,
            vignette=False,
            text_overlay=False,
        )
        self.assertTrue(os.path.isfile(out_clean))
        self.assertLess(os.path.getsize(out_clean), 1_800_000)
        cl_im = cv2.imread(out_clean)
        self.assertEqual(cl_im.shape[:2], (TH.OUT_H, TH.OUT_W))
        # Edited top safe-zone should differ significantly from best_frame due to text + vignette
        diff_top = float(np.mean(np.abs(ed_im[220:460].astype(np.float32) - cl_im[220:460].astype(np.float32))))
        self.assertGreater(diff_top, 10.0)


class YouTubeThumbnailUploadTest(unittest.TestCase):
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
            "thumbnail": {
                "enabled": True,
                "mode": "edited",
                "upload_to_youtube": True,
                "processing_wait_s": 5,
                "processing_poll_s": 2,
            },
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_wait_and_upload_thumbnail_polls_then_posts(self):
        img_path = os.path.join(self.root, "thumb.jpg")
        with open(img_path, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0" + b"JPEGDATA" * 10)

        get_resps = [
            _FakeResp(200, json_data={"items": [{"processingDetails": {"processingStatus": "processing"}}]}),
            _FakeResp(200, json_data={"items": [{"processingDetails": {"processingStatus": "succeeded"}}]}),
        ]
        post_resp = _FakeResp(200, json_data={"items": [{"default": {"url": "https://i.ytimg.com/vi/abc/default.jpg"}}]})

        with mock.patch("youtube_upload.time.sleep", return_value=None), \
             mock.patch("youtube_upload.requests.get", side_effect=get_resps) as m_get, \
             mock.patch("youtube_upload.requests.post", return_value=post_resp) as m_post:
            res = YT.upload_thumbnail("tok123", "vidXYZ", img_path, wait_for_processing=True, processing_wait_s=20, processing_poll_s=2)

        self.assertTrue(res["ok"])
        self.assertEqual(res["video_id"], "vidXYZ")
        self.assertEqual(m_get.call_count, 2)
        self.assertEqual(m_post.call_count, 1)
        self.assertEqual(m_post.call_args.kwargs["params"]["videoId"], "vidXYZ")
        self.assertEqual(m_post.call_args.kwargs["headers"]["Content-Type"], "image/jpeg")

    def test_upload_thumbnail_skips_when_processing_failed_and_raises_403_hint(self):
        img_path = os.path.join(self.root, "thumb.jpg")
        with open(img_path, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0" + b"JPEGDATA" * 5)

        fail_proc = _FakeResp(200, json_data={"items": [{"processingDetails": {"processingStatus": "failed"}}]})
        with mock.patch("youtube_upload.requests.get", return_value=fail_proc), \
             mock.patch("youtube_upload.requests.post") as m_post:
            res = YT.upload_thumbnail("tok123", "vidFAIL", img_path, wait_for_processing=True, processing_wait_s=10)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "failed")
        self.assertEqual(m_post.call_count, 0)

        err_403 = _FakeResp(403, json_data={"error": {"message": "Forbidden", "errors": [{"reason": "thumbnailForbidden"}]}})
        with mock.patch("youtube_upload.requests.post", return_value=err_403):
            with self.assertRaises(YT.YouTubeError) as ctx:
                YT.upload_thumbnail("tok123", "vid403", img_path, wait_for_processing=False)
        self.assertIn("youtube.com/verify", str(ctx.exception))

    def test_drain_queue_uploads_thumbnail_and_survives_thumbnail_error(self):
        mp4_1 = os.path.join(self.root, "state", "queued_clips", "run1", "Clip 1.mp4")
        jpg_1 = os.path.join(self.root, "state", "queued_clips", "run1", "Clip 1.jpg")
        mp4_2 = os.path.join(self.root, "state", "queued_clips", "run1", "Clip 2.mp4")
        jpg_2 = os.path.join(self.root, "state", "queued_clips", "run1", "Clip 2.jpg")
        os.makedirs(os.path.dirname(mp4_1), exist_ok=True)
        for p in (mp4_1, mp4_2):
            with open(p, "wb") as f:
                f.write(b"MP4DATA" * 8)
        for p in (jpg_1, jpg_2):
            with open(p, "wb") as f:
                f.write(b"JPGDATA" * 8)

        # Also create per-item cache dirs to verify delete_item_files/cleanup removes them
        cdir_1 = TH.queue_item_cache_dir(self.root, "run1:01")
        os.makedirs(cdir_1, exist_ok=True)
        with open(os.path.join(cdir_1, "cand_0.jpg"), "wb") as f:
            f.write(b"CAND")

        q = {
            "version": 1,
            "paused": False,
            "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [
                {
                    "id": "run1:01", "run_id": "run1", "clip_n": "01", "creator": "cA",
                    "title": "Clip 1", "desc": "d1", "tags": ["#shorts"],
                    "file_path": mp4_1, "thumb_path": jpg_1,
                    "thumbnail": {"mode": "edited"},
                    "status": "pending", "priority": 0, "enqueued_at": "2026-12-02T10:00:00Z",
                },
                {
                    "id": "run1:02", "run_id": "run1", "clip_n": "02", "creator": "cA",
                    "title": "Clip 2", "desc": "d2", "tags": ["#shorts"],
                    "file_path": mp4_2, "thumb_path": jpg_2,
                    "thumbnail": {"mode": "edited"},
                    "status": "pending", "priority": 0, "enqueued_at": "2026-12-02T10:01:00Z",
                },
            ],
            "batches": [],
        }
        YQ.save_queue(self.queue_path, q)

        def fake_vid(tok, mp4, body, notify_subscribers=True, log=None):
            vid = "v1" if mp4 == mp4_1 else "v2"
            return {
                "video_id": vid, "url": f"https://youtube.com/shorts/{vid}",
                "studio_url": f"https://studio.youtube.com/video/{vid}/edit",
                "title": body["snippet"]["title"], "privacy_status": "private",
                "publish_at": None, "uploaded_at": "2026-12-02T12:00:00Z",
            }

        def fake_thumb(tok, vid, img, **kwargs):
            # Verify thumbnail file still exists when upload_thumbnail is called (before cleanup)
            self.assertTrue(os.path.exists(img))
            if vid == "v2":
                raise YT.YouTubeError("403 unverified channel")
            return {"ok": True, "video_id": vid, "uploaded_at": "2026-12-02T12:00:10Z"}

        with mock.patch.object(YT, "get_valid_access_token", return_value=("tok", {})), \
             mock.patch.object(YT, "upload_video", side_effect=fake_vid), \
             mock.patch.object(YT, "upload_thumbnail", side_effect=fake_thumb):
            res = YQ.drain_queue(self.cfg, self.root, log=lambda *a: None)

        self.assertTrue(res["ok"])
        self.assertEqual(res["uploaded_count"], 2)
        self.assertEqual(res["failed_count"], 0)
        loaded = YQ.load_queue(self.queue_path)
        by_id = {it["id"]: it for it in loaded["items"]}
        self.assertEqual(by_id["run1:01"]["status"], "uploaded")
        self.assertTrue(by_id["run1:01"]["youtube"]["thumbnail"]["ok"])
        self.assertEqual(by_id["run1:02"]["status"], "uploaded")
        self.assertFalse(by_id["run1:02"]["youtube"]["thumbnail"]["ok"])
        self.assertIn("403 unverified", by_id["run1:02"]["youtube"]["thumbnail"]["error"])
        # Auto-cleanup removed MP4s, JPGs, and cache dir
        self.assertFalse(os.path.exists(mp4_1))
        self.assertFalse(os.path.exists(jpg_1))
        self.assertFalse(os.path.exists(cdir_1))


class GuiThumbnailEndpointsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.output_root = os.path.join(self.root, "output")
        os.makedirs(self.output_root, exist_ok=True)
        self.cfg_path = os.path.join(self.root, "config.json")
        self.queue_path = os.path.join(self.root, "state", "upload_queue.json")
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump({
                "work_root": self.root,
                "output_root": self.output_root,
                "youtube": {"queue_path": self.queue_path},
                "thumbnail": {"enabled": True, "mode": "edited", "use_vision": False, "num_candidates": 3},
            }, f)

        self.mp4_path = os.path.join(self.root, "state", "queued_clips", "run1", "Test Clip.mp4")
        self.jpg_path = os.path.join(self.root, "state", "queued_clips", "run1", "Test Clip.jpg")
        os.makedirs(os.path.dirname(self.mp4_path), exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", "testsrc=size=1080x1920:rate=10",
                "-t", "3", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                self.mp4_path,
            ],
            check=True,
        )
        im = np.full((TH.OUT_H, TH.OUT_W, 3), 120, dtype=np.uint8)
        cv2.imwrite(self.jpg_path, im)

        YQ.save_queue(self.queue_path, {
            "version": 1, "paused": False, "quota_blocked_until_pt_date": None,
            "daily_uploads_by_pt_date": {},
            "items": [{
                "id": "run1:01", "run_id": "run1", "clip_n": "01", "creator": "cA",
                "title": "Test Clip", "desc": "desc", "tags": ["#shorts"],
                "file_path": self.mp4_path, "thumb_path": self.jpg_path,
                "thumbnail": {"mode": "edited", "selected_idx": 0, "t": 2.5, "headline": "TEST CLIP", "text_position": "top", "accent_color": "yellow"},
                "status": "pending", "priority": 0, "enqueued_at": "2026-12-02T10:00:00Z",
            }],
            "batches": [],
        })

        self.srv = gui.create_server("127.0.0.1", 0, fallback_ephemeral=False)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def _req(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {}
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, hdrs, data

    def test_thumbnail_endpoints_and_ui_markup(self):
        cfg_q = urllib.parse.quote(self.cfg_path)
        st, hdrs, body = self._req("GET", f"/api/youtube/queue/thumbnail?id=run1:01&config={cfg_q}")
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("content-type"), "image/jpeg")
        self.assertGreater(len(body), 100)

        st_c, _, body_c = self._req("GET", f"/api/youtube/queue/thumbnail/candidates?id=run1:01&config={cfg_q}")
        self.assertEqual(st_c, 200)
        cj = json.loads(body_c.decode("utf-8"))
        self.assertTrue(cj["ok"])
        self.assertEqual(len(cj["candidates"]), 3)

        st_ci, hdrs_ci, _ = self._req("GET", f"/api/youtube/queue/thumbnail/candidate?id=run1:01&idx=0&config={cfg_q}")
        self.assertEqual(st_ci, 200)
        self.assertEqual(hdrs_ci.get("content-type"), "image/jpeg")

        st_gen, _, body_gen = self._req("POST", "/api/youtube/queue/thumbnail/generate", {
            "config": self.cfg_path,
            "id": "run1:01",
            "mode": "best_frame",
            "candidate_idx": 0,
            "use_vision": False,
        })
        self.assertEqual(st_gen, 200)
        gj = json.loads(body_gen.decode("utf-8"))
        self.assertTrue(gj["ok"])
        self.assertEqual(gj["thumbnail"]["mode"], "best_frame")

        with open(os.path.join(BIN, "gui.html"), "r", encoding="utf-8") as f:
            html_src = f.read()
        for token in ("btnQueueGenThumbs", "clipThumbEditor", "clipPreviewThumbImg", "btnStageTabThumb", "btnClipThumbApply"):
            self.assertIn(token, html_src)


if __name__ == "__main__":
    unittest.main()
