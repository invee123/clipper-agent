#!/usr/bin/env python3
"""Tests for human-readable log progress parser, Runner integration, and GUI markup."""
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(REPO_ROOT, "bin")
if BIN not in sys.path:
    sys.path.insert(0, BIN)

import gui  # noqa: E402
import log_progress as lp  # noqa: E402


class LogProgressTrackerTest(unittest.TestCase):
    def test_idle_snapshot(self):
        tracker = lp.LogProgressTracker()
        snap = tracker.snapshot()
        self.assertEqual(snap["mode"], "idle")
        self.assertEqual(snap["status"], "idle")
        self.assertEqual(snap["overall_percent"], 0)
        self.assertEqual(snap["phases"], [])
        self.assertEqual(snap["headline"], "Ready to clip")

    def test_full_pipeline_playback_and_substeps(self):
        tracker = lp.LogProgressTracker()
        tracker.start(
            argv=["bin/run_daily.py", "all", "--vod", "7d2moH6jWh8", "--clips", "6"],
            cmd_display="bin/run.sh all --vod 7d2moH6jWh8 --clips 6",
            run_identity={"run_id": "2026-12-04-manual-3", "vod_id": "7d2moH6jWh8", "mode": "new"},
        )

        # find_vod + fetch
        for line in (
            "10:24:58 RUN 2026-12-04-manual-3 vod=7d2moH6jWh8 new",
            "10:24:58 == find_vod (2026-12-04-manual-3)",
            "10:25:02 == find_vod done in 3s",
            "10:25:02 == fetch (2026-12-04-manual-3)",
            "10:25:10   transcript 7d2moH6jWh8.en-orig.json3, 400 comments, 8 chapters",
            "10:25:16   audio energy: median -20.8 dB, 108 loud spikes",
            "10:25:16 == fetch done in 14s",
            "10:25:21   inferred topic: Ferrari F8 Destruction (via model; hashtags: #shorts)",
            "10:25:21 == pick (2026-12-04-manual-3)",
            "10:25:21   chunk 1/2 0:00:01-0:07:23 ~2653 tokens",
        ):
            tracker.feed(line)

        snap_pick = tracker.snapshot(running=True)
        self.assertEqual(snap_pick["status"], "running")
        self.assertEqual(snap_pick["active_stage"], "pick")
        self.assertEqual(snap_pick["phase_index"], 3)
        self.assertEqual(snap_pick["phase_total"], 10)
        self.assertEqual(snap_pick["topic"], "Ferrari F8 Destruction")
        self.assertEqual(snap_pick["substep"]["label"], "Scanning transcript")
        self.assertEqual(snap_pick["substep"]["current"], 1)
        self.assertEqual(snap_pick["substep"]["total"], 2)
        self.assertIn("Scanning transcript section 1 of 2", snap_pick["detail"])

        for line in (
            "10:26:06   [visual_score] ok (attempt 1, 2s)",
            "10:26:59   7 usable candidates",
            "10:31:53   [pick_final] ok (attempt 1, 294s)",
            "10:32:38   trim 01 31.0-70.0 -> 32.3-49.0 (16.7s)",
            "10:35:38   title 01 0:00:32 'WhistlinDiesel Prayed The Ferrari Wasn't Red' / FERRARI SUES PEOPLE",
            "10:39:10   01 0:00:32-0:00:49 flash=None 'WhistlinDiesel Prayed The Ferrari Wasn't Red' / FERRARI SUES PEOPLE",
            "10:39:10 == pick done in 830s",
            "10:39:10 == download (2026-12-04-manual-3)",
            "10:39:10   01: downloading 0:00:00-0:01:49",
            "10:39:14   direct grab via default failed: HTTP 403",
        ):
            tracker.feed(line)

        snap_dl = tracker.snapshot(running=True)
        self.assertEqual(snap_dl["active_stage"], "download")
        self.assertIn("retrying with fallback client", snap_dl["detail"])

        for line in (
            "10:40:12   section sec_01_0.mkv video=108.97 audio=109.00 want=109",
            "10:53:33 ISSUE: clip 06 'A Ladder Was Supposed To Save It': download failed",
            "10:53:33 == download done in 863s",
            "10:53:33 == layout (2026-12-04-manual-3)",
            "10:53:50   01: layout=smart cam=None via auto: no face cam found",
            "10:57:47 == layout done in 254s",
            "10:57:47 == render (2026-12-04-manual-3)",
            "10:57:47   render 01 WhistlinDiesel Prayed The Ferrari Wasn't Red",
            "10:57:51     transcribing 01...",
            "10:57:56     whisper backend: mlx, 48 words",
            "10:57:56     rendering 01 'WhistlinDiesel Prayed The Ferrari Wasn't Red' 16.633s layout=smart",
        ):
            tracker.feed(line)

        snap_ren = tracker.snapshot(running=True)
        self.assertEqual(snap_ren["active_stage"], "render")
        self.assertIn("Encoding clip 01", snap_ren["detail"])

        for line in (
            "10:59:32 == render done in 105s",
            "10:59:32 == qa (2026-12-04-manual-3)",
            "11:00:25   03: re-rendering with layout blur",
            "11:00:51   qa 03 (2nd): spec=ok vision=pass",
            "11:01:23 == qa done in 110s",
            "11:01:23 == thumbnail (2026-12-04-manual-3)",
            "11:01:23   thumbnail 01 'WhistlinDiesel Prayed The Ferrari Wasn't Red' (mode=edited)",
            "11:01:45     saved clip01.jpg [cand 1 @ 5.0s] text='LAWSUIT'",
            "11:02:00 == thumbnail done in 37s",
            "11:02:00 == deliver (2026-12-04-manual-3)",
            "11:02:00   upload queue: +5 added, 0 updated (5 pending; 88/100 slots left today)",
            "11:02:00 == deliver done in 0s",
            "11:02:00 == upload skipped (youtube.enabled is false or --no-upload was passed)",
        ):
            tracker.feed(line)

        snap_done = tracker.snapshot(running=False, exit_code=0, result_json={"ok": True, "clips_rendered": 5})
        self.assertEqual(snap_done["status"], "done")
        self.assertEqual(snap_done["overall_percent"], 100)
        by_key = {p["key"]: p for p in snap_done["phases"]}
        self.assertEqual(by_key["pick"]["duration_text"], "13m 50s")
        self.assertEqual(by_key["upload"]["status"], "skipped")
        self.assertEqual(len(snap_done["issues"]), 1)
        self.assertIn("clip 06", snap_done["issues"][0])

    def test_real_log_file_playback_if_present(self):
        log_path = os.path.join(REPO_ROOT, "logs", "2026-12-04-manual-2.log")
        if not os.path.isfile(log_path):
            self.skipTest("Sample log file not present")
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        snap = lp.parse_log_progress(
            lines,
            argv=["bin/run_daily.py", "all", "--clips", "6"],
            running=False,
            exit_code=0,
        )
        self.assertEqual(snap["status"], "done")
        self.assertEqual(snap["overall_percent"], 100)
        self.assertEqual(snap["topic"], "Rob Run")
        self.assertEqual(snap["clips_planned"], 6)
        by_key = {p["key"]: p for p in snap["phases"]}
        self.assertEqual(by_key["deliver"]["status"], "done")
        self.assertEqual(by_key["upload"]["status"], "skipped")

    def test_partial_delivery_exit_code_2(self):
        tracker = lp.LogProgressTracker()
        tracker.start(argv=["bin/run_daily.py", "all", "--clips", "6"])
        tracker.feed("10:00:00 ISSUE: clip 06 failed")
        snap = tracker.snapshot(running=False, exit_code=2, result_json={"clips_rendered": 5, "clips_planned": 6})
        self.assertEqual(snap["status"], "done_with_issues")
        self.assertEqual(snap["overall_percent"], 100)
        self.assertIn("5 of 6", snap["detail"])

    def test_resumed_run_marks_earlier_phases_cached(self):
        tracker = lp.LogProgressTracker()
        tracker.start(argv=["bin/run_daily.py", "all"])
        tracker.feed("10:00:00 == render (2026-12-04-manual)")
        snap = tracker.snapshot(running=True)
        by_key = {p["key"]: p for p in snap["phases"]}
        for prev in ("find_vod", "fetch", "pick", "download", "layout"):
            self.assertEqual(by_key[prev]["status"], "done")
            self.assertTrue(by_key[prev]["resumed"])
        self.assertEqual(by_key["render"]["status"], "active")

    def test_single_stage_run(self):
        tracker = lp.LogProgressTracker()
        tracker.start(argv=["bin/run_daily.py", "render"])
        tracker.feed("10:00:00 == render (2026-12-04-manual)")
        snap = tracker.snapshot(running=True)
        self.assertEqual(snap["phase_total"], 1)
        self.assertEqual(snap["phase_index"], 1)
        self.assertEqual(snap["phases"][0]["key"], "render")

    def test_upload_queue_mode(self):
        tracker = lp.LogProgressTracker()
        tracker.start(argv=["bin/run_daily.py", "upload_queue"])
        for line in (
            "11:00:00   draining batch batch-1: 2 clip(s) (order=round_robin, 98/100 slots left today)",
            "11:00:01     uploading [run1:01] (12.0 MB, private, cat=20): 'Clip One'",
            "11:00:03     uploaded 6.0/12.0 MB (50%)",
        ):
            tracker.feed(line)
        snap_mid = tracker.snapshot(running=True)
        self.assertEqual(snap_mid["mode"], "upload_queue")
        self.assertIn("50%", snap_mid["detail"])
        self.assertEqual(snap_mid["substep"]["percent"], 25)

        tracker.feed("11:00:05     waiting for YouTube processing (abc123: processing)...")
        tracker.feed("11:00:08     thumbnail set for [run1:01]")
        tracker.feed("11:00:09     uploaded [run1:01] -> https://youtu.be/abc123")
        snap_done = tracker.snapshot(running=False, exit_code=0, result_json={"clips_uploaded": 1})
        self.assertEqual(snap_done["status"], "done")
        self.assertEqual(snap_done["headline"], "Uploaded 1 Short(s)")

    def test_thumbnail_queue_mode(self):
        tracker = lp.LogProgressTracker()
        tracker.start(argv=["bin/run_daily.py", "thumbnail_queue"])
        tracker.feed("11:00:00   thumbnail [run1:01] Clip One (mode=edited)")
        tracker.feed("11:00:04     saved Clip One.jpg [cand 2 @ 4.0s] text='WOW'")
        tracker.feed("11:00:05     thumbnail failed for [run1:02]: MP4 missing")
        snap = tracker.snapshot(running=False, exit_code=1)
        self.assertEqual(snap["mode"], "thumbnail_queue")
        self.assertEqual(snap["status"], "failed")
        self.assertEqual(len(snap["issues"]), 1)

    def test_failure_and_user_stop(self):
        tracker = lp.LogProgressTracker()
        tracker.start(argv=["bin/run_daily.py", "all"])
        tracker.feed("10:00:00 == fetch (run1)")
        tracker.feed("10:00:05 FAILED: NO_TRANSCRIPT: missing subs")
        snap_fail = tracker.snapshot(running=False, exit_code=1)
        self.assertEqual(snap_fail["status"], "failed")
        by_key = {p["key"]: p for p in snap_fail["phases"]}
        self.assertEqual(by_key["fetch"]["status"], "failed")
        self.assertIn("NO_TRANSCRIPT", snap_fail["detail"])

        tracker2 = lp.LogProgressTracker()
        tracker2.start(argv=["bin/run_daily.py", "all"])
        tracker2.feed("[gui] Process terminated by user.")
        snap_stop = tracker2.snapshot(running=False, exit_code=-15)
        self.assertEqual(snap_stop["status"], "stopped")
        self.assertEqual(snap_stop["headline"], "Run stopped by user")

    def test_runner_integration_without_start_and_clear(self):
        runner = gui.Runner()
        runner._append_line("12:00:00 RUN 2026-12-04-manual vod=vid12345678 new")
        runner._append_line("12:00:01 == pick (2026-12-04-manual)")
        st = runner.status()
        logs = runner.get_logs(0)
        self.assertIn("progress", st)
        self.assertIn("progress", logs)
        self.assertEqual(st["progress"]["active_stage"], "pick")

        runner.clear()
        st_cleared = runner.status()
        self.assertEqual(st_cleared["progress"]["status"], "idle")

    def test_gui_html_contains_collapsible_batches_and_phase_tracker(self):
        with open(os.path.join(BIN, "gui.html"), "r", encoding="utf-8") as f:
            html = f.read()
        for token in (
            "COLLAPSED_QUEUE_GROUPS",
            "clipper_collapsed_queue_groups",
            "queue-group-toggle",
            "btnQueueToggleCollapseAll",
            "syncQueueCollapseUI",
            "aria-expanded",
            "phaseTracker",
            "phaseStepsGrid",
            "phaseHeadline",
            "phaseDetail",
            "phaseBarFill",
            "rawLogsDrawer",
            "rawLogCountPill",
            "renderProgressUI",
        ):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
