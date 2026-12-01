#!/usr/bin/env python3
"""Run-id selection for manual runs. No network, no LLM, no clip jobs."""
import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
sys.path.insert(0, BIN)

import gui  # noqa: E402
import run_daily as rd  # noqa: E402


DAY = "2026-12-01"
OLD_VOD = "7THYN-y_Z7o"
NEW_VOD = "6C-xmYnZ_Rc"


def args(**kw):
    base = dict(
        cmd="all", run=None, new=False, manual=True, vod=None,
        streamer=None, topic=None, keywords=None, creator=None,
        clips=None, clips_per_hour=None, layout=None, any_length=False,
        min_minutes=None, max_age_days=None, mock_llm=True, force=False,
        today=DAY,
    )
    base.update(kw)
    return argparse.Namespace(**base)


class RunSelectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.contexts = []

    def tearDown(self):
        for ctx in self.contexts:
            if getattr(ctx, "logf", None):
                ctx.logf.close()
        self.tmp.cleanup()

    def cfg(self):
        return {
            "work_root": self.root,
            "llm": {"base_url": "http://127.0.0.1:9/v1", "model": "test"},
            "clips_per_day": 10,
            "clip_count_mode": "per_hour",
            "clips_per_hour": 2,
            "min_clips": 2,
            "max_clips": 40,
        }

    def write_run(self, run_id, vod=None, deliver_done=False, request=None, stages=None, overrides=None):
        d = os.path.join(self.root, "work", run_id)
        os.makedirs(d, exist_ok=True)
        st = dict(stages or {})
        if deliver_done:
            st["deliver"] = "done"
        run = {
            "run_id": run_id,
            "date": run_id[:10],
            "stages": st,
            "issues": [],
            "flags": [],
            "manual": "-manual" in run_id,
        }
        if vod:
            run["vod"] = {"id": vod, "url": f"https://www.youtube.com/watch?v={vod}", "title": "old"}
        if request is not None:
            run["request"] = request
        if overrides:
            run["overrides"] = overrides
        with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
            json.dump(run, f)
        return run

    def seed_bug(self):
        """Finished manual plus the unfinished manual-2 from the bug report. No request.clips."""
        self.write_run(f"{DAY}-manual", "AAAAAAAAAAA", deliver_done=True, request={"vod": "AAAAAAAAAAA", "manual": True})
        self.write_run(
            f"{DAY}-manual-2",
            OLD_VOD,
            stages={"find_vod": "done", "fetch": "done", "pick": "done"},
            overrides={"layout": "blur"},
        )

    def open_ctx(self, ns):
        ctx = rd.Ctx(self.cfg(), ns)
        self.contexts.append(ctx)
        return ctx

    def log_text(self, run_id):
        with open(os.path.join(self.root, "logs", run_id + ".log"), encoding="utf-8") as f:
            return f.read()

    def test_new_vod_allocates_next_run_id(self):
        self.seed_bug()
        rid, mode, note = rd.resolve_run_id(
            self.root, args(vod=NEW_VOD, clips=14), today=DAY)
        self.assertEqual(rid, f"{DAY}-manual-3")
        self.assertEqual(mode, "new")
        self.assertIn(OLD_VOD, note)
        self.assertIn(NEW_VOD, note)
        self.assertIn(f"{DAY}-manual-2", note)

    def test_same_vod_unfinished_resumes(self):
        """Same vod and the same explicit options resume the unfinished run.

        Flags you omit do not have to be repeated. A different --clips / --layout / --topic
        does not resume, so those flags are honored on a new id.
        """
        self.seed_bug()
        self.write_run(
            f"{DAY}-manual-2",
            OLD_VOD,
            stages={"find_vod": "done"},
            request={"vod": OLD_VOD, "clips": 14, "layout": "blur", "manual": True},
        )
        rid, mode, note = rd.resolve_run_id(
            self.root, args(vod=OLD_VOD, clips=14, layout="blur"), today=DAY)
        self.assertEqual((rid, mode, note), (f"{DAY}-manual-2", "resumed", None))

        rid, mode, note = rd.resolve_run_id(
            self.root, args(vod=f"https://www.youtube.com/watch?v={OLD_VOD}"), today=DAY)
        self.assertEqual((rid, mode), (f"{DAY}-manual-2", "resumed"))

        rid, mode, note = rd.resolve_run_id(
            self.root, args(vod=OLD_VOD, clips=99), today=DAY)
        self.assertEqual(rid, f"{DAY}-manual-3")
        self.assertEqual(mode, "new")
        self.assertIn("clips", note)

    def test_old_run_same_vod_without_extra_flags_resumes(self):
        self.seed_bug()
        rid, mode, note = rd.resolve_run_id(self.root, args(vod=OLD_VOD), today=DAY)
        self.assertEqual((rid, mode, note), (f"{DAY}-manual-2", "resumed", None))

    def test_run_flag_resumes_even_when_vod_differs(self):
        self.seed_bug()
        rid, mode, note = rd.resolve_run_id(
            self.root, args(run=f"{DAY}-manual-2", vod=NEW_VOD, clips=14), today=DAY)
        self.assertEqual((rid, mode, note), (f"{DAY}-manual-2", "resumed", None))

    def test_plain_manual_resumes_oldest_unfinished(self):
        self.seed_bug()
        rid, mode, note = rd.resolve_run_id(self.root, args(), today=DAY)
        self.assertEqual((rid, mode, note), (f"{DAY}-manual-2", "resumed", None))

    def test_new_flag_skips_matching_unfinished_run(self):
        self.seed_bug()
        rid, mode, note = rd.resolve_run_id(
            self.root, args(new=True, vod=OLD_VOD), today=DAY)
        self.assertEqual((rid, mode), (f"{DAY}-manual-3", "new"))

    def test_different_streamer_does_not_reuse_vod(self):
        self.write_run(
            f"{DAY}-manual",
            OLD_VOD,
            request={"vod": OLD_VOD, "streamer": "@xQc", "manual": True},
            overrides={"streamer": "@xQc"},
        )
        rid, mode, note = rd.resolve_run_id(
            self.root, args(vod=OLD_VOD, streamer="@Other"), today=DAY)
        self.assertEqual(rid, f"{DAY}-manual-2")
        self.assertEqual(mode, "new")
        self.assertIn("streamer", note)

    def test_manual_does_not_reuse_daily_run(self):
        self.write_run(DAY, NEW_VOD, request={"vod": NEW_VOD})
        rid, mode, _note = rd.resolve_run_id(self.root, args(vod=NEW_VOD), today=DAY)
        self.assertEqual(rid, f"{DAY}-manual")
        self.assertEqual(mode, "new")

    def test_later_unfinished_match_is_resumed(self):
        self.write_run(f"{DAY}-manual", "AAAAAAAAAAA", request={"vod": "AAAAAAAAAAA", "manual": True})
        self.write_run(f"{DAY}-manual-2", NEW_VOD, request={"vod": NEW_VOD, "clips": 14, "manual": True})
        rid, mode, note = rd.resolve_run_id(
            self.root, args(vod=NEW_VOD, clips=14), today=DAY)
        self.assertEqual((rid, mode, note), (f"{DAY}-manual-2", "resumed", None))

    def test_ctx_logs_new_run_and_records_request(self):
        self.seed_bug()
        ns = rd.parse_cli(["all", "--manual", "--vod", NEW_VOD, "--clips", "14", "--layout", "face"])
        ns.today = DAY
        ns.mock_llm = True
        ctx = self.open_ctx(ns)
        self.assertEqual(ctx.run_id, f"{DAY}-manual-3")
        self.assertEqual(ctx.run_mode, "new")
        self.assertEqual(ctx.run["request"]["vod"], NEW_VOD)
        self.assertEqual(ctx.run["request"]["clips"], 14)
        self.assertEqual(ctx.run["request"]["layout"], "face")
        text = self.log_text(ctx.run_id)
        self.assertIn(f"RUN {ctx.run_id} vod={NEW_VOD} new", text)
        self.assertIn(f"not resuming {DAY}-manual-2", text)
        self.assertIn(OLD_VOD, text)
        self.assertEqual(ctx.n_clips, 14)

        again = rd.parse_cli(["all", "--manual", "--vod", NEW_VOD])
        again.today = DAY
        again.mock_llm = True
        ctx2 = self.open_ctx(again)
        self.assertEqual(ctx2.run_id, ctx.run_id)
        self.assertEqual(ctx2.run_mode, "resumed")
        self.assertEqual(ctx2.n_clips, 14)  # saved count, --clips omitted
        self.assertIn("resumed saved options:", self.log_text(ctx2.run_id))
        self.assertIn(f"clips=14", self.log_text(ctx2.run_id))

    def test_ctx_run_flag_keeps_saved_vod_without_search(self):
        self.seed_bug()
        ns = rd.parse_cli(["deliver", "--manual", "--run", f"{DAY}-manual-2", "--vod", NEW_VOD])
        ns.today = DAY
        ns.mock_llm = True
        ctx = self.open_ctx(ns)
        self.assertEqual(ctx.run_id, f"{DAY}-manual-2")
        self.assertEqual(ctx.run_mode, "resumed")
        self.assertTrue(ctx.locked_vod)
        self.assertIsNone(ctx.args.vod)
        text = self.log_text(ctx.run_id)
        self.assertIn(f"RUN {ctx.run_id} vod={OLD_VOD} resumed", text)
        self.assertIn(f"ignoring --vod {NEW_VOD}", text)
        self.assertIn("resumed saved options:", text)

        def _no_network(*_a, **_k):
            raise AssertionError("find_vod tried to reach the network")

        orig_meta, orig_flat = rd.full_meta, rd.flat_list
        rd.full_meta = _no_network
        rd.flat_list = _no_network
        ctx.cfg["creators"] = [{"key": "x", "name": "x", "channels": []}]
        ctx.cfg["fallback_streamers"] = ["nobody"]
        try:
            rd.st_find_vod(ctx)
        finally:
            rd.full_meta = orig_meta
            rd.flat_list = orig_flat
        self.assertEqual(ctx.run["vod"]["id"], OLD_VOD)
        self.assertIn(f"find_vod keeps saved vod {OLD_VOD}", self.log_text(ctx.run_id))


class GuiIdentityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.day = DAY
        self.cfg_path = os.path.join(self.root, "config.json")
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump({"work_root": self.root, "output_root": self.root}, f)
        self.write(f"{DAY}-manual", "AAAAAAAAAAA", deliver_done=True)
        self.write(f"{DAY}-manual-2", OLD_VOD, stages={"find_vod": "done", "pick": "done"})

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, run_id, vod, deliver_done=False, stages=None):
        d = os.path.join(self.root, "work", run_id)
        os.makedirs(d, exist_ok=True)
        stages = dict(stages or {})
        if deliver_done:
            stages["deliver"] = "done"
        run = {
            "run_id": run_id,
            "stages": stages,
            "vod": {"id": vod},
            "manual": True,
        }
        with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
            json.dump(run, f)

    def payload(self, **kw):
        body = {
            "cmd": "all",
            "manual": True,
            "vod": NEW_VOD,
            "clip_mode": "fixed",
            "clips": "14",
            "use_wrapper": False,
            "config": self.cfg_path,
        }
        body.update(kw)
        return body

    def test_gui_new_vod_same_vod_and_run_flag(self):
        ident = gui.start_identity(self.payload(), today=DAY)
        self.assertEqual(ident["run_id"], f"{DAY}-manual-3")
        self.assertEqual(ident["vod_id"], NEW_VOD)
        self.assertEqual(ident["mode"], "new")
        self.assertIn(OLD_VOD, ident["note"])

        same = gui.start_identity(self.payload(vod=OLD_VOD, clip_mode="default", clips=""), today=DAY)
        self.assertEqual(same["run_id"], f"{DAY}-manual-2")
        self.assertEqual(same["vod_id"], OLD_VOD)
        self.assertEqual(same["mode"], "resumed")

        forced = gui.start_identity(
            self.payload(run=f"{DAY}-manual-2", vod=NEW_VOD, manual=True), today=DAY)
        self.assertEqual(forced["run_id"], f"{DAY}-manual-2")
        self.assertEqual(forced["mode"], "resumed")
        self.assertEqual(forced["vod_id"], OLD_VOD)
        self.assertEqual(forced["ignored_vod"], NEW_VOD)

        self.assertIsNone(gui.start_identity({"cmd": "check", "config": self.cfg_path}, today=DAY))

    def test_runner_parses_run_banner(self):
        runner = gui.Runner()
        runner._append_line(f"12:00:00 RUN {DAY}-manual-3 vod={NEW_VOD} new")
        self.assertEqual(runner.run_identity["run_id"], f"{DAY}-manual-3")
        self.assertEqual(runner.run_identity["vod_id"], NEW_VOD)
        self.assertEqual(runner.run_identity["mode"], "new")

    def test_api_build_reports_identity(self):
        # Use the real clock so this matches start_identity() with no today override.
        day = dt.date.today().isoformat()
        self.write(f"{day}-manual", "AAAAAAAAAAA", deliver_done=True)
        self.write(f"{day}-manual-2", OLD_VOD, stages={"find_vod": "done"})
        srv = gui.create_server("127.0.0.1", 0, fallback_ephemeral=False)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            body = json.dumps(self.payload()).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/build",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertTrue(data["ok"])
        self.assertEqual(data["run_identity"]["mode"], "new")
        self.assertEqual(data["run_identity"]["vod_id"], NEW_VOD)
        self.assertEqual(data["run_id"], f"{day}-manual-3")
        self.assertIn("--vod", data["argv"])
        self.assertIn(NEW_VOD, data["argv"])
        self.assertIn("--clips", data["argv"])
        self.assertIn("14", data["argv"])


if __name__ == "__main__":
    unittest.main()
