#!/usr/bin/env python3
"""Unit tests for candidate picking, signal extraction, filtering, backfill, and visual prescore."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
sys.path.insert(0, BIN)

import run_daily as rd  # noqa: E402
import signals          # noqa: E402


def _make_json3(path, entries):
    """Write a minimal YouTube json3 transcript from [(t_sec, text), ...]."""
    events = [{"tStartMs": int(t * 1000), "segs": [{"utf8": txt}]} for t, txt in entries]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"events": events}, f)


def _make_info(path, was_live=False, comments=None, chapters=None):
    data = {
        "title": "Test Video",
        "channel": "TestChannel",
        "was_live": was_live,
        "live_status": "was_live" if was_live else "not_live",
        "comments": comments or [],
        "chapters": chapters or [],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


class AudioAndHotspotTest(unittest.TestCase):
    def test_score_audio_rms_compressed_youtube_and_livestream(self):
        # Compressed YouTube upload: baseline around -13 dB, some quieter dips (-22 dB) inflating MAD,
        # and genuine loud peaks at -7.5 to -6.3 dB.
        rms_compressed = [-13.0] * 60 + [-22.0] * 25 + [-10.0] * 10 + [-7.8, -6.5, -6.3, -7.2, -6.8]
        prof = signals._score_audio_rms(rms_compressed, bin_s=1.0)
        self.assertIn("scale_db", prof)
        self.assertGreater(len(prof["spikes"]), 0)
        spike_ts = [s["t"] for s in prof["spikes"]]
        self.assertTrue(any(t >= 95.0 for t in spike_ts))
        self.assertGreaterEqual(signals._max_audio_z(prof, 95.0, 99.0), 1.8)

        # Livestream audio: quiet baseline (-28 dB) with sudden scream peaks (-10 dB).
        rms_stream = [-28.0] * 80 + [-25.0] * 15 + [-12.0, -10.5, -11.0, -27.0, -28.0]
        s_prof = signals._score_audio_rms(rms_stream, bin_s=1.0)
        self.assertGreaterEqual(len(s_prof["spikes"]), 3)
        self.assertGreaterEqual(signals._max_audio_z(s_prof, 95.0, 98.0), 2.8)

        # Backward compatibility: old audio_energy.json without scale_db still computes z-scores.
        legacy = {"bin_s": 1.0, "rms_db": [-28.0, -10.0], "median_db": -28.0, "mad_db": 2.0}
        self.assertGreater(signals._max_audio_z(legacy, 0.0, 2.0), 2.8)

    def test_build_hotspot_windows_defaults_and_low_threshold(self):
        # Create a 2-hour transcript with a moderate signal peak (score ~1.6, above 1.5 gate & 0.8 greedy threshold)
        lines = [(float(t), f"line at {t}", False) for t in range(0, 7200, 6)]
        tcs = [{"t": 1800, "likes": 15, "text": "30:00 crazy"}]  # bucket score = (1 + 15/25)*1.2 = 1.92
        wins = signals.build_hotspot_windows(lines, tcs, vod_dur=7200.0)
        self.assertIsNotNone(wins)
        self.assertGreaterEqual(len(wins), 1)
        # Default window_s=240 around peak ~1805 -> span near 240s
        span = wins[0]["end"] - wins[0]["start"]
        self.assertAlmostEqual(span, 240.0, delta=10.0)


class CandidatePickingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _ctx(self, vod_dur=1602, clips=6, was_live=False, strict_music=False, mock_llm=True, run_id="test-run"):
        cfg = {
            "work_root": self.root,
            "output_root": os.path.join(self.root, "out"),
            "creators": [{"key": "kai", "name": "Kai Cenat", "channels": []}],
            "topic": {
                "name": "Test Topic",
                "any": False,
                "keywords": ["test"],
                "exclude_keywords": [],
                "required_hashtags": ["#shorts"],
                "suggested_hashtags": ["#test"],
                "music_notes": "Avoid licensed music.",
                "strict_music_filter": strict_music,
            },
            "clip_count_mode": "per_hour",
            "clips_per_hour": 1,
            "clips_per_day": 6,
            "min_clips": 2,
            "max_clips": 6,
            "min_candidate_score": 7,
            "clip_min_s": 12,
            "clip_max_s": 45,
            "clip_target_s": 28,
            "hotspot_mode": True,
            "hotspot_window_s": 240,
            "hotspot_max_windows": 20,
            "strict_music_filter": False,
            "visual_prescore": True,
            "max_chunks": 20,
            "per_clip_trim": False,
            "per_clip_titles": False,
            "ytdlp": {"player_clients": ["default", "visionos"], "format": "best"},
            "llm": {
                "base_url": "http://127.0.0.1:9/v1",
                "model": "test",
                "chunk_minutes": 50,
                "short_chunk_minutes": 12,
                "max_prompt_tokens": 20000,
            },
        }
        ns = argparse.Namespace(
            cmd="pick", run=run_id, new=False, manual=True, vod="vid12345678",
            streamer=None, topic=None, keywords=None, creator=None,
            clips=clips, clips_per_hour=None, layout=None, any_length=False,
            min_minutes=None, max_age_days=None, mock_llm=mock_llm, force=False,
            today="2026-12-02",
        )
        ctx = rd.Ctx(cfg, ns)
        src_dir = os.path.join(ctx.wdir, "src")
        os.makedirs(src_dir, exist_ok=True)
        info_path = os.path.join(src_dir, "vid12345678.info.json")
        j3_path = os.path.join(src_dir, "vid12345678.en.json3")
        _make_info(info_path, was_live=was_live)
        _make_json3(j3_path, [(float(t), f"line {t}") for t in range(4, vod_dur, 6)])
        ctx.run["vod"] = {"id": "vid12345678", "title": "Test Video", "url": "https://www.youtube.com/watch?v=vid12345678", "duration": vod_dur}
        ctx.run["fetch"] = {"json3": j3_path, "info": info_path, "comments": 0, "chapters": []}
        ctx.save()
        return ctx

    def test_make_chunks_dynamic_short_and_long(self):
        ctx = self._ctx(vod_dur=1620)
        try:
            # 27-minute video -> 3 chunks (~9 min each) with chapters attached
            lines_27 = [(float(t), f"text {t}", False) for t in range(0, 1620, 6)]
            chaps = [{"start": 60.0, "title": "Intro"}, {"start": 600.0, "title": "Drop Test"}]
            chunks_27 = rd.make_chunks(ctx, lines_27, [], chapters=chaps)
            self.assertEqual(len(chunks_27), 3)
            self.assertIn("Intro", chunks_27[0]["chapters"])
            self.assertIn("Drop Test", chunks_27[1]["chapters"])

            # 42-minute video -> 4 chunks
            lines_42 = [(float(t), f"text {t}", False) for t in range(0, 2520, 6)]
            chunks_42 = rd.make_chunks(ctx, lines_42, [])
            self.assertEqual(len(chunks_42), 4)

            # 3-hour video -> chunk_minutes (50m) -> ~4 chunks
            lines_3h = [(float(t), f"text {t}", False) for t in range(0, 10800, 6)]
            chunks_3h = rd.make_chunks(ctx, lines_3h, [])
            self.assertEqual(len(chunks_3h), 4)
        finally:
            ctx.logf.close()

    def test_chunk_prompt_adapts_stream_and_music_modes(self):
        ch = {"start": 0.0, "end": 600.0, "lines": ["[0:00:10] look at this"], "comments": [], "chapters": []}

        ctx_vid = self._ctx(was_live=False, strict_music=False)
        try:
            p_vid = rd.chunk_prompt(ctx_vid, ch, max_cands=6)
            self.assertIn("0-6 STRONGEST", p_vid)
            self.assertIn("stunt, failure/destruction", p_vid)
            self.assertIn("NOT brief sound effects", p_vid)
            self.assertNotIn("Quality over quantity", p_vid)
        finally:
            ctx_vid.logf.close()

        ctx_stream = self._ctx(was_live=True, strict_music=True)
        try:
            p_stream = rd.chunk_prompt(ctx_stream, ch, max_cands=5)
            self.assertIn("0-5 STRONGEST", p_stream)
            self.assertIn("driven by the creator", p_stream)
            self.assertIn("Set has_music_risk=true if there is any doubt", p_stream)
        finally:
            ctx_stream.logf.close()

    def test_filter_candidates_by_score_relaxation(self):
        cands = [
            {"start": 10, "end": 30, "score": 9},
            {"start": 50, "end": 70, "score": 7},
            {"start": 90, "end": 110, "score": 6},
            {"start": 130, "end": 150, "score": 6},
            {"start": 170, "end": 190, "score": 5},
            {"start": 210, "end": 230, "score": 4},
        ]
        # min_score=7 gives 2; min_keep=4 relaxes 7 -> 6 yielding 4 candidates
        kept = rd.filter_candidates_by_score(cands, min_score=7, min_keep=4, floor_score=5)
        self.assertEqual([c["score"] for c in kept], [9, 7, 6, 6])

        # min_keep=6 relaxes all the way to floor_score=5 (keeps 5, still drops score 4)
        kept2 = rd.filter_candidates_by_score(cands, min_score=7, min_keep=6, floor_score=5)
        self.assertEqual([c["score"] for c in kept2], [9, 7, 6, 6, 5])

    def test_dedupe_candidates(self):
        cands = [
            {"start": 100.0, "end": 130.0, "score": 7, "why": "weaker"},
            {"start": 105.0, "end": 135.0, "score": 9, "why": "stronger"},  # 25/30 = 83% overlap
            {"start": 200.0, "end": 230.0, "score": 8, "why": "distinct"},
        ]
        deduped = rd.dedupe_candidates(cands)
        self.assertEqual([c["why"] for c in deduped], ["stronger", "distinct"])

    def test_soft_vs_strict_music_filtering(self):
        # 10 lines spanning 0..60s; 1 line at t=12 has [Music] -> 10% in [0, 60]
        lines = [(float(i * 6), "[Music] rev" if i == 2 else "normal speech", i == 2) for i in range(10)]
        raw_cands = {
            "0": [
                {"start": 0.0, "end": 54.0, "score": 8, "why": "brief sfx", "has_music_risk": True, "on_topic": True},
                {"start": 10.0, "end": 16.0, "score": 9, "why": "mostly music", "has_music_risk": True, "on_topic": True},
            ]
        }
        # Non-strict mode: 10% music_captions keeps with -1 penalty; 100% music_captions is dropped
        ctx_soft = self._ctx(strict_music=False)
        try:
            out_soft = rd._filter_raw_candidates(ctx_soft, raw_cands, lines)
            self.assertEqual(len(out_soft), 1)
            self.assertEqual(out_soft[0]["score"], 7)
            self.assertTrue(out_soft[0]["soft_music_risk"])
            # Original dict in raw_cands must not be mutated
            self.assertEqual(raw_cands["0"][0]["score"], 8)
        finally:
            ctx_soft.logf.close()

        # Strict mode: both dropped
        ctx_strict = self._ctx(strict_music=True)
        try:
            out_strict = rd._filter_raw_candidates(ctx_strict, raw_cands, lines)
            self.assertEqual(out_strict, [])
        finally:
            ctx_strict.logf.close()

    def test_st_pick_short_video_and_hotspot_backfill(self):
        # 1) 27-min edited video with shouty lines across 3 chunks (timestamps = 4 mod 6 to match range(4, 1620, 6))
        ctx = self._ctx(vod_dur=1620, clips=6, mock_llm=True, run_id="test-short")
        try:
            entries = []
            for t in range(4, 1620, 6):
                txt = "bro no way!" if t in (124, 304, 652, 820, 1150, 1384) else f"talking {t}"
                entries.append((float(t), txt))
            _make_json3(ctx.run["fetch"]["json3"], entries)
            rd.st_pick(ctx)
            self.assertGreaterEqual(len(ctx.run["picks"]), 5)
            self.assertEqual(len(ctx.run["candidates_partial"]), 3)
        finally:
            ctx.logf.close()

        # 2) 3-hour VOD where only 1 hotspot window fires -> triggers bf_* backfill
        ctx_long = self._ctx(vod_dur=10800, clips=6, was_live=True, mock_llm=True, run_id="test-long")
        try:
            entries = []
            for t in range(4, 10800, 6):
                txt = "bro no way!" if t in (904, 3802, 6904, 9604) else f"talking {t}"
                entries.append((float(t), txt))
            _make_json3(ctx_long.run["fetch"]["json3"], entries)
            _make_info(ctx_long.run["fetch"]["info"], was_live=True, comments=[{"text": "15:00 insane", "like_count": 40}])
            rd.st_pick(ctx_long)
            bf_keys = [k for k in ctx_long.run["candidates_partial"] if str(k).startswith("bf_")]
            self.assertGreaterEqual(len(bf_keys), 1)
            self.assertGreaterEqual(len(ctx_long.run["picks"]), 3)
        finally:
            ctx_long.logf.close()

    def test_visual_prescore_client_fallback_and_min_keep(self):
        ctx = self._ctx(vod_dur=1800, clips=3, mock_llm=False)
        try:
            cands = [
                {"start": 10.0, "end": 40.0, "score": 9, "why": "c0"},
                {"start": 100.0, "end": 130.0, "score": 8, "why": "c1"},
                {"start": 200.0, "end": 230.0, "score": 8, "why": "c2"},
            ]

            def fake_direct_urls(_ctx, client):
                return [f"http://example.com/{client}.mp4"]

            def fake_subproc_run(cmd, **_kwargs):
                # Fail on 'default' client URL, succeed on 'visionos', and create dummy jpg outputs
                if any("default.mp4" in str(x) for x in cmd):
                    raise subprocess.CalledProcessError(8, cmd)
                out_path = cmd[-1]
                with open(out_path, "wb") as f:
                    f.write(b"\xff\xd8\xff\xe0dummyjpg")
                return subprocess.CompletedProcess(cmd, 0)

            scores = iter([{"visual_score": 2, "note": "low"}, {"visual_score": 8, "note": "good"}, {"visual_score": 9, "note": "great"}])

            with mock.patch.object(rd, "direct_urls", side_effect=fake_direct_urls), \
                 mock.patch.object(rd.subprocess, "run", side_effect=fake_subproc_run), \
                 mock.patch.object(ctx.llm, "chat_json", side_effect=lambda *_a, **_k: next(scores)):
                out = rd.visual_prescore_candidates(ctx, cands, max_check=3)

            # Should have fallen through to visionos and cached it in dl_urls
            self.assertIn("visionos", ctx.run.get("dl_urls", {}))
            self.assertNotIn("default", ctx.run.get("dl_urls", {}))
            # Because n_clips=3 and only 2 candidates had visual_score > 3, all 3 are retained
            self.assertEqual(len(out), 3)
            self.assertEqual([c["why"] for c in out], ["c2", "c1", "c0"])
        finally:
            ctx.logf.close()

    def test_st_pick_batches_pick_final_for_large_clip_count(self):
        ctx = self._ctx(vod_dur=3600, clips=18, mock_llm=False, run_id="test-batch")
        ctx.cfg["hotspot_mode"] = False
        ctx.cfg["visual_prescore"] = False
        try:
            # Build 24 non-overlapping candidates and seed them into candidates_partial
            raw_cands = []
            for i in range(24):
                s = float(30 + i * 120)
                raw_cands.append({
                    "start": s,
                    "end": s + 28.0,
                    "score": 9 - (i % 3),
                    "why": f"moment {i}",
                    "has_music_risk": False,
                    "on_topic": True,
                })
            # _ctx writes json3 starting at t=4; make_chunks produces 1 chunk starting at 4.0
            ctx.run["candidates_partial"] = {"4": raw_cands}

            final_calls = []

            def fake_chat_json(task, system, user_parts, validate, schema=None, mock_fn=None, max_tokens=None, reasoning_effort=None, temperature=None):
                if task == "pick_chunk":
                    return []
                self.assertEqual(task, "pick_final")
                final_calls.append({"prompt": user_parts, "max_tokens": max_tokens})
                # Return the top 6 items from the remaining pool (mock_fn generates valid JSON for batch_n items)
                return validate(mock_fn())

            with mock.patch.object(ctx.llm, "chat_json", side_effect=fake_chat_json):
                rd.st_pick(ctx)

            self.assertEqual(len(final_calls), 3)
            for fc in final_calls:
                self.assertIn("Choose the 6 BEST", fc["prompt"])
                self.assertEqual(fc["max_tokens"], 12000)
            self.assertEqual(len(ctx.run["picks"]), 18)
            # Verify all 18 picks are non-overlapping
            ordered = sorted(ctx.run["picks"], key=lambda p: p["start"])
            for a, b in zip(ordered, ordered[1:]):
                self.assertLessEqual(a["end"], b["start"])
        finally:
            ctx.logf.close()


if __name__ == "__main__":
    unittest.main()
