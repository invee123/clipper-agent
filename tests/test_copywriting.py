#!/usr/bin/env python3
"""Tests for copywriting upgrades: per-call temperature, adaptive voice, context grounding,
style guardrails, brainstorm-then-pick schema, and complementary thumbnail headlines."""
import argparse
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
sys.path.insert(0, BIN)

import llm as llmmod       # noqa: E402
import run_daily as rd     # noqa: E402
import thumbnails as TH    # noqa: E402


def _make_json3(path, entries):
    events = [{"tStartMs": int(t * 1000), "segs": [{"utf8": txt}]} for t, txt in entries]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"events": events}, f)


def _make_info(path, title="Test Video", channel="TestChannel", was_live=False, comments=None, tags=None):
    data = {
        "title": title,
        "channel": channel,
        "was_live": was_live,
        "live_status": "was_live" if was_live else "not_live",
        "comments": comments or [],
        "tags": tags or [],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


class CopywritingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _ctx(
        self,
        title="C8 Corvette Durability Test #1",
        channel="WhistlinDiesel",
        was_live=False,
        topic_name="C8 Corvette",
        tags=None,
        comments=None,
        chapters=None,
        transcript=None,
        mock_llm=False,
        run_id="copy-test",
    ):
        cfg = {
            "work_root": self.root,
            "output_root": os.path.join(self.root, "out"),
            "creators": [],
            "topic": {
                "name": topic_name,
                "any": False,
                "keywords": [topic_name.lower()],
                "exclude_keywords": [],
                "required_hashtags": ["#shorts"],
                "suggested_hashtags": ["#C8Corvette", "#WhistlinDiesel", "#Supercar"],
                "music_notes": "Avoid licensed music.",
            },
            "clip_min_s": 12,
            "clip_max_s": 45,
            "clip_target_s": 28,
            "include_creator_name": True,
            "llm": {
                "base_url": "http://127.0.0.1:8080/v1",
                "model": "test-model",
                "temperature": 0.4,
                "copy_temperature": 0.78,
                "thumb_temperature": 0.65,
                "judgment_reasoning_effort": "medium",
                "thumb_reasoning_effort": "low",
            },
        }
        ns = argparse.Namespace(
            cmd="retitle", run=run_id, new=False, manual=True, vod="vid12345678",
            streamer=None, topic=None, keywords=None, creator=None,
            clips=3, clips_per_hour=None, layout=None, any_length=False,
            min_minutes=None, max_age_days=None, mock_llm=mock_llm, force=False,
            today="2026-12-03",
        )
        ctx = rd.Ctx(cfg, ns)
        src_dir = os.path.join(ctx.wdir, "src")
        os.makedirs(src_dir, exist_ok=True)
        info_p = os.path.join(src_dir, "vid12345678.info.json")
        j3_p = os.path.join(src_dir, "vid12345678.en.json3")
        _make_info(info_p, title=title, channel=channel, was_live=was_live, comments=comments, tags=tags)
        _make_json3(j3_p, transcript or [(10.0, "we just ripped the mirror off with bare hands")])
        ctx.run["vod"] = {"id": "vid12345678", "title": title, "channel": channel, "duration": 600}
        ctx.run["fetch"] = {"json3": j3_p, "info": info_p, "comments": len(comments or []), "chapters": chapters or []}
        ctx.save()
        return ctx

    def test_llm_temperature_override_vs_default(self):
        client = llmmod.LLM({"base_url": "http://127.0.0.1:8080/v1", "model": "m", "temperature": 0.4, "retries": 1})
        posted = []

        class _FakeResp:
            status_code = 200
            text = ""

            def json(self):
                return {"choices": [{"message": {"content": '{"ok": true}'}}]}

        def fake_post(url, json=None, headers=None, timeout=None):
            posted.append(json)
            return _FakeResp()

        with mock.patch("llm.requests.post", side_effect=fake_post):
            client.chat_json("t1", "sys", "usr", lambda o: o)
            client.chat_json("t2", "sys", "usr", lambda o: o, temperature=0.82)

        self.assertEqual(posted[0]["temperature"], 0.4)
        self.assertEqual(posted[1]["temperature"], 0.82)

    def test_llm_truncated_reasoning_steps_down_and_retries_cleanly(self):
        cfg = {"base_url": "http://127.0.0.1:8080/v1", "model": "m", "temperature": 0.4, "retries": 3}
        client = llmmod.LLM(cfg)
        posted = []
        logs = []
        client.log = logs.append

        class _FakeResp:
            def __init__(self, payload):
                self.status_code = 200
                self.text = ""
                self._payload = payload

            def json(self):
                return self._payload

        responses = iter([
            _FakeResp({
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "content": "",
                        "reasoning_content": "Thinking about [0:00:43-0:01:10] and [0:05:00-0:05:30]...",
                    },
                }]
            }),
            _FakeResp({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": '{"clips": [1]}'},
                }]
            }),
        ])

        def fake_post(url, json=None, headers=None, timeout=None):
            posted.append(json)
            return next(responses)

        with mock.patch("llm.requests.post", side_effect=fake_post):
            out = client.chat_json("pick_final", "sys", "usr", lambda o: o, reasoning_effort="medium")

        self.assertEqual(out, {"clips": [1]})
        self.assertEqual(len(posted), 2)
        self.assertEqual(posted[0]["reasoning_effort"], "medium")
        self.assertEqual(posted[1]["reasoning_effort"], "low")
        self.assertEqual(len(posted[1]["messages"]), 2)
        self.assertNotIn("reasoning_effort", cfg)
        log_blob = "\n".join(logs)
        self.assertNotIn("Expecting ',' delimiter", log_blob)
        self.assertIn("stepping down reasoning_effort medium -> low", log_blob)

    def test_video_vibe_classification(self):
        c_auto = self._ctx(title="C8 Corvette Durability Test #1", channel="WhistlinDiesel", was_live=False, topic_name="C8 Corvette", run_id="vibe-auto")
        try:
            self.assertEqual(rd.video_vibe(c_auto), "deadpan_witty")
        finally:
            c_auto.logf.close()

        c_game = self._ctx(title="Beating Steam's Most Refunded Game", channel="Ludwig", was_live=False, topic_name="Trees Hate You", tags=["indie game", "rage"], run_id="vibe-game")
        try:
            self.assertEqual(rd.video_vibe(c_game), "high_energy_gaming")
        finally:
            c_game.logf.close()

        c_stream = self._ctx(title="Just Chatting Tonight", channel="Kai Cenat", was_live=True, topic_name="IRL", run_id="vibe-stream")
        try:
            self.assertEqual(rd.video_vibe(c_stream), "high_energy_gaming")
        finally:
            c_stream.logf.close()

    def test_clip_comments_filter_and_sort(self):
        tcs = [
            {"t": 5.0, "likes": 100, "text": "too early"},
            {"t": 45.0, "likes": 12, "text": "0:45 wild"},
            {"t": 55.0, "likes": 85, "text": "0:55 best part"},
            {"t": 130.0, "likes": 999, "text": "too late"},
        ]
        out = rd.clip_comments(tcs, {"start": 40.0, "end": 70.0}, pad=25.0, limit=5)
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].startswith("(85 likes)"))
        self.assertTrue(out[1].startswith("(12 likes)"))

    def test_ungrounded_terms_allows_modern_slang_and_story_but_blocks_hallucinations(self):
        ctx = self._ctx(
            chapters=[{"start": 0.0, "title": "Manhandling durability test"}],
            transcript=[(10.0, "I'm gonna grab the side mirror with my bare hands")],
        )
        try:
            lines = rd.transcript_lines(ctx.run["fetch"]["json3"])
            pick = {
                "start": 8.0,
                "end": 25.0,
                "story": "Tester rips the C8 mirror off bare-handed in seconds.",
                "why": "Instant durability fail.",
                "visual_note": "Host grinning while holding snapped mirror",
            }
            bad_ok = rd.ungrounded_terms(
                ctx,
                pick,
                lines,
                [
                    "He Couldn't Believe the Corvette Mirror Hangs By One Bolt",
                    "CHEVY QUALITY COOKED",
                    "Callout to every supercar owner: it hangs on by zero karma or pure ragebait? You wouldn't expect this.",
                ],
            )
            self.assertEqual(bad_ok, [])

            bad_halluc = rd.ungrounded_terms(
                ctx,
                pick,
                lines,
                ["Lamborghini Mirror Snapped In Fortnite", "NO WAY", "He crashed a Lamborghini."],
            )
            self.assertIn("lamborghini", bad_halluc)
            self.assertIn("fortnite", bad_halluc)
        finally:
            ctx.logf.close()

    def test_title_quality_issues_catches_literal_and_monotonous_openers(self):
        self.assertTrue(rd.title_quality_issues("WhistlinDiesel Said It Five Times", [], cname="WhistlinDiesel"))
        self.assertTrue(rd.title_quality_issues("WhistlinDiesel Felt Like a Chiropractor", [], cname="WhistlinDiesel"))
        taken_c = ["WhistlinDiesel Ran Over a Gate", "WhistlinDiesel Slammed It 30 Times"]
        self.assertTrue(rd.title_quality_issues("WhistlinDiesel Broke the Hinge", taken_c, cname="WhistlinDiesel"))
        self.assertFalse(rd.title_quality_issues("Never Take a Convertible Into a Car Wash", taken_c, cname="WhistlinDiesel"))
        taken_he = ["He Pressed E and Died", "He Knew the Tree Was Driving"]
        self.assertTrue(rd.title_quality_issues("He Found a Hidden Skip", taken_he, cname="Ludwig"))
        self.assertFalse(rd.title_quality_issues("How Ludwig Found the Hidden Skip", taken_he, cname="Ludwig"))

    def test_title_prompt_includes_rich_context_and_rotates_creator_name(self):
        ctx = self._ctx(
            chapters=[{"start": 0.0, "title": "Manhandling durability test"}],
            comments=[{"t": 15.0, "likes": 42, "text": "0:15 Chevy engineers crying rn"}],
        )
        try:
            lines = rd.transcript_lines(ctx.run["fetch"]["json3"])
            pick = {
                "start": 8.0,
                "end": 25.0,
                "story": "Rips mirror clean off with bare hands.",
                "why": "Shocking build quality failure.",
                "visual_note": "Holding detached mirror next to C8.",
            }
            p_text = rd.title_prompt(
                ctx,
                pick,
                lines,
                taken=["WhistlinDiesel Ran Over a Gate"],
                comments=rd.clip_comments([{"t": 15.0, "likes": 42, "text": "0:15 Chevy engineers crying rn"}], pick),
            )
            self.assertIn("Manhandling durability test", p_text)
            self.assertIn("Rips mirror clean off with bare hands.", p_text)
            self.assertIn("Shocking build quality failure.", p_text)
            self.assertIn("Holding detached mirror next to C8.", p_text)
            self.assertIn("Chevy engineers crying rn", p_text)
            self.assertIn("DEADPAN & WITTY", p_text)
            self.assertIn("SKIP WhistlinDiesel", p_text)
            self.assertIn("thumb_options", p_text)
        finally:
            ctx.logf.close()

    def test_title_picks_brainstorm_schema_retry_and_mock(self):
        # Mock mode exercises full schema without calling llama-swap
        ctx_m = self._ctx(mock_llm=True, run_id="tp-mock")
        try:
            lines = rd.transcript_lines(ctx_m.run["fetch"]["json3"])
            picks_m = [{
                "n": "01", "start": 8.0, "end": 25.0, "flash": None,
                "title": "Old Title", "hook": "OLD HOOK", "desc": "Old desc.",
                "tags": ["#shorts"], "story": "Ripped mirror off.", "why": "Crazy fail",
            }]
            rd.title_picks(ctx_m, picks_m, lines)
            self.assertEqual(picks_m[0]["titled"], "per_clip")
            self.assertIn("thumb_options", picks_m[0])
        finally:
            ctx_m.logf.close()

        # Live-client path (mocked chat_json): verifies temperature, retry on style/echo, and saved fields
        ctx = self._ctx(mock_llm=False, run_id="tp-live")
        try:
            lines = rd.transcript_lines(ctx.run["fetch"]["json3"])
            picks = [{
                "n": "01", "start": 8.0, "end": 25.0, "flash": None,
                "title": "Batch Title", "hook": "BATCH HOOK", "desc": "Batch desc.",
                "tags": ["#shorts"], "story": "Ripped mirror off.", "why": "Crazy fail",
            }]
            calls = []
            replies = iter([
                {
                    "core_angle": "literal",
                    "draft_titles": ["WhistlinDiesel Felt Like a Chiropractor"],
                    "title": "WhistlinDiesel Felt Like a Chiropractor",
                    "hook": "MIRROR FELL OFF",
                    "desc": "He pulled the mirror off.",
                    "thumb_options": ["MIRROR OFF", "BARE HANDS?!"],
                    "tags": ["#shorts", "#C8Corvette"],
                },
                {
                    "core_angle": "Chevy build quality folds instantly under bare hands.",
                    "draft_titles": [
                        "Chevy Build Quality Lasted Three Seconds",
                        "Never Pull on a Corvette Mirror?",
                        "How One Hand Ruined a Corvette",
                    ],
                    "title": "Chevy Build Quality Lasted Three Seconds?",
                    "hook": "DO NOT TRY THIS ON A C8",
                    "desc": "Zero tools, zero hesitation, mirror gone in one tug. Would you still trust Chevy build quality?",
                    "thumb_options": ["ZERO RESISTANCE", "CHEVY QUALITY", "ONE TUG"],
                    "tags": ["#shorts", "#C8Corvette", "#WhistlinDiesel"],
                },
            ])

            def fake_chat_json(task, system, user_parts, validate, schema=None, mock_fn=None, max_tokens=None, reasoning_effort=None, temperature=None):
                calls.append({"task": task, "temperature": temperature, "user": user_parts})
                return validate(next(replies))

            with mock.patch.object(ctx.llm, "chat_json", side_effect=fake_chat_json):
                rd.title_picks(ctx, picks, lines)

            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]["temperature"], 0.78)
            self.assertIn("literal transcript reporting", calls[1]["user"])
            self.assertEqual(picks[0]["title"], "Chevy Build Quality Lasted Three Seconds")
            self.assertEqual(picks[0]["title_note"], "Chevy Build Quality Lasted Three Seconds?")
            self.assertEqual(picks[0]["thumb_options"], ["ZERO RESISTANCE", "ONE TUG"])  # "CHEVY QUALITY" echoes title
            self.assertIn("Chevy build quality folds", picks[0]["copy_angle"])
        finally:
            ctx.logf.close()

    def test_thumbnail_echo_detection_and_selection_retry(self):
        self.assertTrue(TH.headline_echoes_title("WRONG PAPER", "WhistlinDiesel Got the Wrong Paper"))
        self.assertTrue(TH.headline_echoes_title("30 SLAMS", "WhistlinDiesel Slammed It 30 Times"))
        self.assertFalse(TH.headline_echoes_title("INSTANT REGRET", "WhistlinDiesel Slammed It 30 Times"))

        # derive_thumbnail_headline prefers non-echo thumb_options
        hl = TH.derive_thumbnail_headline(
            "WhistlinDiesel Slammed It 30 Times",
            hook="30 SLAMS NO DAMAGE",
            max_words=4,
            thumb_options=["30 SLAMS", "HINGE SNAPPED", "ZERO MERCY"],
        )
        self.assertEqual(hl, "HINGE SNAPPED")

        # 1-word headline accent formatting
        fg, _bg, _sz = TH._format_ass_headline("COOKED", accent_color="red")
        self.assertIn(TH.ASS_COLORS["red"], fg)

        # select_best_candidate rejects echoing headline and retries, and passes temperature only to llm.LLM
        fp = os.path.join(self.root, "cand_0.jpg")
        img = np.full((TH.OUT_H, TH.OUT_W, 3), 100, dtype=np.uint8)
        cv2.imwrite(fp, img)
        cands = [{"idx": 0, "t": 1.0, "path": fp, "faces": [], "heuristic_score": 80.0}]

        real_llm = llmmod.LLM({"base_url": "http://127.0.0.1:8080/v1", "model": "m", "retries": 2})
        posted_bodies = []
        raw_replies = iter([
            json.dumps({
                "best_index": 0, "composition": "full_scene", "focal_x": 50,
                "headline": "WRONG PAPER", "text_position": "bottom", "accent_color": "yellow", "reason": "literal",
            }),
            json.dumps({
                "best_index": 0, "composition": "full_scene", "focal_x": 50,
                "headline": "DYNO FAIL", "text_position": "bottom", "accent_color": "red", "reason": "punchy",
            }),
        ])

        class _FakeResp:
            status_code = 200
            text = ""

            def json(self_r):
                return {"choices": [{"message": {"content": next(raw_replies)}}]}

        def fake_post(url, json=None, headers=None, timeout=None):
            posted_bodies.append(json)
            return _FakeResp()

        with mock.patch("llm.requests.post", side_effect=fake_post):
            sel = TH.select_best_candidate(
                cands,
                title="WhistlinDiesel Got the Wrong Paper",
                hook="HE DIDN'T KNOW WHAT TO GET",
                desc="Dyno confusion.",
                story="Grabbed wrong paper for dyno sheets.",
                thumb_options=["WRONG PAPER", "DYNO FAIL"],
                llm_client=real_llm,
                llm_cfg={"thumb_temperature": 0.65, "thumb_reasoning_effort": "low"},
                sheet_path=os.path.join(self.root, "sheet.jpg"),
                log=lambda *a: None,
            )

        self.assertEqual(sel["headline"], "DYNO FAIL")
        self.assertEqual(len(posted_bodies), 2)
        self.assertEqual(posted_bodies[0]["temperature"], 0.65)
        self.assertEqual(posted_bodies[0]["reasoning_effort"], "low")


if __name__ == "__main__":
    unittest.main()
