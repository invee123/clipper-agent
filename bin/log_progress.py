#!/usr/bin/env python3
"""Human-readable progress and phase parser for Clipper Agent pipeline logs."""
import os
import re
import shlex

PIPELINE_PHASES = (
    {
        "key": "find_vod",
        "label": "Find video",
        "active_title": "Finding source video",
        "description": "Locates the YouTube video and loads its metadata.",
    },
    {
        "key": "fetch",
        "label": "Fetch data",
        "active_title": "Downloading transcript & audio",
        "description": "Pulls captions, comments, chapters, and audio to spot high-energy moments.",
    },
    {
        "key": "pick",
        "label": "Pick clips",
        "active_title": "Finding & writing the best clips",
        "description": "Scans the video with AI to select standout moments, tighten cuts, and write titles.",
    },
    {
        "key": "download",
        "label": "Download",
        "active_title": "Downloading clip sections",
        "description": "Downloads 1080p video sections from YouTube for each selected clip.",
    },
    {
        "key": "layout",
        "label": "Framing",
        "active_title": "Choosing vertical framing",
        "description": "Detects facecams and faces to choose the best 9:16 vertical crop per clip.",
    },
    {
        "key": "render",
        "label": "Render",
        "active_title": "Cutting, captioning & encoding",
        "description": "Cuts clips, transcribes speech with Whisper, burns captions, and encodes vertical Shorts.",
    },
    {
        "key": "qa",
        "label": "Quality check",
        "active_title": "Running visual quality checks",
        "description": "Inspects rendered clips with AI vision and re-renders if framing or caption issues appear.",
    },
    {
        "key": "thumbnail",
        "label": "Thumbnails",
        "active_title": "Creating Shorts thumbnails",
        "description": "Extracts candidate frames and styles high-contrast Shorts thumbnails.",
    },
    {
        "key": "deliver",
        "label": "Queue clips",
        "active_title": "Saving & queueing finished clips",
        "description": "Stages finished clips and adds them to your YouTube upload queue.",
    },
    {
        "key": "upload",
        "label": "Upload",
        "active_title": "Uploading to YouTube",
        "description": "Uploads finished Shorts and thumbnails to your connected YouTube channel.",
    },
)

STAGE_KEYS = [p["key"] for p in PIPELINE_PHASES]
STAGE_MAP = {p["key"]: p for p in PIPELINE_PHASES}

UTILITY_LABELS = {
    "check": ("Checking environment & local AI", "Checking ffmpeg, yt-dlp, cookies, and local LLM availability..."),
    "status": ("Loading run status", "Reading the saved run state from disk..."),
    "retitle": ("Rewriting clip titles & hooks", "Regenerating clip titles, hooks, and thumbnail headlines..."),
    "retrim": ("Re-trimming clip cuts & titles", "Adjusting clip boundaries and updating titles..."),
    "queue_status": ("Checking upload queue status", "Inspecting queued clips and daily Pacific-Time quota..."),
    "enqueue": ("Adding clips to upload queue", "Staging rendered clips into the YouTube upload queue..."),
    "yt_auth": ("Connecting YouTube account", "Waiting for Google OAuth authorization..."),
    "yt_status": ("Checking YouTube connection", "Verifying connected YouTube channel status..."),
    "render_example": ("Rendering example clips", "Rendering test clips from the selected JSON file..."),
    "cookies": ("Exporting YouTube cookies", "Reading YouTube cookies from browser..."),
    "doctor": ("Diagnosing YouTube & proxy setup", "Running environment, cookie, and yt-dlp diagnostics..."),
}

_TS_RE = re.compile(r"^(\d{2}:\d{2}:\d{2})\s+(.*)$")
_RUN_RE = re.compile(r"\bRUN (\S+) vod=(\S+) (new|resumed)\b")
_STAGE_START_RE = re.compile(r"^== ([a-z_]+) \(([^)]+)\)$")
_STAGE_DONE_RE = re.compile(r"^== ([a-z_]+) done in (\d+)s$")
_UPLOAD_SKIP_RE = re.compile(r"^== upload skipped\b(.*)$")
_TOPIC_RE = re.compile(r"^inferred topic:\s*(.+?)\s*\(")
_TRANSCRIPT_FETCH_RE = re.compile(r"^transcript\s+\S+,\s*(\d+)\s+comments?,\s*(\d+)\s+chapters?")
_LIVE_CHAT_RE = re.compile(r"^live chat:\s*(\d+)\s+messages")
_AUDIO_ENERGY_RE = re.compile(r"^audio energy:.*?(\d+)\s+loud spikes")
_PICK_LINES_RE = re.compile(r"^(\d+)\s+transcript lines,\s*(\d+)\s+timestamped comments")
_HOTSPOT_RE = re.compile(r"^hotspot mode:\s*scanning\s+(\d+)\s+high-signal windows")
_CHUNK_RE = re.compile(r"^(chunk|backfill)\s+(\d+)/(\d+)\s+(\S+)")
_USABLE_CANDS_RE = re.compile(r"^(\d+)\s+usable candidates")
_TRIM_CLIP_RE = re.compile(r"^trim\s+(\d+)\s+.*?\(([\d.]+)s\)")
_TITLE_RETRY_RE = re.compile(r"^title\s+(\d+):\s*(.+?retrying once)$")
_TITLE_DONE_RE = re.compile(r"^title\s+(\d+)\s+\d+:\d+:\d+\s+'(.+?)'\s+/")
_PLANNED_SUMMARY_RE = re.compile(r"^(\d{2})\s+\d+:\d+:\d+-\d+:\d+:\d+\s+flash=")
_DL_START_RE = re.compile(r"^(\d{2}):\s+downloading\s+(\S+-\S+)")
_DL_SECTION_RE = re.compile(r"^section\s+sec_(\d+)_\S+\.mkv\b")
_LAYOUT_MODE_RE = re.compile(r"^layout mode:\s*(\S+)")
_LAYOUT_ATTEMPT_RE = re.compile(r"^\[layout\]\s+attempt\s+(\d+):")
_LAYOUT_CLIP_RE = re.compile(r"^(\d{2}):\s+(?:layout=(\S+)|avatar cam=)")
_RENDER_START_RE = re.compile(r"^render\s+(\d{2})\s+(.+)$")
_CUTTING_RE = re.compile(r"^cutting\s+(\d{2})$")
_JUMPCUT_RE = re.compile(r"^jump-cut silence:.*?saved\s+([\d.]+s)")
_TRANSCRIBING_RE = re.compile(r"^transcribing\s+(\d{2})\.\.\.$")
_WHISPER_RE = re.compile(r"^whisper backend:\s*(\S+),\s*(\d+)\s+words")
_RENDERING_RE = re.compile(r"^rendering\s+(\d{2})\s+'(.+?)'\s+([\d.]+s)\s+layout=(\S+)")
_SKIP_RENDER_RE = re.compile(r"^exists,\s+skipping render:")
_QA_PASS_RE = re.compile(r"^qa\s+(\d{2})(?:\s+\(2nd\))?:\s+spec=(\S+)\s+vision=pass")
_QA_FLAG_RE = re.compile(r"^qa\s+(\d{2}):\s+spec=.*?\bvision=\[")
_QA_RERENDER_RE = re.compile(r"^(\d{2}):\s+re-rendering with layout\s+(\S+)")
_THUMB_START_RE = re.compile(r"^thumbnail\s+(\d{2})\s+'(.+?)'\s+\(mode=(\S+)\)")
_THUMB_QUEUE_START_RE = re.compile(r"^thumbnail\s+\[([^\]]+)\]\s*(.*?)\s*\(mode=(\S+)\)$")
_THUMB_QA_RETRY_RE = re.compile(r"^\[qa_thumbnail\]\s+attempt\s+(\d+):")
_THUMB_SAVED_RE = re.compile(r"^saved\s+(.+?\.jpg)\b(.*)$")
_THUMB_TEXT_RE = re.compile(r"""text=(['"])(.*?)\1""")
_THUMB_QUEUE_FAIL_RE = re.compile(r"^thumbnail failed for \[([^\]]+)\]:\s*(.+)$")
_QUEUE_SYNC_RE = re.compile(r"^upload queue:\s*\+(\d+)\s+added,\s*(\d+)\s+updated\s*\((\d+)\s+pending")
_CLIPS_DELIVERED_RE = re.compile(r"^Clips:\s*(\d+)$")
_DRAIN_BATCH_RE = re.compile(r"^draining batch\s+(\S+):\s*(\d+)\s+clip\(s\)")
_DRY_RUN_BATCH_RE = re.compile(r"^queue dry-run:\s*(\d+)\s+clip\(s\)")
_UPLOAD_ITEM_START_RE = re.compile(r"""^uploading\s+\[([^\]]+)\]\s+\(([^)]+)\):\s*(['"])(.*)\3$""")
_UPLOAD_PCT_RE = re.compile(r"^uploaded\s+([\d.]+)/([\d.]+)\s+MB\s+\((\d+)%\)$")
_UPLOAD_WAIT_PROC_RE = re.compile(r"^waiting for YouTube processing")
_UPLOAD_THUMB_SET_RE = re.compile(r"^thumbnail set for \[([^\]]+)\]")
_UPLOAD_ITEM_DONE_RE = re.compile(r"^uploaded\s+\[([^\]]+)\]\s*->\s*(\S+)")
_SEARCH_CREATOR_RE = re.compile(r"^searching\s+(.+?)\s+for an unused\s+(.+)$")
_FALLBACK_CREATOR_RE = re.compile(r"^fallback:\s+searching\s+(.+)$")
_KEEP_VOD_RE = re.compile(r"^find_vod keeps saved vod\s+(\S+)$")
_SWAP_MODEL_RE = re.compile(r"^other model loaded\s+\(([^)]+)\);\s+first request will swap to\s+(\S+)")
_LOAD_MODEL_RE = re.compile(r"^(\S+)\s+will load on the first request")


def format_duration_human(secs):
    """Format integer seconds into a concise human-readable duration."""
    if secs is None:
        return ""
    try:
        total = max(0, int(round(float(secs))))
    except (TypeError, ValueError):
        return ""
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _pipeline_args_from_inputs(argv, cmd_display):
    """Extract CLI arguments after run.sh or run_daily.py."""
    if argv:
        parts = [str(x) for x in argv]
        for i, part in enumerate(parts):
            if os.path.basename(part) in ("run.sh", "run_daily.py"):
                return parts[i + 1:]
        return parts
    if cmd_display:
        try:
            parts = shlex.split(cmd_display)
        except ValueError:
            parts = cmd_display.split()
        for i, part in enumerate(parts):
            if os.path.basename(part) in ("run.sh", "run_daily.py"):
                return parts[i + 1:]
        return parts
    return []


def _parse_cmd_meta(argv, cmd_display):
    """Extract command name, --clips N, and --upload-dry-run from CLI args."""
    args = _pipeline_args_from_inputs(argv, cmd_display)
    cmd = ""
    expected_clips = None
    dry_run = False
    i = 0
    while i < len(args):
        tok = args[i]
        if not cmd and not tok.startswith("-"):
            cmd = tok
        elif tok == "--clips" and i + 1 < len(args):
            try:
                val = int(args[i + 1])
                if val > 0:
                    expected_clips = val
            except (TypeError, ValueError):
                pass
            i += 1
        elif tok.startswith("--clips="):
            try:
                val = int(tok.split("=", 1)[1])
                if val > 0:
                    expected_clips = val
            except (TypeError, ValueError):
                pass
        elif tok == "--upload-dry-run":
            dry_run = True
        i += 1
    return cmd, expected_clips, dry_run


def _make_phase_entry(key, status="pending"):
    meta = STAGE_MAP[key]
    return {
        "key": key,
        "label": meta["label"],
        "active_title": meta["active_title"],
        "description": meta["description"],
        "status": status,
        "duration_s": None,
        "resumed": False,
        "detail": "",
    }


class LogProgressTracker:
    """Incremental parser turning Clipper Agent log lines into human-readable phase snapshots."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.mode = "idle"
        self.cmd = ""
        self.dry_run = False
        self.run_id = ""
        self.vod_id = ""
        self.run_mode = ""
        self.topic = ""
        self.expected_clips = None
        self.clips_planned = None
        self.clips_downloaded = 0

        self.stages_order = []
        self.stages = {}
        self.active_stage = None
        self.first_stage_seen = False

        self.headline = "Ready to clip"
        self.current_action = "Paste a YouTube URL or describe a video to start."
        self.substep = None
        self.stage_frac = 0.0

        self.chunk_cur = 0
        self.chunk_total = 0
        self.visual_scores = 0
        self.trimmed_done = 0
        self.titled_done = 0
        self.pick_planned_seen = set()

        self.dl_started = 0
        self.dl_done = 0
        self.dl_cur_clip = ""

        self.layout_done = 0

        self.render_done = 0
        self.render_cur_clip = ""
        self.render_cur_title = ""

        self.qa_done = 0
        self.qa_seen = set()

        self.thumb_done = 0
        self.thumb_cur_clip = ""

        self.upload_total = None
        self.upload_started = 0
        self.upload_done = 0
        self.upload_cur_title = ""
        self.upload_pct = None

        self.tq_started = 0
        self.tq_done = 0
        self.tq_cur_title = ""

        self.events = []
        self.issues = []
        self.error = ""
        self.stopped_by_user = False

    def _init_pipeline(self, stage_keys):
        self.mode = "pipeline"
        self.stages_order = list(stage_keys)
        self.stages = {k: _make_phase_entry(k) for k in self.stages_order}

    def start(self, argv=None, cmd_display="", run_identity=None):
        self.reset()
        cmd, expected_clips, dry_run = _parse_cmd_meta(argv, cmd_display)
        self.cmd = cmd or "all"
        self.expected_clips = expected_clips
        self.dry_run = dry_run

        if isinstance(run_identity, dict):
            self.run_id = str(run_identity.get("run_id") or "")
            self.vod_id = str(run_identity.get("vod_id") or "")
            self.run_mode = str(run_identity.get("mode") or "")

        if self.cmd == "all":
            self._init_pipeline(STAGE_KEYS)
            self.headline = "Starting clipping pipeline"
            self.current_action = "Initializing run and preparing environment..."
        elif self.cmd in STAGE_MAP:
            self._init_pipeline([self.cmd])
            self.headline = STAGE_MAP[self.cmd]["active_title"]
            self.current_action = STAGE_MAP[self.cmd]["description"]
        elif self.cmd == "upload_queue":
            self.mode = "upload_queue"
            self.headline = "Previewing upload queue" if self.dry_run else "Uploading queued Shorts"
            self.current_action = "Checking upload queue and daily YouTube quota..."
        elif self.cmd == "thumbnail_queue":
            self.mode = "thumbnail_queue"
            self.headline = "Generating queue thumbnails"
            self.current_action = "Scanning queued clips missing thumbnails..."
        else:
            self.mode = "utility"
            title, desc = UTILITY_LABELS.get(
                self.cmd,
                (f"Running {self.cmd}", f"Executing {self.cmd}..."),
            )
            self.headline = title
            self.current_action = desc

    def _add_event(self, ts, tone, text):
        clean = str(text or "").strip()
        if not clean:
            return
        if self.events and self.events[-1]["text"] == clean:
            return
        self.events.append({"ts": ts or "", "tone": tone, "text": clean})
        if len(self.events) > 25:
            del self.events[: len(self.events) - 25]

    def _add_issue(self, text):
        clean = str(text or "").strip()
        if clean and clean not in self.issues:
            self.issues.append(clean)

    def _target_clips(self):
        return self.clips_planned or self.expected_clips

    def _active_clip_total(self):
        if self.clips_downloaded > 0:
            return self.clips_downloaded
        if self.dl_done > 0:
            return self.dl_done
        return self._target_clips()

    def _make_substep(self, label, current, total=None, percent=None, text=None):
        if percent is None and total and total > 0 and current is not None:
            percent = max(0, min(100, int(round((current / total) * 100))))
        if text is None:
            if total and current is not None:
                text = f"{current}/{total}"
            elif current is not None:
                text = str(current)
            else:
                text = ""
        return {
            "label": label,
            "current": current,
            "total": total,
            "percent": percent,
            "text": text,
        }

    def _ensure_stage_registered(self, stage):
        if stage not in STAGE_MAP:
            return False
        if self.mode == "idle":
            self._init_pipeline(STAGE_KEYS)
        if stage not in self.stages:
            self.stages_order.append(stage)
            self.stages[stage] = _make_phase_entry(stage)
        return True

    def _stage_done_summary(self, stage, duration_s):
        dur = format_duration_human(duration_s)
        dur_part = f" ({dur})" if dur else ""
        if stage == "pick" and self.clips_planned:
            return f"Picked and titled {self.clips_planned} clip(s){dur_part}"
        if stage == "download" and self.dl_done:
            return f"Downloaded {self.dl_done} clip section(s){dur_part}"
        if stage == "render" and self.render_done:
            return f"Rendered {self.render_done} Short(s){dur_part}"
        if stage == "qa" and self.qa_done:
            return f"Verified {self.qa_done} clip(s) in quality check{dur_part}"
        if stage == "thumbnail" and self.thumb_done:
            return f"Created {self.thumb_done} thumbnail(s){dur_part}"
        label = STAGE_MAP[stage]["label"] if stage in STAGE_MAP else stage
        return f"Finished {label}{dur_part}"

    def feed(self, raw_line):
        if raw_line is None:
            return
        try:
            text = str(raw_line).rstrip("\r\n")
            if "\r" in text:
                text = text.split("\r")[-1]
            stripped = text.strip()
            if not stripped:
                return
            if stripped.startswith("Fetching ") and "%" in stripped:
                return

            ts = ""
            m_ts = _TS_RE.match(stripped)
            if m_ts:
                ts = m_ts.group(1)
                msg = m_ts.group(2).strip()
            else:
                msg = stripped

            if msg == "[gui] Process terminated by user.":
                self.stopped_by_user = True
                self.current_action = "Run stopped by user."
                self._add_event(ts, "warn", "Process stopped by user")
                return

            if msg.startswith("[gui] Started "):
                m_run = _RUN_RE.search(msg)
                if m_run:
                    self.run_id, self.vod_id, self.run_mode = m_run.group(1), m_run.group(2), m_run.group(3)
                return

            if msg.startswith("RESULT "):
                return

            m_run = _RUN_RE.match(msg)
            if m_run:
                self.run_id, self.vod_id, self.run_mode = m_run.group(1), m_run.group(2), m_run.group(3)
                return

            if msg.startswith("FAILED:"):
                err = msg[7:].strip() or "Pipeline failed"
                self.error = err
                self.current_action = err
                if self.active_stage and self.active_stage in self.stages:
                    self.stages[self.active_stage]["status"] = "failed"
                    self.stages[self.active_stage]["detail"] = err
                self._add_event(ts, "error", f"Failed: {err}")
                return

            if msg.startswith("ISSUE:"):
                issue_txt = msg[6:].strip()
                self._add_issue(issue_txt)
                self._add_event(ts, "warn", issue_txt)
                return

            m_skip = _UPLOAD_SKIP_RE.match(msg)
            if m_skip:
                if self.mode == "idle":
                    self._init_pipeline(STAGE_KEYS)
                if "upload" in self.stages:
                    self.stages["upload"]["status"] = "skipped"
                    self.stages["upload"]["detail"] = "Auto-upload is off — clips are saved in your Upload Queue."
                self.active_stage = None
                self.substep = None
                self._add_event(ts, "info", "Skipped auto-upload (clips saved in Upload Queue)")
                return

            m_st = _STAGE_START_RE.match(msg)
            if m_st:
                stage, rid = m_st.group(1), m_st.group(2)
                if rid and not self.run_id:
                    self.run_id = rid
                if self._ensure_stage_registered(stage):
                    if not self.first_stage_seen:
                        self.first_stage_seen = True
                        idx = self.stages_order.index(stage)
                        for prev_key in self.stages_order[:idx]:
                            if self.stages[prev_key]["status"] == "pending":
                                self.stages[prev_key]["status"] = "done"
                                self.stages[prev_key]["resumed"] = True
                                self.stages[prev_key]["detail"] = "Completed in earlier run"
                    if self.active_stage and self.active_stage != stage:
                        prev = self.stages.get(self.active_stage)
                        if prev and prev["status"] == "active":
                            prev["status"] = "done"
                    self.active_stage = stage
                    self.stages[stage]["status"] = "active"
                    self.stage_frac = 0.05
                    self.substep = None
                    meta = STAGE_MAP[stage]
                    self.headline = meta["active_title"]
                    self.current_action = meta["description"]
                    self._add_event(ts, "info", f"Started {meta['label']}")
                return

            m_done = _STAGE_DONE_RE.match(msg)
            if m_done:
                stage = m_done.group(1)
                dur_s = int(m_done.group(2))
                if self._ensure_stage_registered(stage):
                    self.stages[stage]["status"] = "done"
                    self.stages[stage]["duration_s"] = dur_s
                    if stage == "download" and self.dl_done > 0:
                        self.clips_downloaded = self.dl_done
                    if self.active_stage == stage:
                        self.active_stage = None
                        self.stage_frac = 0.0
                        self.substep = None
                    summary = self._stage_done_summary(stage, dur_s)
                    self.stages[stage]["detail"] = summary
                    self._add_event(ts, "ok", summary)
                return

            m_topic = _TOPIC_RE.match(msg)
            if m_topic:
                self.topic = m_topic.group(1).strip()
                self.current_action = f"Detected video topic: {self.topic}"
                self._add_event(ts, "info", f"Detected topic: {self.topic}")
                return

            m_swap = _SWAP_MODEL_RE.match(msg)
            if m_swap:
                self.current_action = f"Swapping local AI model to {m_swap.group(2)} (may take a moment)..."
                return

            m_load = _LOAD_MODEL_RE.match(msg)
            if m_load:
                self.current_action = f"Loading local AI model ({m_load.group(1)}) into memory..."
                return

            # Stage-specific & mode-specific parsing
            if self.mode == "upload_queue" or self.active_stage == "upload":
                if self._feed_upload_line(ts, msg):
                    return

            if self.mode == "thumbnail_queue":
                if self._feed_thumb_queue_line(ts, msg):
                    return

            if self.active_stage == "find_vod":
                self._feed_find_vod(ts, msg)
            elif self.active_stage == "fetch":
                self._feed_fetch(ts, msg)
            elif self.active_stage == "pick" or self.cmd in ("retrim", "retitle"):
                self._feed_pick(ts, msg)
            elif self.active_stage == "download":
                self._feed_download(ts, msg)
            elif self.active_stage == "layout":
                self._feed_layout(ts, msg)
            elif self.active_stage == "render":
                self._feed_render(ts, msg)
            elif self.active_stage == "qa":
                self._feed_qa(ts, msg)
            elif self.active_stage == "thumbnail":
                self._feed_thumbnail(ts, msg)
            elif self.active_stage == "deliver":
                self._feed_deliver(ts, msg)
        except Exception:
            # Never let progress parsing break log ingestion.
            return

    def _feed_find_vod(self, ts, msg):
        m_s = _SEARCH_CREATOR_RE.match(msg)
        if m_s:
            self.current_action = f"Searching {m_s.group(1)} for an unused {m_s.group(2)}..."
            self.stage_frac = 0.35
            return
        m_fb = _FALLBACK_CREATOR_RE.match(msg)
        if m_fb:
            self.current_action = f"Checking fallback creator {m_fb.group(1)}..."
            self.stage_frac = 0.55
            return
        m_keep = _KEEP_VOD_RE.match(msg)
        if m_keep:
            self.vod_id = m_keep.group(1)
            self.current_action = f"Keeping previously selected video ({self.vod_id})."
            self.stage_frac = 0.85
            return
        if msg.startswith("$ yt-dlp") and "--skip-download" in msg:
            self.current_action = "Loading source video metadata from YouTube..."
            self.stage_frac = 0.65

    def _feed_fetch(self, ts, msg):
        if msg.startswith("$ yt-dlp") and "--write-auto-subs" in msg:
            self.current_action = "Fetching captions, video info, and comments from YouTube..."
            self.stage_frac = 0.25
            return
        m_tr = _TRANSCRIPT_FETCH_RE.match(msg)
        if m_tr:
            comments, chapters = m_tr.group(1), m_tr.group(2)
            self.current_action = f"Downloaded transcript ({comments} comments, {chapters} chapters) — analyzing audio energy..."
            self.stage_frac = 0.55
            self._add_event(ts, "info", f"Loaded transcript, {comments} comments, {chapters} chapters")
            return
        m_lc = _LIVE_CHAT_RE.match(msg)
        if m_lc:
            self.current_action = f"Loaded {m_lc.group(1)} live chat messages — downloading audio track..."
            self.stage_frac = 0.65
            return
        if msg.startswith("$ yt-dlp") and "worstaudio" in msg:
            self.current_action = "Downloading lightweight audio to detect volume spikes..."
            self.stage_frac = 0.72
            return
        m_ae = _AUDIO_ENERGY_RE.match(msg)
        if m_ae:
            spikes = m_ae.group(1)
            self.current_action = f"Analyzed audio energy ({spikes} loud moment spikes found)."
            self.stage_frac = 0.92

    def _feed_pick(self, ts, msg):
        m_lines = _PICK_LINES_RE.match(msg)
        if m_lines:
            self.current_action = f"Preparing {m_lines.group(1)} transcript lines & {m_lines.group(2)} timestamped comments for AI..."
            self.stage_frac = 0.08
            return
        m_hs = _HOTSPOT_RE.match(msg)
        if m_hs:
            self.current_action = f"Focusing on {m_hs.group(1)} high-energy windows across the video..."
            self._add_event(ts, "info", f"Scanning {m_hs.group(1)} high-energy windows")
            return
        m_ch = _CHUNK_RE.match(msg)
        if m_ch:
            kind, cur, total, rng = m_ch.group(1), int(m_ch.group(2)), int(m_ch.group(3)), m_ch.group(4)
            self.chunk_cur, self.chunk_total = cur, total
            label = "Scanning extra sections" if kind == "backfill" else "Scanning transcript"
            self.substep = self._make_substep(label, cur, total, text=f"Section {cur}/{total}")
            self.stage_frac = 0.10 + (0.25 * (cur / max(1, total)))
            self.current_action = f"Scanning transcript section {cur} of {total} ({rng}) with AI..."
            return
        if msg.startswith("[visual_score] ok"):
            self.visual_scores += 1
            self.substep = self._make_substep(
                "Visual check", self.visual_scores, None, text=f"{self.visual_scores} checked"
            )
            self.stage_frac = min(0.50, 0.35 + 0.02 * self.visual_scores)
            self.current_action = f"Visually inspecting candidate moments with AI ({self.visual_scores} checked)..."
            return
        m_uc = _USABLE_CANDS_RE.match(msg)
        if m_uc:
            n = int(m_uc.group(1))
            self.stage_frac = 0.52
            self.substep = self._make_substep("Choosing final clips", None, None, text=f"{n} candidates")
            self.current_action = f"Found {n} usable candidates — choosing the best final clips with AI..."
            self._add_event(ts, "info", f"Found {n} candidate moments")
            return
        if msg.startswith("[pick_final] ok"):
            self.stage_frac = 0.60
            self.substep = self._make_substep("Trimming cuts", 0, self._target_clips(), percent=0)
            self.current_action = "Final moments chosen — tightening start and end cuts with AI..."
            self._add_event(ts, "info", "Selected final moments; tightening cuts")
            return
        m_tr = _TRIM_CLIP_RE.match(msg)
        if m_tr:
            clip_n, dur = m_tr.group(1), m_tr.group(2)
            self.trimmed_done += 1
            total = self._target_clips()
            frac = min(1.0, self.trimmed_done / total) if total else 0.5
            self.stage_frac = 0.60 + 0.20 * frac
            self.substep = self._make_substep("Trimming cuts", self.trimmed_done, total)
            self.current_action = f"Trimmed clip {clip_n} ({dur}s) — tightening clip boundaries..."
            return
        m_tret = _TITLE_RETRY_RE.match(msg)
        if m_tret:
            self.current_action = f"Refining title for clip {m_tret.group(1)} for accuracy..."
            return
        m_tit = _TITLE_DONE_RE.match(msg)
        if m_tit:
            clip_n, title = m_tit.group(1), m_tit.group(2)
            self.titled_done += 1
            total = self._target_clips()
            frac = min(1.0, self.titled_done / total) if total else 0.5
            self.stage_frac = 0.80 + 0.16 * frac
            self.substep = self._make_substep("Writing titles", self.titled_done, total)
            self.current_action = f'Wrote title for clip {clip_n}: "{title}"'
            return
        m_sum = _PLANNED_SUMMARY_RE.match(msg)
        if m_sum:
            self.pick_planned_seen.add(m_sum.group(1))
            self.clips_planned = len(self.pick_planned_seen)

    def _feed_download(self, ts, msg):
        m_dl = _DL_START_RE.match(msg)
        if m_dl:
            clip_n, rng = m_dl.group(1), m_dl.group(2)
            self.dl_cur_clip = clip_n
            self.dl_started += 1
            total = self._target_clips()
            self.substep = self._make_substep(
                "Downloading clips",
                min(self.dl_started, total) if total else self.dl_started,
                total,
            )
            self.stage_frac = min(0.95, max(0.08, (self.dl_done + 0.25) / total)) if total else 0.35
            self.current_action = f"Downloading video section for clip {clip_n} ({rng})..."
            return
        if "direct grab via" in msg and "failed:" in msg or "--download-sections via" in msg and "failed:" in msg:
            clip_lbl = f" for clip {self.dl_cur_clip}" if self.dl_cur_clip else ""
            self.current_action = f"YouTube rejected default stream{clip_lbl} — retrying with fallback client..."
            return
        m_sec = _DL_SECTION_RE.match(msg)
        if m_sec:
            clip_n = m_sec.group(1)
            self.dl_done += 1
            total = self._target_clips()
            self.substep = self._make_substep("Downloading clips", self.dl_done, total)
            self.stage_frac = min(0.98, self.dl_done / total) if total else 0.8
            self.current_action = f"Downloaded section for clip {clip_n}."

    def _feed_layout(self, ts, msg):
        m_lm = _LAYOUT_MODE_RE.match(msg)
        if m_lm:
            self.current_action = f"Analyzing facecams and vertical crop ({m_lm.group(1)} mode)..."
            self.stage_frac = 0.08
            return
        m_la = _LAYOUT_ATTEMPT_RE.match(msg)
        if m_la:
            self.current_action = f"Retrying AI framing check (attempt {m_la.group(1)})..."
            return
        m_lc = _LAYOUT_CLIP_RE.match(msg)
        if m_lc:
            clip_n = m_lc.group(1)
            lay = m_lc.group(2) or "avatar"
            self.layout_done += 1
            total = self._active_clip_total()
            self.substep = self._make_substep("Framing clips", self.layout_done, total)
            self.stage_frac = min(0.96, self.layout_done / total) if total else 0.5
            self.current_action = f"Selected {lay} framing for clip {clip_n}."

    def _feed_render(self, ts, msg):
        m_rs = _RENDER_START_RE.match(msg)
        if m_rs:
            clip_n, title = m_rs.group(1), m_rs.group(2).strip()
            self.render_cur_clip = clip_n
            self.render_cur_title = title
            total = self._active_clip_total()
            cur = min(self.render_done + 1, total) if total else self.render_done + 1
            self.substep = self._make_substep("Rendering clips", cur, total)
            self.stage_frac = min(0.94, max(0.06, (self.render_done + 0.1) / total)) if total else 0.2
            self.current_action = f'Starting clip {clip_n}: "{title}"'
            return
        m_cut = _CUTTING_RE.match(msg)
        if m_cut:
            self.current_action = f"Cutting clip {m_cut.group(1)} from downloaded video..."
            return
        m_jc = _JUMPCUT_RE.match(msg)
        if m_jc:
            clip_lbl = f" clip {self.render_cur_clip}" if self.render_cur_clip else ""
            self.current_action = f"Trimmed {m_jc.group(1)} of silence from{clip_lbl}."
            return
        m_tr = _TRANSCRIBING_RE.match(msg)
        if m_tr:
            self.current_action = f"Transcribing speech for clip {m_tr.group(1)} with Whisper..."
            total = self._active_clip_total()
            if total:
                self.stage_frac = min(0.95, (self.render_done + 0.45) / total)
            return
        m_wh = _WHISPER_RE.match(msg)
        if m_wh:
            clip_lbl = f" clip {self.render_cur_clip}" if self.render_cur_clip else ""
            self.current_action = f"Transcribed {m_wh.group(2)} words for{clip_lbl} — burning captions & encoding..."
            total = self._active_clip_total()
            if total:
                self.stage_frac = min(0.96, (self.render_done + 0.70) / total)
            return
        m_ren = _RENDERING_RE.match(msg)
        if m_ren:
            clip_n, title, dur, lay = m_ren.group(1), m_ren.group(2), m_ren.group(3), m_ren.group(4)
            self.render_done += 1
            total = self._active_clip_total()
            self.substep = self._make_substep("Rendering clips", self.render_done, total)
            self.stage_frac = min(0.98, self.render_done / total) if total else 0.85
            self.current_action = f'Encoding clip {clip_n}: "{title}" ({dur}, {lay} layout)...'
            return
        if _SKIP_RENDER_RE.match(msg):
            self.render_done += 1
            total = self._active_clip_total()
            self.substep = self._make_substep("Rendering clips", self.render_done, total)

    def _feed_qa(self, ts, msg):
        m_pass = _QA_PASS_RE.match(msg)
        if m_pass:
            clip_n = m_pass.group(1)
            is_second = "(2nd)" in msg
            if clip_n not in self.qa_seen:
                self.qa_seen.add(clip_n)
                self.qa_done += 1
            total = self._active_clip_total()
            self.substep = self._make_substep("Quality checks", self.qa_done, total)
            self.stage_frac = min(0.98, self.qa_done / total) if total else 0.6
            if is_second:
                self.current_action = f"Clip {clip_n} passed quality check after re-render."
                self._add_event(ts, "ok", f"Clip {clip_n} passed QA after re-render")
            else:
                self.current_action = f"Clip {clip_n} passed quality check."
            return
        m_flag = _QA_FLAG_RE.match(msg)
        if m_flag:
            clip_n = m_flag.group(1)
            self.current_action = f"Quality check flagged an issue on clip {clip_n} — re-rendering..."
            return
        m_reren = _QA_RERENDER_RE.match(msg)
        if m_reren:
            clip_n, lay = m_reren.group(1), m_reren.group(2)
            self.current_action = f"Re-rendering clip {clip_n} with {lay} layout to fix QA issue..."
            self._add_event(ts, "warn", f"Re-rendering clip {clip_n} with {lay} layout")

    def _feed_thumbnail(self, ts, msg):
        m_ts = _THUMB_START_RE.match(msg)
        if m_ts:
            clip_n, title = m_ts.group(1), m_ts.group(2)
            self.thumb_cur_clip = clip_n
            total = self._active_clip_total()
            cur = min(self.thumb_done + 1, total) if total else self.thumb_done + 1
            self.substep = self._make_substep("Creating thumbnails", cur, total)
            self.stage_frac = min(0.94, max(0.08, (self.thumb_done + 0.15) / total)) if total else 0.2
            self.current_action = f'Creating thumbnail for clip {clip_n}: "{title}"...'
            return
        if msg.startswith("[pick_thumbnail] ok"):
            clip_lbl = f" for clip {self.thumb_cur_clip}" if self.thumb_cur_clip else ""
            self.current_action = f"AI picked best frame & headline{clip_lbl} — checking readability..."
            return
        m_qa = _THUMB_QA_RETRY_RE.match(msg)
        if m_qa:
            clip_lbl = f" for clip {self.thumb_cur_clip}" if self.thumb_cur_clip else ""
            self.current_action = f"Checking thumbnail readability{clip_lbl} (attempt {m_qa.group(1)})..."
            return
        m_sav = _THUMB_SAVED_RE.match(msg)
        if m_sav:
            self.thumb_done += 1
            total = self._active_clip_total()
            self.substep = self._make_substep("Creating thumbnails", self.thumb_done, total)
            self.stage_frac = min(0.98, self.thumb_done / total) if total else 0.85
            m_txt = _THUMB_TEXT_RE.search(m_sav.group(2) or "")
            hl = f' ("{m_txt.group(2)}")' if m_txt and m_txt.group(2) else ""
            clip_lbl = f" for clip {self.thumb_cur_clip}" if self.thumb_cur_clip else ""
            self.current_action = f"Saved thumbnail{clip_lbl}{hl}."
            return
        if msg.startswith("thumbnails disabled"):
            self.current_action = "Thumbnails are disabled in config — skipping."

    def _feed_deliver(self, ts, msg):
        m_cl = _CLIPS_DELIVERED_RE.match(msg)
        if m_cl:
            self.current_action = f"Packaged {m_cl.group(1)} finished clip(s)..."
            self.stage_frac = 0.55
            return
        m_qs = _QUEUE_SYNC_RE.match(msg)
        if m_qs:
            added, pending = m_qs.group(1), m_qs.group(3)
            self.current_action = f"Added {added} clip(s) to upload queue ({pending} pending total)."
            self.stage_frac = 0.95
            self._add_event(ts, "ok", f"Queued {added} clip(s) for upload ({pending} pending)")

    def _feed_upload_line(self, ts, msg):
        m_dr = _DRAIN_BATCH_RE.match(msg)
        if m_dr:
            n = int(m_dr.group(2))
            self.upload_total = n
            self.substep = self._make_substep("Uploading Shorts", 0, n, percent=0)
            self.stage_frac = 0.08
            self.current_action = f"Starting upload batch of {n} Short(s)..."
            self._add_event(ts, "info", f"Uploading batch of {n} Short(s)")
            return True
        m_dry = _DRY_RUN_BATCH_RE.match(msg)
        if m_dry:
            n = int(m_dry.group(1))
            self.upload_total = n
            self.substep = self._make_substep("Dry-run preview", n, n, percent=100, text=f"{n} clip(s)")
            self.current_action = f"Previewing upload metadata for {n} clip(s) (dry run)..."
            self._add_event(ts, "info", f"Dry-run preview for {n} clip(s)")
            return True
        m_up = _UPLOAD_ITEM_START_RE.match(msg)
        if m_up:
            self.upload_started += 1
            self.upload_cur_title = m_up.group(4)
            self.upload_pct = 0
            tot = self.upload_total
            of_txt = f" of {tot}" if tot else ""
            self.current_action = f'Uploading clip {self.upload_started}{of_txt}: "{self.upload_cur_title}"...'
            self.substep = self._make_substep("Uploading Shorts", self.upload_done, tot, percent=0)
            return True
        m_pct = _UPLOAD_PCT_RE.match(msg)
        if m_pct:
            cur_mb, tot_mb, pct = m_pct.group(1), m_pct.group(2), int(m_pct.group(3))
            self.upload_pct = pct
            title_part = f'"{self.upload_cur_title}"' if self.upload_cur_title else "clip"
            self.current_action = f"Uploading {title_part}: {pct}% ({cur_mb}/{tot_mb} MB)"
            if self.upload_total and self.upload_total > 0:
                overall_clip_frac = (self.upload_done + (pct / 100.0)) / self.upload_total
                overall_pct = max(0, min(99, int(round(overall_clip_frac * 100))))
                self.stage_frac = overall_clip_frac
            else:
                overall_pct = pct
            self.substep = self._make_substep(
                "Uploading Shorts",
                self.upload_done,
                self.upload_total,
                percent=overall_pct,
                text=f"{pct}% · {self.upload_done}/{self.upload_total}" if self.upload_total else f"{pct}%",
            )
            return True
        if _UPLOAD_WAIT_PROC_RE.match(msg):
            title_part = f'"{self.upload_cur_title}"' if self.upload_cur_title else "video"
            self.current_action = f"Waiting for YouTube to process {title_part}..."
            return True
        if _UPLOAD_THUMB_SET_RE.match(msg):
            title_part = f'"{self.upload_cur_title}"' if self.upload_cur_title else "clip"
            self.current_action = f"Set custom Shorts thumbnail for {title_part}."
            return True
        m_done = _UPLOAD_ITEM_DONE_RE.match(msg)
        if m_done:
            self.upload_done += 1
            tot = self.upload_total
            self.stage_frac = min(0.98, self.upload_done / tot) if tot else 0.8
            self.substep = self._make_substep("Uploading Shorts", self.upload_done, tot)
            title_part = f'"{self.upload_cur_title}"' if self.upload_cur_title else m_done.group(1)
            self.current_action = f"Uploaded {title_part} to YouTube."
            self._add_event(ts, "ok", f"Uploaded {title_part}")
            return True
        if msg.startswith("upload queue is paused"):
            self.current_action = "Upload queue is paused — resume it to upload."
            return True
        if msg.startswith("no pending clips in upload queue"):
            self.current_action = "No pending clips in the upload queue."
            return True
        if "FAILED:" in msg or "upload error" in msg:
            self._add_issue(msg)
            self._add_event(ts, "warn", msg)
            return True
        return False

    def _feed_thumb_queue_line(self, ts, msg):
        m_tq = _THUMB_QUEUE_START_RE.match(msg)
        if m_tq:
            item_id, title = m_tq.group(1), m_tq.group(2).strip()
            self.tq_started += 1
            self.tq_cur_title = title or item_id
            self.substep = self._make_substep(
                "Generating thumbnails", self.tq_started, None, text=f"Clip #{self.tq_started}"
            )
            self.current_action = f'Generating thumbnail #{self.tq_started}: "{self.tq_cur_title}"...'
            return True
        if msg.startswith("[pick_thumbnail] ok"):
            self.current_action = f'AI picked best frame & headline for "{self.tq_cur_title}"...'
            return True
        m_sav = _THUMB_SAVED_RE.match(msg)
        if m_sav:
            self.tq_done += 1
            self.substep = self._make_substep(
                "Generating thumbnails", self.tq_done, None, text=f"{self.tq_done} saved"
            )
            self.current_action = f'Saved thumbnail for "{self.tq_cur_title}" ({self.tq_done} done).'
            self._add_event(ts, "ok", f'Saved thumbnail for "{self.tq_cur_title}"')
            return True
        m_fail = _THUMB_QUEUE_FAIL_RE.match(msg)
        if m_fail:
            issue = f"Thumbnail failed for {m_fail.group(1)}: {m_fail.group(2)}"
            self._add_issue(issue)
            self._add_event(ts, "error", issue)
            return True
        return False

    def _compute_overall_percent(self, status):
        if self.mode == "idle":
            return 0
        if status in ("done", "done_with_issues"):
            return 100
        if self.mode == "pipeline" and self.stages_order:
            total_w = 0.0
            done_w = 0.0
            for key in self.stages_order:
                st = self.stages[key]["status"]
                w = 1.0
                total_w += w
                if st in ("done", "skipped"):
                    done_w += w
                elif st == "active":
                    done_w += max(0.0, min(0.95, self.stage_frac))
            if total_w <= 0:
                return 0
            return max(0, min(99 if status == "running" else 100, int(round((done_w / total_w) * 100))))
        if self.mode == "upload_queue":
            if self.upload_total and self.upload_total > 0:
                frac = max(self.stage_frac, self.upload_done / self.upload_total)
                return max(0, min(99 if status == "running" else 100, int(round(frac * 100))))
            return 10 if status == "running" else 0
        if self.mode == "thumbnail_queue":
            return min(95, 10 + self.tq_done * 12) if status == "running" else 0
        return 50 if status == "running" else 0

    def _build_phases_payload(self):
        if self.mode != "pipeline":
            return []
        out = []
        for idx, key in enumerate(self.stages_order):
            st = self.stages[key]
            out.append({
                "key": st["key"],
                "index": idx + 1,
                "label": st["label"],
                "active_title": st["active_title"],
                "description": st["description"],
                "status": st["status"],
                "duration_s": st["duration_s"],
                "duration_text": format_duration_human(st["duration_s"]) if st["duration_s"] is not None else "",
                "resumed": bool(st["resumed"]),
                "detail": st["detail"],
            })
        return out

    def snapshot(self, running=False, exit_code=None, result_json=None, started_at=None, ended_at=None):
        if self.mode == "idle" and not running and exit_code is None:
            status = "idle"
        elif running:
            status = "running"
        elif self.stopped_by_user:
            status = "stopped"
        elif exit_code == 0:
            status = "done"
        elif exit_code == 2:
            status = "done_with_issues"
        elif exit_code is not None:
            status = "failed"
        else:
            status = "idle"

        phases = self._build_phases_payload()
        phase_total = len(phases)
        phase_index = 0
        if self.active_stage and self.active_stage in self.stages_order:
            phase_index = self.stages_order.index(self.active_stage) + 1
        elif status in ("done", "done_with_issues") and phase_total:
            phase_index = phase_total

        overall_percent = self._compute_overall_percent(status)
        kicker = "Idle"
        headline = self.headline
        detail = self.current_action

        if status == "idle":
            kicker = "Idle"
            headline = "Ready to clip"
            detail = "Paste a YouTube URL or describe a video to start."
        elif status == "running":
            if self.mode == "pipeline" and self.active_stage in STAGE_MAP:
                kicker = f"Phase {phase_index} of {phase_total} · {STAGE_MAP[self.active_stage]['label']}"
                headline = STAGE_MAP[self.active_stage]["active_title"]
            elif self.mode == "pipeline":
                kicker = f"Pipeline · {phase_total} phases"
            elif self.mode == "upload_queue":
                kicker = "Upload queue · Dry run" if self.dry_run else "Upload queue"
            elif self.mode == "thumbnail_queue":
                kicker = "Queue thumbnails"
            else:
                kicker = "Running"
        elif status == "done":
            if self.mode == "pipeline":
                kicker = "All phases complete" if phase_total > 1 else "Phase complete"
                headline = "Clipping complete" if phase_total > 1 else f"{phases[0]['label']} complete"
                rj = result_json if isinstance(result_json, dict) else {}
                rendered = rj.get("clips_rendered")
                uploaded = rj.get("clips_uploaded")
                if uploaded:
                    detail = f"Finished and uploaded {uploaded} Short(s) to YouTube."
                elif rendered is not None:
                    detail = f"Rendered {rendered} clip(s) and added them to your upload queue."
                else:
                    detail = "All requested phases finished cleanly."
            elif self.mode == "upload_queue":
                kicker = "Dry run complete" if self.dry_run else "Upload complete"
                rj = result_json if isinstance(result_json, dict) else {}
                up_n = rj.get("clips_uploaded", self.upload_done)
                if self.dry_run:
                    headline = "Dry-run preview ready"
                    detail = rj.get("instruction") or "Previewed upload metadata without uploading."
                else:
                    headline = f"Uploaded {up_n} Short(s)" if up_n else "Upload queue finished"
                    detail = rj.get("instruction") or detail
            elif self.mode == "thumbnail_queue":
                kicker = "Thumbnails complete"
                rj = result_json if isinstance(result_json, dict) else {}
                gen_n = rj.get("generated", self.tq_done)
                headline = f"Generated {gen_n} thumbnail(s)"
                detail = f"Skipped {rj.get('skipped', 0)} clip(s) already up to date."
            else:
                kicker = "Complete"
                headline = f"{self.headline} — complete"
                detail = "Finished cleanly. Open Raw logs below if you want full output."
        elif status == "done_with_issues":
            kicker = "Completed with issues"
            headline = "Finished with partial results"
            rj = result_json if isinstance(result_json, dict) else {}
            rendered = rj.get("clips_rendered")
            planned = rj.get("clips_planned")
            if rendered is not None and planned is not None:
                detail = f"Rendered {rendered} of {planned} planned clip(s); {len(self.issues)} issue(s) reported."
            else:
                detail = f"Completed with {len(self.issues) or 1} issue(s)."
        elif status == "stopped":
            kicker = "Stopped"
            headline = "Run stopped by user"
            detail = "Process was terminated before completion."
        elif status == "failed":
            if self.active_stage and self.active_stage in STAGE_MAP:
                kicker = f"Failed during {STAGE_MAP[self.active_stage]['label']}"
            else:
                kicker = "Run failed"
            headline = "Run failed"
            rj = result_json if isinstance(result_json, dict) else {}
            detail = self.error or rj.get("error") or self.current_action or "See Raw logs below for error details."

        return {
            "mode": self.mode,
            "cmd": self.cmd,
            "status": status,
            "kicker": kicker,
            "headline": headline,
            "detail": detail,
            "active_stage": self.active_stage,
            "phase_index": phase_index,
            "phase_total": phase_total,
            "overall_percent": overall_percent,
            "substep": dict(self.substep) if self.substep else None,
            "topic": self.topic,
            "clips_planned": self.clips_planned,
            "phases": phases,
            "events": list(self.events[-8:]),
            "issues": list(self.issues),
            "error": self.error,
        }


def parse_log_progress(
    lines,
    argv=None,
    cmd_display="",
    running=False,
    exit_code=None,
    result_json=None,
    run_identity=None,
):
    """Stateless helper to parse a list of log lines into a progress snapshot."""
    tracker = LogProgressTracker()
    if argv or cmd_display or run_identity:
        tracker.start(argv=argv, cmd_display=cmd_display, run_identity=run_identity)
    for line in lines or ():
        tracker.feed(line)
    return tracker.snapshot(
        running=running,
        exit_code=exit_code,
        result_json=result_json,
    )
