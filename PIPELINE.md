# How the clip pipeline works

This pipeline turns one YouTube video (usually a livestream VOD) into a handful of finished vertical clips (1080x1920 MP4,
12-45 s) with burned-in captions and a hook line, plus a text file of titles, descriptions and hashtags ready to post.
Everything that can be deterministic is plain code (`yt-dlp`, `ffmpeg`, Whisper, OpenCV). A local vision LLM is used only for
judgment calls: picking moments, trimming them, writing titles, finding the webcam box, and a final visual QA.

The main program is `bin/run_daily.py`; `bin/signals.py` extracts audio-energy/live-chat signals, builds hotspot windows, jump-cuts dead air, and computes motion+face tracking; `bin/render.py` renders clips, `bin/llm.py` talks to the model,
`bin/whisper_backend.py` does word-level transcription, `bin/facetrack.py` tracks faces for the face-follow crop.
Hermes (the supervising agent) reads `HERMES.md`; `README.md` covers install and day-to-day notes.

All paths below are relative to the project root (the folder this file is in).

---

## 1. Running it

```bash
bin/run.sh all --manual                          # manual run (next creator; topic inferred from the video unless you pass --topic)
bin/run.sh all --manual --vod https://www.youtube.com/watch?v=VIDEO_ID    # clip one specific video (a link or an 11-char id)
bin/run.sh all --manual --streamer @xQc --topic minecraft  # any streamer / any subject
bin/run.sh all --manual --clips 6                # fixed number of clips instead of 2 per VOD hour
bin/run.sh all --manual --layout blur            # force the vertical layout (auto | face | blur | crop)
bin/run.sh all                                   # full pipeline without --manual (same stages; rarely used now)
# or: clips cookies                              # export YouTube cookies (needs a terminal with Full Disk Access)
# or: clips doctor                               # check stale cookies / outdated yt-dlp (no clip run)
```

`bin/run.sh` runs `venv/bin/python bin/run_daily.py` under `caffeinate` (the Mac stays awake) and appends everything to
`logs/run-YYYY-MM-DD.log`. If you want a shorter `clips` command on your `PATH`, you can optionally create your own
wrapper (e.g. `~/.local/bin/clips` — not bundled in this repo) that forwards to `bin/run.sh`.

You can also drive the Python program directly:

```bash
venv/bin/python bin/run_daily.py check               # environment check (ffmpeg+libass, font, YuNet, whisper, llama-swap, cookies)
venv/bin/python bin/run_daily.py cookies             # export YouTube cookies from Chrome to state/youtube-cookies.txt
venv/bin/python bin/run_daily.py all [flags]         # every stage, resuming the unfinished run if there is one
| `venv/bin/python bin/run_daily.py <stage> [flags]` | one stage: `find_vod` `fetch` `pick` `download` `layout` `render` `qa` `thumbnail` `deliver` `upload` |
| `venv/bin/python bin/run_daily.py thumbnail_queue [--run ID] [--only 01]` | generate missing Shorts thumbnails for pending clips in `state/upload_queue.json` |
venv/bin/python bin/run_daily.py upload_queue        # upload the next daily batch from state/upload_queue.json (PT quota-aware)
venv/bin/python bin/run_daily.py queue_status        # print queue counts, daily PT quota, and multi-day batch forecast
venv/bin/python bin/run_daily.py enqueue --run ID    # add a finished run's clips to state/upload_queue.json
venv/bin/python bin/run_daily.py yt_auth             # authorize YouTube Shorts upload via browser OAuth 2.0
venv/bin/python bin/run_daily.py yt_status           # print YouTube OAuth connection & live channel status
venv/bin/python bin/run_daily.py retitle --run ID [--only 01,05]   # redo titles/hooks/descriptions (re-renders those clips)
venv/bin/python bin/run_daily.py retrim  --run ID [--only 01,05]   # redo cut points, then titles
venv/bin/python bin/run_daily.py status [--run ID]   # the run's state (run.json) as JSON
venv/bin/python bin/run_daily.py cookies             # export YouTube cookies from Chrome (or: clips cookies)
venv/bin/python bin/run_daily.py doctor              # check stale cookies / outdated yt-dlp; no clip run (or: clips doctor)
venv/bin/python bin/run_daily.py render_example examples/clips.json   # render-only smoke test, no YouTube, no model
```

### Flags

| Flag | Meaning |
|---|---|
| `--run ID` | resume that run id exactly (e.g. `2026-12-01-manual`). Saved vod and options are logged and kept; a different `--vod` does not switch videos |
| `--new` | allocate the next free same-day run id; do not resume an unfinished run |
| `--manual` | on-demand run: own run id (`<date>-manual`), delivers to `<date> - MANUAL`, doesn't affect same-day creator alternation. Implied by `--streamer/--topic/--keywords` |
| `--vod ID` | use this video instead of searching (no minimum length) |
| `--creator kai\|peanut` | force a configured creator |
| `--streamer NAME\|@handle\|URL` | clip any channel (a configured creator, an `@handle`, a channel URL or a plain name) |
| `--topic NAME\|any`, `--keywords a,b` | optional subject; `any` disables the title filter. If omitted, the topic and hashtags are inferred from the video after fetch. Keywords are whole-word matches on the video title, and only apply when a topic is given |
| `--any-length`, `--min-minutes N` | accept videos shorter than `min_vod_s` (default 1 h) when searching |
| `--max-age-days N` | skip VODs uploaded more than N days ago |
| `--clips N` / `--clips-per-hour [N]` | fixed count / `floor(VOD hours) * N` (default 1 per hour, clamped to `min_clips..max_clips`, max 6) |
| `--layout auto\|smart\|face\|blur\|crop` | vertical layout, see section 4 (default `auto`, config key `layout`) |
| `--thumb-mode edited\|best_frame\|off` | Shorts thumbnail mode (`edited` = clean frame + color pop + vignette + safe-zone Anton text; `best_frame` = clean frame + light pop, no text; `off` = skip) |
| `--upload` / `--no-upload` | force or skip the `upload` stage during `all` (overrides `youtube.enabled`) |
| `--privacy private\|unlisted\|public` | override `youtube.privacy_status` for this run |
| `--schedule-hours N` | override `youtube.schedule_spacing_hours` (`0` = immediate; `> 0` sets staggered `publishAt` timestamps) |
| `--max-uploads N` | cap uploads in this batch (defaults to remaining daily PT quota / `max_uploads_per_run`) |
| `--queue-order round_robin\|fifo` | override `youtube.queue_order` (`round_robin` alternates creators/runs; `fifo` is oldest first) |
| `--upload-dry-run` | log the exact YouTube upload payloads without uploading or marking `upload` done |
| `--force` | redo a stage; also invalidates the stages after it (or re-uploads already-uploaded clips in `upload`) |
| `--mock-llm` | stub model answers (testing the plumbing without llama-swap) |
| `--only 01,02` | `retitle`/`retrim`: limit to these clips |
| `--output-root DIR` | override `output_root` (testing) |
| `--config FILE` | use another config file |

Overrides given on the command line (`streamer`, `topic`, `keywords`, `layout`, min length) are saved in the run's `run.json`
(`overrides`), so a resumed run keeps them.

---

## 2. Models and tools

| What | Used for | Where it is set |
|---|---|---|
| llama-swap (llama.cpp) OpenAI-compatible server at `http://127.0.0.1:8080/v1`, model `swift-1.5-qwen3.8-27b` (vision-capable, 65K context) | all judgment calls: `pick_chunk`, `pick_final`, `trim_clip`, `title_clip`, `layout`, `qa` | `config.json` -> `llm` |
| Whisper via `mlx-whisper`, model `mlx-community/whisper-medium.en-mlx` (Apple GPU). Falls back to `faster-whisper` (`medium.en`, CPU, int8) | word-level timestamps for burned-in captions | `config.json` -> `whisper`, `bin/whisper_backend.py` |
| `yt-dlp` (project cookie file `state/youtube-cookies.txt` when present, else Chrome cookies; several YouTube player clients) | video info, English auto-captions, top comments, stream URLs | `config.json` -> `ytdlp` |
| `ffmpeg` / `ffprobe` from Homebrew `ffmpeg-full` (needs libass to burn captions) | cutting, rendering, probing | `config.json` -> `ffmpeg_dir` |
| OpenCV YuNet face detector (`models/face_detection_yunet_2023mar.onnx`) | face-follow crop, "is there a face cam?" check | `bin/facetrack.py`, `run_daily.py` |
| Anton font | hook and caption text | `config.json` -> `font_name`, `fonts_dir` |

llama-swap loads models on demand; the first request may take tens of seconds while it swaps to Swift. The pipeline checks
`GET /v1/models` before the model stages and logs a warning if a different model is currently loaded
(`other model loaded (...); first request will swap to swift-1.5-qwen3.8-27b`). **Don't load other big models during a run**:
a request to a different model unloads Swift, and two large models won't fit together in memory. (`llm.unload_others: true`
would unload other models before a run; it is off by default.)

Every model call goes through `LLM.chat_json()` in `bin/llm.py`: it asks for strict JSON (a `json_schema` response format,
dropped automatically if the server rejects it), strips `<think>` blocks and code fences, validates the answer in code and
retries up to `llm.retries` (3) times, feeding the validation error back to the model.

---

## 3. Stages

A run is a sequence of stages. Each stage reads/writes `work/<run>/run.json`, marks itself `done`, and is skipped on resume.

```
find_vod -> fetch -> pick -> download -> layout -> render -> qa -> thumbnail -> deliver -> upload (optional)
```

| Stage | Input | What it does | Output |
|---|---|---|---|
| **find_vod** | config, `state/used_videos.txt`, flags | With `--vod`: reads that video's metadata. Otherwise picks the creator (alternates between the configured creators; a requested `--streamer` means only that one), lists the channel's `/streams` and `/videos` tabs, and takes the first unused video that isn't live and is at least `min_vod_s` long. Title-keyword filtering and topic YouTube searches run only when `--topic`/`--keywords` was given. Falls back to `fallback_streamers` (generic "full stream" searches when there is no topic). | `run.json`: `vod` (id, title, url, duration, channel), `creator` |
| **fetch** | the video URL | Fetches info JSON, English `json3` captions, up to `max_comments` comments, live-chat replay (`use_live_chat`, binned into 5 s velocity/hype z-scores), and a lightweight `worstaudio` loudness profile (`use_audio_energy`, deleted right after profiling). Cookie or permission failures raise `COOKIES` (run `clips cookies` from a terminal with Full Disk Access). `NO_TRANSCRIPT` is reserved for when yt-dlp succeeded but the video has no English captions. | `work/<run>/src/<id>.info.json`, `<id>.en*.json3`, `<id>.chat_bins.json`, `<id>.audio_energy.json` |
| **pick** | transcript + signals | Resolves/infers topic if needed. Tags lines with `[LOUD]`, `[SCREAM/PEAK]`, and `[CHAT SPIKE]`, then scans top signal hotspot windows (`hotspot_mode`, `hotspot_window_s`, `hotspot_max_windows`) on long VODs (backfilling from broader chunks if needed) or smaller dynamic chunks (`short_chunk_minutes`) on shorter videos. Filters candidates by `min_candidate_score` (default 7, relaxing toward 5 based on `n_clips * 2`) and music risk (`strict_music_filter`), optionally runs 3-frame `visual_prescore` on top candidates, ranks the best N (`pick_final`, with `judgment_reasoning_effort`), trims tightly (`trim_clip` + `auto_flash` peak cold open), and writes per-clip creator-named titles + non-duplicate hooks (`title_clip`). | `run.json`: `picks`, `inferred_topic` |
| **download** | picks | For each pick downloads only that section (+/- `section_pad_s`) at up to 1080p: asks `yt-dlp -g` for the stream URLs and lets `ffmpeg -ss` seek on them (fast and exact); falls back to `yt-dlp --download-sections`. Lossless-ish intermediate (x264 crf 15, PCM audio). Verifies A/V lengths. | `work/<run>/sections/sec_<n>_<start>.mkv` |
| **layout** | one frame per clip + face detector | Chooses the vertical layout for each clip, see section 4. | `picks[].layout`; frames in `work/<run>/frames/` |
| **render** | section files, layout, title/hook | Cuts the clip (`clips/NN.cut.mkv`) and jump-cuts dead-air silences (`jump_cut_silence`), transcribes with Whisper (`NN.words.json`), computes per-word energy (`loud` words highlighted red), generates adaptive pop-in `.ass` captions, applies `split` peak reaction punch-in zoom (`punch_in`) or `smart` motion+face tracking, masters audio (`acompressor` + `loudnorm` -14 LUFS), and encodes `1080x1920` H.264/AAC MP4. | `work/<run>/out/<title>.mp4` |
| **qa** | rendered clips | Spec check with ffprobe (1080x1920, h264 High, yuv420p, aac 48 kHz, duration within limits, faststart, A/V length). Vision check: 3 frames (0 s, 1 s, middle) as one image to the model (hook readable? subject cut off? captions covering things? black/garbled?). On a failure it re-renders the clip once with an alternative layout. Also flags titles that name things not in the clip (see below). Spec errors block delivery; vision/title flags are recorded as issues only. | `work/<run>/qa/`, `picks[].qa` |
| **thumbnail** | clean cut + layout (or rendered MP4) | Extracts candidate `1080x1920` frames (without burned captions when `.cut.mkv` exists), scores sharpness/exposure/YuNet faces/audio peaks, optionally asks the vision LLM (`pick_thumbnail`) for the best frame + 2–4 word headline + safe-zone placement, applies color/contrast pop + vignette + Anton text (`edited`) or light pop only (`best_frame`), and saves `<title>.jpg` under 2 MB. | `work/<run>/thumbs/`, `work/<run>/out/<title>.jpg`, `picks[].thumbnail` |
| **deliver** | clips that passed the spec check | With `youtube.managed_storage: true` (default), stages MP4s (and `.jpg` thumbnails) internally into `state/queued_clips/<run>/` and skips Finder exports; otherwise copies MP4s + `.jpg` thumbnails and writes `Descriptions & Hashtags.txt` into `output_root`. Records the video in `state/used_videos.txt`, writes `logs/<run>.summary.md`, sends a notification, and auto-enqueues delivered clips into `state/upload_queue.json` (`youtube.auto_enqueue`). | `state/queued_clips/<run>/` or `output_root` |
| **upload** | rendered/delivered clips + upload queue + YouTube OAuth token | Optional (runs during `all` only when `youtube.enabled` is true or `--upload` is passed, or standalone via `upload --run <id>`). Syncs the run to `state/upload_queue.json`, drains up to `max_uploads_per_run` (default 6) within the remaining Pacific-Time daily quota (`daily_upload_limit`, default 100/day, resetting at 00:00 PT), polls video processing and calls YouTube `thumbnails.set` when `thumbnail.upload_to_youtube` is true (never failing the video upload if `thumbnails.set` errors), checkpoints each clip, returns any un-uploaded clips to the pending queue on error, mirrors results back to `run.json`, and deletes uploaded MP4s/JPGs + finished `work/<run>/` intermediates when `auto_cleanup_after_upload` is true. | `state/upload_queue.json`, `picks[].youtube`, `uploaded` in `run.json` |

The last line printed is `RESULT {json}` (ok, delivered_to, issues, stages_done). Exit code 2 means fewer clips than planned (still delivered).

### Title grounding (why titles can't invent things)

* `title_clip` sees **only that clip's own transcript** plus the source video's title as context. Viewer comments are *not* given to it
  (they are used only in `pick_chunk` to find hot moments).
* The prompt forbids naming anything that isn't in the clip transcript or the video title.
* `Explicit --topic` / `--keywords`: an explicit `--topic`/`--keywords` is always used exactly (including the title filter on `find_vod`).
  Otherwise, after fetch, `ensure_topic` / `infer_topic` writes `run.json` -> `inferred_topic` from the video's title, description,
  tags, channel and a transcript excerpt (a short LLM call, with a deterministic title/tag heuristic as the fallback and for `--mock-llm`).
  Prompts and hashtags then use that topic — topic-relevant tags, not generic `#streamer` / `#funny` filler.
* After each title is written, `ungrounded_terms()` checks title, hook and description: any unusual word/acronym not found in the clip
  transcript, the video title/description/channel/tags (fuzzy-matched, so spelling variants pass) or the system dictionary,
  and any topic keyword absent from the video, is "ungrounded". The title is retried **once** with the offending terms listed; if
  it still fails, the better attempt is kept and an issue is logged (`title_flags` on the clip).
* `qa` re-checks the final text and records `title_flags` and an issue; it does not block delivery.

---

## 4. Layouts

Vertical canvas is always 1080x1920. Choose with `--layout` (or `layout` in `config.json`):

| Layout | Look | Used when |
|---|---|---|
| `split` | webcam crop on top, gameplay slice below | `auto`: the model finds a webcam overlay box on a stream |
| `avatar` | full-height gameplay slice with the creator's avatar box enlarged in the bottom-left | creators with `"facecam": "avatar"` in config (fixed `avatar_box`, no model/face detector) |
| `face` | 9:16 crop of the frame that follows the detected face (`facetrack.py`) | `auto`: a **stream** whose frame is mostly the streamer's camera (a large, confident face detection) |
| `smart` | full-height `9:16` crop tracking detected faces first, falling back to motion + edge saliency (`signals.py`) | `auto` (`auto_nonstream_layout: "smart"`): non-stream uploads or streams without a face cam |
| `blur` | the **whole 16:9 video at 1080 px wide, centred**, over the same video scaled to fill, heavily blurred and slightly darkened. Hook above the video, captions below it | forced via `--layout blur`, QA fallback from `smart`, or when `auto_nonstream_layout` is `"blur"` |
| `crop` | static centre 9:16 crop, no tracking | only when forced |

`--layout smart|face|blur|crop` forces that layout for every clip (the model isn't called). `auto` (the default) works like this:

1. avatar creators -> `avatar`;
2. otherwise the model looks at a frame (with the face detector's results as a hint) and answers `split` or `face`;
3. `split` is kept; a `face` answer becomes the face-tracking crop only if the source is a livestream (yt-dlp `was_live`) **and** a
   face of at least 8 % of the frame width was detected with confidence >= 0.7; otherwise it becomes `render.auto_nonstream_layout` (`smart` by default).

Blur look is tunable in `config.json` -> `render`: `blur_sigma` (12, applied on a 270x480 downscale) and `blur_dim` (-0.12 brightness).
Hook text shows for `render.hook_seconds` (3 s, fades out; 0 = whole clip). Captions are placed in the lower band under the centred video.

QA's re-render fallback: `split`/`avatar` -> `face`; `smart` -> `blur`; `face` -> the creator's remembered webcam box if any; `blur`/`crop` have no fallback.
`state/layouts.json` remembers each creator's last model-found webcam box as a fallback for later runs.

To redo only the layout for an existing run without touching YouTube:

```bash
bin/run.sh layout --run <run_id> --force --layout blur    # recompute (omit --layout to use auto/config)
bin/run.sh all --run <run_id>                             # render, qa, deliver again
```

---

## 5. Directories and files

```
bin/                 run_daily.py (stages), render.py, llm.py, whisper_backend.py, facetrack.py, run.sh
config.json          all settings (below)
setup.sh             one-time install (ffmpeg-full, yt-dlp, deno, python venv, Whisper model, YuNet, font)
launchd/             unused template plist for an optional daily run (not loaded; Grant starts runs himself)
examples/            offline render test inputs
HERMES.md, README.md, PIPELINE.md   instructions / docs
models/              YuNet face detector (downloaded by setup.sh)
venv/                Python virtualenv (created by setup.sh; not portable, recreate if the folder moves)
state/used_videos.txt   "<video id> <creator key> <date>" per delivered video; manual runs are recorded as manual-<creator>
state/layouts.json      remembered webcam boxes per creator
logs/run-YYYY-MM-DD.log  everything printed that day (bin/run.sh) ; logs/<run>.log (the run's own log) ; logs/<run>.summary.md
work/<run>/          one folder per run id (<date>, <date>-2, <date>-manual, ...)
    run.json         the run's whole state (resume checkpoint; includes candidate moments, picks, layouts, QA)
    src/             info JSON, captions, comments
    sections/        downloaded video sections
    clips/           per-clip cut, wav, words.json, .ass captions, face tracks
    frames/ qa/      layout-analysis frames, QA frames/contact sheets
    out/             rendered MP4s
<output_root>/<date>[ - MANUAL][ N]/   delivered clips + "Descriptions & Hashtags.txt" (default ~/Documents/Clips)
```

`work/` is large (video sections) and safe to delete for finished runs. `*.bak*` files are manual backups from earlier edits.

---

## 6. Configuration (`config.json`)

| Key | Meaning |
|---|---|
| `output_root` | where finished clips go (`~/Documents/Clips`) |
| `work_root` | `null` = the project folder (work/, state/, logs/ live there) |
| `ffmpeg_dir`, `fonts_dir`, `font_name` | tool/font locations (`auto` finds the font) |
| `topic` | `null` (the shipped default): no default subject; infer from the video. If you set a topic object here it becomes a default again. `topic_presets` holds named setups used only with `--topic` |
| `creators`, `first_creator`, `fallback_streamers` | channels the daily run rotates through; `facecam` is `real` or `avatar` (+ `avatar_box`, `avatar_src`) |
| `clip_count_mode`, `clips_per_day`, `clips_per_hour`, `min_clips`, `max_clips` | how many clips (`per_hour` = floor(VOD hours) x rate; `fixed` = `clips_per_day`) |
| `clip_min_s`, `clip_max_s`, `clip_target_s` | clip length limits (12 / 45 / 28 s) |
| `min_vod_s`, `vod_list_depth` | minimum source length for searches (1 h); how many recent videos to look at per channel tab |
| `section_pad_s` | extra seconds downloaded around each clip (60) |
| `max_comments`, `max_chunks` | comments fetched for hints; chunk cap for very long VODs |
| `hotspot_mode`, `hotspot_window_s`, `hotspot_max_windows` | scan top signal windows on long VODs (default 240 s, up to 20 windows, with chunk backfill if sparse) |
| `min_candidate_score`, `strict_music_filter` | chunk candidate score cutoff (default 7, steps down toward 5 for `n_clips * 2`); hard-drop any `has_music_risk` vs `-1` penalty for low-caption-music picks |
| `per_clip_trim`, `per_clip_titles` | enable the trim and per-clip title passes |
| `ytdlp` | `cookies_file` (default `state/youtube-cookies.txt`; used with `--cookies` when the file exists), `cookies_from_browser` (fallback, usually `chrome`), `player_clients` (tried in order), `format`, `extra_args` |
| `llm` | `base_url`, `model`, `temperature`, `reasoning_effort`, `max_tokens`, `timeout_s`, `chunk_minutes`, `short_chunk_minutes`, `max_prompt_tokens`, `context_length`, `structured_output`, `retries`, `unload_others`, `ensure_server` |
| `whisper` | `backend` (`auto`/`mlx`/`faster`), `mlx_model`, `faster_model` |
| `layout` | `auto` (default), `face`, `blur`, `crop` |
| `render` | `encoder` (`libx264`/`videotoolbox`), `crf`, `sharpen_small_cam`, `hook_bar_h`, `hook_seconds`, `blur_sigma`, `blur_dim` |
| `qa` | `use_vision`, `rerender_on_fail` |
| `thumbnail` | `enabled`, `mode` (`edited`/`best_frame`/`off`), `upload_to_youtube`, `num_candidates`, `use_vision`, `text_overlay`, `text_max_words`, `color_pop`, `vignette`, `processing_wait_s`, `processing_poll_s`, `jpeg_quality` |
| `deliver_batch_size` | 0 = all clips in the date folder; N = `Batch 1`, `Batch 2`, ... folders |
| `youtube` | Direct YouTube Shorts, queue & storage settings (`enabled`, `client_secrets_path`, `token_path`, `queue_path`, `privacy_status`, `category_id`, `made_for_kids`, `append_shorts_hashtag`, `include_source_credit`, `schedule_spacing_hours`, `schedule_delay_minutes`, `notify_subscribers`, `default_language`, `max_uploads_per_run`, `auto_enqueue`, `auto_drain_on_all`, `daily_upload_limit`, `queue_order`, `managed_storage`, `auto_cleanup_after_upload`, `delete_files_on_remove`) |
| `notify` | macOS notification when a run ends |

Keys starting with `_` are comments.

---

## 7. Resume behaviour

Run ids look like `2026-12-01` (a normal run) or `2026-12-01-manual`, `2026-12-01-manual-2`, ... (an on-demand `--manual` run). The two kinds never share a work directory.

Every clip run logs this line before the first stage:

```
RUN <run_id> vod=<video id or pending> <new|resumed>
```

`new` allocated the first free id for today. `resumed` opened an existing `work/<run_id>`. A resume also logs `resumed saved options:` with the saved vod, clip count, layout, topic, and streamer. If an unfinished run was refused, the next line says `not resuming <id> (saved vod=... != requested ...)`.

What is resumed:

* `--run ID` always opens that id, including when `--vod` or other flags differ. If the run already has a video and `--vod` names another one, the saved video is kept and the log says `resume keeps saved vod ...; ignoring --vod ...`. Leave off `--run` to clip a different video. A CLI `--clips N` that differs from the saved count still applies to stages that are not done yet, and that override is logged.
* `--new` always allocates a fresh id.
* `all` with **no** source or option flags resumes the oldest **unfinished** run of the same kind (daily vs manual). A run is unfinished when `stages.deliver` is not `done`. Flags that count: `--vod`, `--streamer`, `--topic`, `--keywords`, `--creator`, `--clips`, `--clips-per-hour`, `--layout`, `--any-length`, `--min-minutes`, `--max-age-days`. Plain `bin/run.sh all` and `bin/run.sh all --manual` keep this behaviour.
* When you do pass any of those flags, an unfinished run is resumed only if **every flag you passed** agrees with it. The video id comes from `run.json` (`request.vod`, else `vod.id`). Streamer, topic, keywords, and layout come from `request` or `overrides`. Clip count and length limits come from `request`, which is written when the run is created. A flag the run never recorded does not match, so `all --manual --vod OTHER --clips 14` does not continue a work dir whose video is different, and it does not keep an old clip count. The new id is the next free suffix (`...-manual-3` when `-manual` and `-manual-2` already exist).
* The same video and the same flags, still unfinished: that run is resumed. Omit `--clips` / `--layout` / `--topic` on that retry and the saved values stay in effect (the log lists them). The same video with a different `--clips`, `--layout`, or `--topic` starts a new id, so those flags are honored on the fresh run.
* A finished run is not auto-resumed. Pass `--run ID` to open it again.
* A single stage without `--run` still uses the newest same-kind run when you pass none of the flags above. With those flags it follows the same match rule as `all`.

* Finished stages (`run.json` -> `stages`) are skipped; inside a stage, finished work is skipped too: candidate chunks
  (`candidates_partial`), downloaded sections, picks that already have a layout / render / QA result.
* `--force` on a single stage (`bin/run.sh render --force`) redoes that stage and clears the status of every later stage.
  `--force` with `all` redoes everything.
* Changing text or layout invalidates the affected clips' render and QA result automatically (`retitle`, `layout --force`), so the next
  `all --run ID` re-renders only what changed and removes superseded files from the delivery folder.
* If a video turns out unusable (`NO_TRANSCRIPT`, `NO_MOMENTS`) and `--vod` wasn't given, the run rejects it and tries up to two other videos.
* A video is only added to `state/used_videos.txt` at delivery, so a failed run doesn't burn it.

---

## 8. Troubleshooting

* **YouTube `HTTP Error 429` on subtitles** (seen in `fetch`): the fetch tries each client in `ytdlp.player_clients`
  (`default`, `web_safari`, `visionos`, `tv`, `ios`) in turn and stops when captions + info are on disk, so this is usually self-healing
  (the log shows `fetch with default failed ... 429` then success with the next client). If every client fails: wait, update yt-dlp
  (`brew upgrade yt-dlp`), then from a terminal with Full Disk Access run `clips cookies` and re-run `bin/run.sh fetch --run ID --force`.
* **`COOKIES`** / **`COOKIES_STALE`**: yt-dlp could not use YouTube cookies (missing file, expired login cookies, or YouTube asked you to sign in). From a terminal with Full Disk Access run `clips cookies`. Do not treat this as a missing-captions problem. After a failed `find_vod` / `fetch` / `download` (or a failed GUI search), the run appends a `Diagnosis:` block to the log and the `RESULT` JSON (`diagnosis: [...]`).
* **`YTDLP_OUTDATED`**: the installed yt-dlp is behind, or the error matches a known extractor break (`Unable to extract`, `nsig extraction failed`, `Requested format is not available`, `Signature extraction failed`, `HTTP Error 403`). Fix: `brew upgrade yt-dlp` (the pipeline never auto-upgrades). Run `clips doctor` anytime to check cookies and yt-dlp without starting a clip run.
* **`PROXY_ENV` / `CERTIFICATE_VERIFY_FAILED` / `FETCH_FAILED` (TLS or proxy error)**: `yt-dlp` (or `llm`) hit a dead local proxy (`HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY`) or an untrusted/missing TLS CA bundle (`SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` / `CURL_CA_BUNDLE`)—most commonly when a run or the GUI was launched from a sandboxed agent shell, or behind a TLS-intercepting VPN/proxy. Fix: unset those proxy/CA env vars or restart the GUI / run from a normal terminal (`bin/gui.sh` or `bin/run.sh`).
* **`NO_TRANSCRIPT`**: yt-dlp succeeded but the video has no English captions yet (fresh VODs can take hours). Try later or another video.
* **`DOWNLOAD_FAILED`**: stream URLs expired/blocked; the stage retries every client and a `--download-sections` fallback. If diagnosis reports `YTDLP_OUTDATED` or `COOKIES_STALE`, follow that fix.
* **GUI not reachable at `http://127.0.0.1:8765`**: the local GUI process stopped or wasn't started. Restart it from a normal terminal with `bin/gui.sh` (or `bin/gui.sh --no-open` if you already have the tab open).
* **`other model loaded (...); first request will swap`**: a different llama-swap model is resident. It is just a warning; the first call will take longer.
  Avoid starting other big models mid-run. Check the server: `curl -s http://127.0.0.1:8080/v1/models` and ensure your llama-swap server is running.
* **`llama-swap not reachable` / `model ... not in [...]`**: the server is down or the model id in `config.json` -> `llm.model` is wrong.
* **`structured output rejected by server, retrying without schema`**: harmless; the run continues without JSON-schema enforcement.
* **Model answer rejected / `[task] failed after 3 attempts`**: that clip or chunk is skipped with an issue noted in `run.json`; re-run the stage.
* **Only a few clips found** (`Only N strong moments found (wanted M)`): normal for short or low-energy videos; delivery still happens.
* **Blank/wrong titles**: `venv/bin/python bin/run_daily.py retitle --run ID`, then `bin/run.sh all --run ID`.
* **Font or caption errors**: `bin/run_daily.py check` (needs ffmpeg-full with libass and the Anton font).
* **QA says no face visible** on a non-stream video: expected for cars/scenery; the blur layout's QA prompt doesn't require a face.
* **After moving or renaming the project folder** the venv's scripts keep the old absolute path; recreate it (`rm -rf venv && ./setup.sh`) and update your optional `clips` wrapper if you created one.
* Everything the run did is in `logs/<run>.log`; `bin/run_daily.py status --run ID` dumps `run.json`.

---

## 9. Scheduling

Grant starts clip runs on demand from the GUI or `clips` / `bin/run.sh all --manual`. There is no active 5 AM scheduled run.
The Hermes clip-bot cron job "Daily clip pipeline (5am MT)" is paused and should stay paused unless Grant asks to turn it back on.
`launchd/com.clippipeline.daily.plist` is an unused template (it is not loaded). Do not load it alongside anything else.

The project cookie file `state/youtube-cookies.txt` (gitignored, mode 600) holds YouTube login cookies exported by `clips cookies`. Never commit or print it. Until that file exists, yt-dlp falls back to `--cookies-from-browser chrome`, which needs Full Disk Access. If a yt-dlp step fails, the pipeline diagnoses stale cookies and outdated yt-dlp; you can run the same checks anytime with `clips doctor`.
