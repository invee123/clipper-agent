# Daily stream clips: Mac edition (llama-swap / llama.cpp + Hermes)

Makes vertical Shorts/TikTok/Reels clips from one big streamer's VOD every day and saves them to
`~/Documents/Clips/YYYY-MM-DD/` (a second run on the same day goes to `YYYY-MM-DD-2`, and so on):
the MP4s, named by their posting titles, plus `Descriptions & Hashtags.txt` (copy-paste blocks).
Optionally, you can connect your own YouTube channel via OAuth 2.0 to upload directly as YouTube Shorts.

Defaults (all set in config.json, so the creators and counts can change): 1 clip per full hour of the VOD (floor(hours) x 1, min 2, max 6, minimum candidate score 8/10), about 28 s each (12 to 45 s), alternating Kai Cenat and TheBurntPeanut.
There is no default topic. Pass `--topic` (and optional `--keywords`) when you want a subject; otherwise the pipeline infers the topic and hashtags from the chosen video after fetch. Creators, counts and the output folder live in `config.json`. Named setups (e.g. GTA 6) can live under `topic_presets` and are used only when you pass `--topic`.

How the work is split:
- Plain scripts do the mechanics: find the VOD (with optional `--max-age-days` freshness filtering), fetch transcript + comments + live chat velocity + audio-energy spikes, download only the needed sections, jump-cut dead air, caption with Whisper (adaptive pop-in Anton captions with loud-word emphasis), lay out (`split`, `avatar`, `face`, `smart` motion/face tracking, or `blur`), master audio (`acompressor` + `-14 LUFS` `loudnorm`), zoom webcam on reaction peaks, encode (1080x1920 H.264 High, AAC 48k, +faststart), check and save.
- The local model `swift-1.5-qwen3.8-27b` (via llama-swap / llama.cpp at `http://127.0.0.1:8080/v1`) makes the judgment calls, always answering in strict JSON that the code checks:
  - which moments to clip (hotspot windows on long VODs or 50-minute chunks, plus 3-frame visual pre-scoring of top candidates)
  - titles (including the creator's name for recognition/search), distinct non-duplicate hooks, descriptions and tags
  - where the facecam box is (from a frame)
  - pass/fail on the 0 s, 1 s and midpoint QA frames
- Hermes (optional) starts the run, retries failed steps and reports. See `HERMES.md`.

## 1. Install (one time, about 15 minutes)
```bash
git clone https://github.com/invee123/clipper-agent.git ~/Projects/clipper-agent
cd ~/Projects/clipper-agent && ./setup.sh
```
`setup.sh` installs the following:
- with Homebrew: `ffmpeg-full` (the plain `ffmpeg` formula has no libass, so it can't burn captions), `yt-dlp`, `deno` and `python@3.12`
- the Anton font
- a `venv/` from `requirements.txt` (`mlx-whisper`, `opencv-python`, `numpy`, `requests`) plus an optional `faster-whisper` fallback
- the Whisper model and the YuNet face model

It then runs `bin/run_daily.py check`.

llama-swap + llama.cpp (not LM Studio):
- The endpoint is `http://127.0.0.1:8080/v1`, model `swift-1.5-qwen3.8-27b` (vision, via mmproj). Check with `curl -s http://127.0.0.1:8080/v1/models`.
- Ensure your llama-swap server is running before starting a job. Models load on the first request, which may take tens of seconds.
- Keep prompts within 65K context (`max_prompt_tokens` / `max_tokens` in config.json). Do not load other big models during a run — llama-swap serves one model at a time, and a request to another model will unload Swift.
- Optional: set `"unload_others": true` under `llm` in config.json to unload any other loaded model before a judgment stage.

## 2. First test: render only, no model and no YouTube
`examples/sections/*.mkv` is gitignored, so fetch or supply a section file first.
To download all 5 sections from the 2026-11-19 example and render them into `~/Documents/Clips/example-test/`:
```bash
cd ~/Projects/clipper-agent
examples/fetch_example_sections.sh && venv/bin/python bin/run_daily.py render_example examples/clips.json
```
Or, if you already have `examples/sections/sample_01.mkv`, run the single-clip offline smoke test:
```bash
venv/bin/python bin/run_daily.py render_example examples/clips_offline.json --sections examples/sections
```
It should end with `spec=ok`.

## 3. Dry run of the whole pipeline without the model
```bash
venv/bin/python bin/run_daily.py all --mock-llm --clips 2 --run test-mock --output-root ~/Documents/Clips-test
```
`--mock-llm` swaps the model for stub answers, so you can test YouTube access and rendering on their own.
The clips will be bad, which is expected. Mock runs don't record the VOD as used.

## 4. Real run
```bash
bin/run.sh            # same as: venv/bin/python bin/run_daily.py all, wrapped in caffeinate + logging
```
- Expect 1 to 2 hours. Most of it is the 27B reading transcript chunks, then about 10 to 15 minutes of downloads and a few minutes of rendering.
- Progress goes to `logs/run-YYYY-MM-DD.log`. A summary goes to `logs/<run>.summary.md`, and you get a macOS notification when it ends.
- Re-running resumes the unfinished run. Single stages: `bin/run.sh pick`, `bin/run.sh render --force`, and so on.
  `bin/run_daily.py status` shows everything about the current run.
- Useful flags:
  - `--creator kai|peanut` forces a creator.
  - `--vod VIDEO_ID` forces a source.
  - `--new` starts a fresh run on the same day.
  - `--streamer <name|@handle|URL>` clips any streamer (implies `--manual`). `--topic <subject|any>` (optional `--keywords a,b`) is only used when you pass it; otherwise the topic is inferred from the video.
  - `--manual` runs on demand and saves to `~/Documents/Clips/<date> - MANUAL/`.
  - `--clips N` sets a fixed count for one run.
  - `--layout auto|smart|face|blur|crop` picks the vertical layout (default `auto`, config key `layout`): cam overlay -> split/avatar, stream with a face cam -> face, everything else (regular horizontal videos) -> `smart` (full-height motion+face tracking crop, configurable via `render.auto_nonstream_layout`). `blur` centres the full 16:9 frame over a blurred copy; `crop` is a plain centre crop. To redo an existing run: `bin/run.sh layout --run <id> --force --layout blur`, then `bin/run.sh all --run <id>`. See PIPELINE.md.
  - `--clips-per-hour [N]` uses floor(VOD hours) x N for one run (default `1` in config.json, max `6`).
  - `--max-age-days N` skips VODs uploaded more than N days ago (keeps clips fresh).

## 5. Starting a run

There is no active 5 AM schedule. Start runs yourself from the GUI at [http://127.0.0.1:8765](http://127.0.0.1:8765) or with `clips` / `bin/run.sh all --manual`. The Hermes clip-bot cron job is paused; the `launchd/com.clippipeline.daily.plist` file is only a template and is not loaded.

For long runs:
- Keep the Mac **plugged in**.
- `caffeinate -i -s` in `bin/run.sh` stops it from sleeping mid-run. If the lid is closed with no external display, it can still sleep, so leave the lid open or use clamshell mode with a display.
- Do one run from Terminal first. macOS asks once for permission to write to `~/Documents` (where `output_root` saves clips).
- YouTube changes often. The pipeline does **not** auto-upgrade yt-dlp. After a failed `find_vod` / `fetch` / `download` (or a failed GUI search) it diagnoses stale cookies and outdated yt-dlp and appends a `Diagnosis:` block to the log and `RESULT` JSON. Run `clips doctor` anytime to do the same checks without starting a clip run.
  - If you see `COOKIES` or `COOKIES_STALE`, "confirm you're not a bot", or "could not find chrome cookies database", run `clips cookies` once from a terminal that has Full Disk Access (System Settings → Privacy & Security → Full Disk Access). That writes `state/youtube-cookies.txt` for the GUI and `clips`. Do not confuse this with `NO_TRANSCRIPT`, which really means the video has no English captions.
  - If diagnosis reports `YTDLP_OUTDATED`, run `brew upgrade yt-dlp`.
  - The pipeline already rotates through several yt-dlp player clients.

## Layouts and avatar streamers (automatic)
- **Shorter videos:** the search skips VODs under an hour (`min_vod_s`). Add `--any-length` (or `--min-minutes N`) to let shorter regular videos count, e.g. `bin/run.sh all --manual --streamer @handle --topic gta 6 --any-length --clips 6`. A specific `--vod` link never has a minimum length. `--clips N` always sets the exact number of clips and overrides the per-hour rule; without it, a video under an hour gets `min_clips` (2).
- Delivery: all clips and one `Descriptions & Hashtags.txt` go straight into the date folder (`deliver_batch_size: 0`). Setting it to N (e.g. 5) would split them into `Batch 1`, `Batch 2`, ... folders with their own descriptions file.
- The hook text (the big line at the top) shows only for the first `render.hook_seconds` (default 3 s, fades out); set it to 0 in config.json to keep it the whole clip.
- Split layout has no black hook strip (`render.hook_bar_h: 0`): the cam starts at the very top and the hook overlays it briefly.
- Real-webcam creators (Kai) get the **split** layout: the model finds the cam box, with the cam on top and gameplay below. If it can't, the layout falls back to **face**, a 9:16 slice that follows faces.
- Avatar creators (`"facecam": "avatar"` in config.json, e.g. TheBurntPeanut) skip the model and the face detector entirely. They use the **avatar** layout: a full-height gameplay slice with the creator's `avatar_box` (an [x,y,w,h] box at 1920x1080, the corner where the avatar sits on stream) enlarged in the bottom-left behind a white border. Peanut's box is `[296,768,222,312]`.
- Nothing needs to be done by hand; `bin/run.sh all` (daily or `--manual`, including `--streamer @theburntpeanut`) applies this automatically. If QA flags an avatar clip, it re-renders that clip with the face layout once.
- If an avatar streamer moves their overlay, update `avatar_box` in config.json and redo only layout + render for that run: `bin/run.sh layout --run <run_id> --force`, then `bin/run.sh all --run <run_id>`. This does not re-download.
- A new avatar streamer: add a creator entry with `"facecam": "avatar"` and an `avatar_box`. Without an avatar_box, the model and face-crop path runs, which tends to crop a cartoon avatar out.

## Avoiding overlap with the Grok Bot (box) pipeline
The Mac keeps its own `state/used_videos.txt`, and it never reuses an ID in that file. It ships seeded with every video the box
pipeline has used, plus a placeholder `box-sync peanut 2026-11-20` line that makes the Mac start with **Kai Cenat** on 2026-11-20
while the box does TheBurntPeanut. After that, the two stay on opposite creators each day. To block a specific video, append
`VIDEOID kai 2026-11-21`. Delete the placeholder line if the Mac becomes the only pipeline.

## Files
| path | what it is |
|---|---|
| `config.json` | every setting: output folder, topic, keywords, hashtags, creators, counts, yt-dlp, llama-swap, Whisper |
| `bin/run_daily.py` | the pipeline (stages and the `check`/`status`/`yt_auth`/`yt_status`/`upload_queue`/`queue_status`/`enqueue`/`render_example` commands) |
| `bin/youtube_upload.py` | YouTube Data API v3 OAuth 2.0 (PKCE) & resumable Shorts uploader |
| `bin/youtube_queue.py` | persistent upload queue, Pacific-Time quota tracker, and multi-day batch planner |
| `bin/gui.py`, `bin/gui.html`, `bin/gui.sh` | local web GUI for running the pipeline, YouTube OAuth, and Queue & Batch Manager |
| `bin/signals.py` | live-chat velocity, audio-energy spikes, hotspot windowing, silence jump-cutting, and `smart` motion/face tracking |
| `bin/render.py` | cut, dead-air tightening, captions (.ass), audio mastering, punch-in zoom, layouts, encode |
| `bin/thumbnails.py` | Shorts thumbnail candidate extraction, OpenCV/YuNet + vision scoring, color pop, vignette, safe-zone Anton text |
| `bin/llm.py` | llama-swap / llama.cpp client: strict JSON, retries, image input, `--mock-llm` |
| `bin/whisper_backend.py` | mlx-whisper first, then faster-whisper |
| `bin/facetrack.py` | YuNet face tracking for the face-crop layout |
| `bin/run.sh` | caffeinate + logging wrapper |
| `state/used_videos.txt`, `state/layouts.json` | used-video log; each creator's last known facecam box (a fallback if the model's box fails its checks) |
| `work/<run>/` | per-run working files (`run.json` holds the state; safe to delete old ones) |
| `HERMES.md`, `launchd/` | agent instructions and an unused launchd template |
| `examples/` | the 2026-11-19 clips.json, one offline sample section, and its Descriptions & Hashtags |

Rendering uses `libx264`, same as the box. `"encoder": "videotoolbox"` in config.json renders faster on the M1's hardware encoder,
at slightly lower quality per MB.

## Titles are written per clip (automatic)
- After the final ranking picks the clips, each clip gets its own titling call (`title_clip`) that sees ONLY that clip's transcript, so titles, hooks, descriptions and hashtags can't drift onto the wrong clip. The batch titles from the ranking pass are discarded. Config `per_clip_titles` (default true).
- To fix an old run's text: `venv/bin/python bin/run_daily.py retitle --run <run_id>` (add `--only 01,05` for specific clips), then `bin/run.sh all --run <run_id>` (or `render --force` / `qa` / `deliver`) if the clips aren't posted yet (hooks are burned into the video).

## Clip length and clean cuts (automatic)
- Clips are 12-45 s (`clip_min_s`/`clip_max_s`), whatever the story needs; never pad a short complete moment.
- After picking, each clip gets a trim call (`trim_clip`, config `per_clip_trim`) that sees word-level timestamps ±20 s around the rough cut and returns a start at the setup (including the line that triggers the reaction) and an end after the reaction lands. Code then snaps the start to a sentence/speaker boundary and the end to the next speech pause, with short audio fades. The original rough cut is kept in `rough`.
- Redo an old run's cuts: `bin/run_daily.py retrim --run <id> [--only 01,05]`, then `bin/run.sh all --run <id>` (or `layout --force`, `render --force`, `qa`, `deliver`).

## Direct YouTube Shorts upload (optional)
1. **Google Cloud OAuth setup (one-time):**
   - In Google Cloud Console, enable **YouTube Data API v3**.
   - On **OAuth consent screen** (External), add your Google account email under **Audience → Test users** (required while the app is in Testing mode).
   - Under **Clients**, create an OAuth Client ID of type **Desktop app** and download the `client_secret_*.json`.
2. **Connect in the GUI (recommended) or CLI:**
   - Start the GUI with `bin/gui.sh`, expand **5. YouTube Shorts Direct Upload**, load/paste your `client_secret_*.json`, click **Save OAuth Credentials**, then click **Connect YouTube Account**. The topbar pill shows live channel connection status.
   - Or save the file to `state/youtube_client_secret.json` and run `venv/bin/python bin/run_daily.py yt_auth` (check anytime with `yt_status`).
3. **Upload clips, managed storage & multi-day batch queue:**
   - With `youtube.managed_storage: true` (default), delivered clips are staged internally in `state/queued_clips/` and auto-enqueued in `state/upload_queue.json` instead of cluttering `~/Documents/Clips/` in Finder (disable `managed_storage` or pass `--output-root` if you want local Finder exports).
   - With `youtube.auto_cleanup_after_upload: true` and `delete_files_on_remove: true` (defaults), uploaded or deleted clips automatically remove their local MP4s and clean up heavy `work/<run>/` folders once every clip from a run is finished.
   - YouTube Data API v3 grants a dedicated `videos.insert` quota bucket of **100 uploads/day** (resetting at midnight Pacific Time; channels without YouTube Studio Advanced Features may hit a lower ~10–15/day channel cap). You can generate as many clips/runs as you want and drain batches of `max_uploads_per_run` (default `6`) up to `daily_upload_limit` (default `100`) per day across `round_robin` (alternating creators/runs) or `fifo` batches. If a batch or clip fails to upload, un-uploaded clips are automatically returned to the pending queue.
   - Check the multi-day batch forecast & quota countdown: `venv/bin/python bin/run_daily.py queue_status` (or open **Upload Queue & Batch Plan** in `bin/gui.sh`).
   - Drain today's available batch manually: `bin/run.sh upload_queue` (preview first with `--upload-dry-run`), or upload one run with `bin/run.sh upload --run <run_id>`.
   - Auto-upload on `bin/run.sh all`: set `"youtube": {"enabled": true}` in `config.json` (or toggle it in the GUI and click **Save Defaults to config.json**), or pass `--upload` / `--no-upload` per run.
   - **Shorts thumbnails:** The `thumbnail` stage generates a `1080x1920` `.jpg` alongside each clip (`mode: "edited"` adds contrast/color pop, readability vignette, and a safe-zone 2–4 word Anton headline; `mode: "best_frame"` picks the cleanest frame with light color pop only). You can preview, pick candidate frames, or regenerate thumbnails in the GUI's **Upload queue** modal (or run `bin/run.sh thumbnail_queue`). When `thumbnail.upload_to_youtube` is enabled, `upload` waits for YouTube processing and sets the Short thumbnail via `thumbnails.set` (requires a phone-verified channel at `youtube.com/verify`).
   - Optional daily auto-drain via macOS `launchd`: copy `launchd/com.clippipeline.upload-queue.plist` (runs `bin/run.sh upload_queue` daily at 6:00 AM local time).
   - **Notes:** Unverified Google Cloud OAuth apps upload as `private` drafts in YouTube Studio until verified by Google.
