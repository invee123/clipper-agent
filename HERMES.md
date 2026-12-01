# Hermes instructions: daily clip run

You (Hermes) supervise a deterministic pipeline in `~/Projects/clipper-agent`. The scripts do all downloading,
cutting, captioning, rendering and saving. The pipeline itself calls llama-swap / llama.cpp (`swift-1.5-qwen3.8-27b`) for the
judgment calls (picking moments, titles, facecam box, frame QA). **Do not edit videos yourself and do not
rewrite the scripts.** Your job: start the run, watch it, retry what failed, and report.

## Model
The pipeline uses llama-swap (llama.cpp) at `http://127.0.0.1:8080/v1`, model `swift-1.5-qwen3.8-27b` (vision; stay within 65K context). llama-swap loads models on demand; the first request may take tens of seconds.
If you run Hermes on a local model for this job, use the same llama-swap provider/endpoint and Swift so only one model is ever loaded. Do not load other big models at the same time — a request to a different model unloads Swift, and two large models will not fit comfortably in 64 GB.
Check that llama-swap is up with: `curl -s http://127.0.0.1:8080/v1/models`

## Daily run
1. Start it in the background (it takes 1-2 hours; most of that is the model reading the transcript):
   `cd ~/Projects/clipper-agent && bin/run.sh all`
   Run this as a background process, not a foreground command with a short timeout.
2. Every ~5 minutes check progress: `tail -n 20 ~/Projects/clipper-agent/logs/run-$(date +%F).log`
3. When it exits, read the last line, which starts with `RESULT {...}` (JSON):
   - `ok: true` and `delivered_to` set: done. Exit code 2 means fewer clips than planned (2 per full VOD hour); that is still a success.
   - `ok: false`: look at `error` and `stages_done`, then follow the table below.
4. Report to the user in 3-6 lines: the folder (`delivered_to`), the source VOD link, the clip titles
   (`~/Projects/clipper-agent/venv/bin/python bin/run_daily.py status` shows `picks`), any `issues`, and a reminder to space the posts out across the day.

## Manual (on-demand) run
When the user asks for clips outside the schedule ("make clips now", "run a manual batch", "do one from <link>"):
1. Start it in the background: `cd ~/Projects/clipper-agent && bin/run.sh all --manual` (plus any options below), e.g.
   `bin/run.sh all --manual --streamer @xQc --topic Minecraft`
   - It saves to `~/Documents/Clips/<date> - MANUAL/` (a second manual run that day goes to `<date> - MANUAL 2`).
   - It never touches the scheduled run's folder or work files, and it doesn't change which creator the daily run uses next.
   - It skips VODs already used (daily or manual) and marks its own VOD as used.
2. Pass through what the user asks for, if anything:
   - a specific video: `--vod <VIDEO_ID>` (the part after `v=` in a YouTube link)
   - a streamer: `--streamer "<name>"`. Best is their YouTube `@handle` or channel URL (e.g. `--streamer @xQc`
     or `--streamer https://www.youtube.com/@IShowSpeed`); a plain name also works (it guesses the handle and
     searches YouTube). `kai` / `peanut` use the configured channels. Only that streamer is searched.
   - the content: `--topic "<game or subject>"` (e.g. `--topic Minecraft`, `--topic "Fortnite"`) is optional.
     If you pass it, the search only picks VODs whose title mentions it. Use `--topic any` for the streamer's latest
     long stream on any subject. If the title wording differs, add `--keywords "word one,word two"`.
     Without `--topic` / `--keywords`, the daily or manual run does not filter videos by subject; after the video is
     fetched, the topic and hashtags are inferred from its title, description, tags, channel and transcript.
     Hashtags are #shorts plus topic-relevant tags (not generic #streamer filler). A named setup in
     `config.json` -> `topic_presets` (e.g. GTA 6) is used only when the user passes `--topic`.
   - an exact count: `--clips N`; otherwise it's 2 per full VOD hour (`--clips-per-hour N` to change the rate)
3. Monitor, retry and report exactly like the daily run (log: `logs/run-$(date +%F).log`). To resume or re-run
   a stage of a manual run, use `--run <run_id>` (from the RESULT line, e.g. `2026-11-20-manual`); the
   streamer/topic it was started with are remembered, so don't repeat them.
4. If the scheduled 5 AM run is due while a manual run is still going, let the manual one finish first,
   then start the daily run. Never run two at once (they share llama-swap, Swift, and the GPU).

- **Shorter videos:** the search skips VODs under an hour (`min_vod_s`). Add `--any-length` (or `--min-minutes N`) to let shorter regular videos count, e.g. `bin/run.sh all --manual --streamer @handle --topic gta 6 --any-length --clips 6`. A specific `--vod` link never has a minimum length. `--clips N` always sets the exact number of clips and overrides the per-hour rule; without it, a video under an hour gets `min_clips` (2).

## Inspecting candidates ("what will find_vod pick?")
Filter with cheap flat-playlist data BEFORE fetching full per-video metadata — never parse a video that is
already disqualified. `choose_vod` walks candidates newest-first and skips on these checks, in order:
1. List each channel's `/streams` then `/videos` (depth `vod_list_depth`) via
   `yt-dlp --no-warnings --ignore-config --flat-playlist --playlist-end 15 -J <channel>/<tab>`.
2. Skip if the ID is in `state/used_videos.txt`, the title fails the topic keyword check (only when `--topic`/`--keywords` was given), duration is under
   `min_vod_s`, or flat `live_status` is `is_live`.
3. Only then fetch full metadata (`-J --skip-download`) and re-check: `live_status` must not be
   `is_live` / `is_upcoming` / `post_live`, duration ≥ `min_vod_s`, and (only if a topic was given) title still on-topic.

## Layouts and avatar streamers (automatic)
- Delivery: all clips and one `Descriptions & Hashtags.txt` go straight into the date folder (`deliver_batch_size: 0`). Setting it to N (e.g. 5) would split them into `Batch 1`, `Batch 2`, ... folders with their own descriptions file.
- The hook text (the big line at the top) shows only for the first `render.hook_seconds` (default 3 s, fades out); set it to 0 in config.json to keep it the whole clip.
- Split layout has no black hook strip (`render.hook_bar_h: 0`): the cam starts at the very top and the hook overlays it briefly.
- Real-webcam creators (Kai) get the **split** layout: the model finds the cam box, with the cam on top and gameplay below. If it can't, the layout falls back to **face**, a 9:16 slice that follows faces.
- Avatar creators (`"facecam": "avatar"` in config.json, e.g. TheBurntPeanut) skip the model and the face detector entirely. They use the **avatar** layout: a full-height gameplay slice with the creator's `avatar_box` (an [x,y,w,h] box at 1920x1080, the corner where the avatar sits on stream) enlarged in the bottom-left behind a white border. Peanut's box is `[296,768,222,312]`.
- Nothing needs to be done by hand; `bin/run.sh all` (daily or `--manual`, including `--streamer @theburntpeanut`) applies this automatically. If QA flags an avatar clip, it re-renders that clip with the face layout once.
- If an avatar streamer moves their overlay, update `avatar_box` in config.json and redo only layout + render for that run: `bin/run.sh layout --run <run_id> --force`, then `bin/run.sh all --run <run_id>`. This does not re-download.
- A new avatar streamer: add a creator entry with `"facecam": "avatar"` and an `avatar_box`. Without an avatar_box, the model and face-crop path runs, which tends to crop a cartoon avatar out.

## When something fails
Re-running is always safe: finished stages are skipped and the run resumes where it stopped.
Run a single stage with `bin/run.sh <stage>` (find_vod, fetch, pick, download, layout, render, qa, deliver).
Add `--force` to redo a stage (this also clears the stages after it).

| error / symptom | what to do |
|---|---|
| llama-swap not reachable / HTTP errors | Check `curl -s http://127.0.0.1:8080/v1/models` lists `swift-1.5-qwen3.8-27b`. If not, start your llama-swap service. First request may take tens of seconds while Swift loads. Then re-run `bin/run.sh all`. Do not load other big models during a run. |
| `DOWNLOAD_FAILED`, "Sign in to confirm you're not a bot", HTTP 403 | `brew upgrade yt-dlp`, re-run. If it still fails, set `"cookies_from_browser": "chrome"` (or `"safari"`) in config.json and re-run |
| `NO_TRANSCRIPT` / `NO_MOMENTS` | `all` already tries up to 2 other VODs. If it still fails, re-run with `--creator peanut` or `--creator kai` (the other one) |
| No unused VOD found | report it; do not lower the bar. The daily run no longer needs a topic to discover VODs (it takes the next unused long video from the rotating creators, then infers the topic). For a manual run with `--topic`, suggest a channel URL, `--keywords`, `--topic any`, or a specific `--vod` link |
| one clip `render failed` | `bin/run.sh render`, then `bin/run.sh qa` and `bin/run.sh deliver` |
| a stage keeps failing after 2 retries | stop and report the last 30 log lines |

Never delete `state/used_videos.txt` or anything in `~/Documents/Clips`. Never post or upload anything.

## Scheduling it with Hermes cron (optional)
`hermes cron create "0 5 * * *" "Follow ~/Projects/clipper-agent/HERMES.md: run the daily clip pipeline and report the result."`
You can also skip Hermes completely: the launchd job in `launchd/com.clippipeline.daily.plist` runs
`bin/run.sh all` at 5:00 AM on its own, and the pipeline sends a macOS notification when it's done or if it fails.
Use one scheduler or the other, not both.

## Titles are written per clip (automatic)
- After the final ranking picks the clips, each clip gets its own titling call (`title_clip`) that sees ONLY that clip's transcript, so titles, hooks, descriptions and hashtags can't drift onto the wrong clip. The batch titles from the ranking pass are discarded. Config `per_clip_titles` (default true).
- To fix an old run's text: `venv/bin/python bin/run_daily.py retitle --run <run_id>` (add `--only 01,05` for specific clips), then `bin/run.sh all --run <run_id>` if the clips aren't posted yet (hooks are burned into the video).

## Clip length and clean cuts (automatic)
- Clips are 12-45 s (`clip_min_s`/`clip_max_s`), whatever the story needs; never pad a short complete moment.
- After picking, each clip gets a trim call (`trim_clip`, config `per_clip_trim`) that sees word-level timestamps ±20 s around the rough cut and returns a start at the setup (including the line that triggers the reaction) and an end after the reaction lands. Code then snaps the start to a sentence/speaker boundary and the end to the next speech pause, with short audio fades. The original rough cut is kept in `rough`.
- Redo an old run's cuts: `bin/run_daily.py retrim --run <id> [--only 01,05]`, then `bin/run.sh all --run <id>`.
