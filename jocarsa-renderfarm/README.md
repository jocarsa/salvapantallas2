# jocarsa | renderfarm v4.1

Linux render farm for websites and local HTML/Canvas animations. Submit jobs using the CLI; the adaptive scheduler launches multiple Chromium + FFmpeg processes as resources permit. The Flask dashboard monitors and controls the scheduler.

Designed for an i7 with 12 logical processors, 8 GB RAM and a GTX 1060. It uses NVIDIA NVENC when available and falls back to CPU encoding in auto mode. The same renderer runs independently without the queue.

## What's new in v4

- Full-viewport workstation for 1920×1080 desktop monitors (also fits the smaller browser viewport): queue on the left, active framebuffers in the middle and job inspector on the right. All three panes scroll independently; the page stays fixed on desktop. Smaller screens use a responsive layout.
- Compact summary and CPU/RAM/GPU/NVENC graphs in the overview strip.
- The scheduler toolbar always displays the parallel/sequential switch and global scheduling pause/resume. Job rows contain direct Hold, Pause and Resume controls; active cards, the framebuffer modal and inspector retain their controls. Delete remains in the inspector.
- The dashboard clearly marks read-only remote connections. All controls are available on loopback or through SSH forwarding; the existing optional authenticated remote-proxy setup is unchanged.

## Features introduced in v3

- Click any active framebuffer (or **Enlarge ↗**) to open a large, continuously refreshed modal. The modal uses the original captured JPEG at job resolution; the other tiles retain small thumbnails. Escape or Close dismisses it.
- Toggle **Parallel: on/off** in the dashboard or CLI. Sequential mode allows at most one live job; switching off parallel processing while several jobs are running lets them finish before admitting more.
- **Pause job / Resume job** on active tiles, in the modal, or in job details. Pending jobs can be held and resumed without changing their original queue position. Filter the queue with **Paused / held**.
- A single `renderfarm.sh` launcher controls both the worker and monitor using the same virtual environment.

## Features carried forward from v2

- Adaptive parallel scheduling, FIFO **start** order; completion order may differ.
- CPU, RAM, GPU and NVENC usage graphs, live and historical (bounded to 600 samples).
- Per-job live JPEG framebuffers, combined FPS and estimated queue completion time.
- Persistent pause/resume of new job admission. Existing jobs continue.
- Delete pending, failed, finished or currently running jobs from the dashboard or CLI. A running job is stopped before its record is removed. **Video files and checkpoints are intentionally retained on disk.**
- Independently finalized, fsynced MP4 checkpoints, automatically recovered after an interrupted render. Complete output is assembled into a single MP4 by stream-copy, not a second encoding pass.
- Automatic v1 SQLite schema migration; the existing four positional CLI arguments and settings still work.

## Installation and upgrade

### Fresh installation (Ubuntu / Debian)

Extract the ZIP and open a terminal in the project directory:

```bash
sudo apt update
sudo apt install python3 python3-venv ffmpeg
cd jocarsa-renderfarm
./install.sh
source .venv/bin/activate
```

If Chromium reports missing shared libraries:

```bash
.venv/bin/python -m playwright install --with-deps chromium
```

### Upgrade from v1, v2 or v3 without losing jobs

Stop the old dashboard and worker (`./renderfarm.sh stop` if you used the launcher, Ctrl+C otherwise, or stop their systemd user services). Back up your existing `data/` directory, including SQLite and videos, to a safe location with enough disk space. You can unzip v4 over the old **project files**, leaving `data/` untouched. Then update dependencies:

```bash
cd jocarsa-renderfarm
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The next CLI, worker or dashboard invocation automatically adds the v3 tables and columns. Keep using the same actual data directory: v1 stores absolute paths to existing output and log files. If installing v4 separately, set `RENDERFARM_DATA=/absolute/path/to/old/data` identically in all terminals/services. Do not have an older worker running while v4 migrates the queue.

## Start the farm

The bundled launcher starts and stops both processes, uses `.venv` automatically, and forwards CLI commands. On first installation run `./install.sh` first.

```bash
chmod +x renderfarm.sh
./renderfarm.sh start
./renderfarm.sh status
./renderfarm.sh add examples/animation.html 1920 1080 60 30 --no-sandbox
./renderfarm.sh stop
```

Open <http://127.0.0.1:5001> after startup. For trusted local HTML only, `--no-sandbox` is a workaround for systems without a usable Chromium sandbox. Prefer retaining the sandbox for arbitrary websites.

You can also start the two services manually:

Terminal 1 — adaptive scheduler:

```bash
source .venv/bin/activate
python render_queue.py worker
```

Terminal 2 — monitor:

```bash
source .venv/bin/activate
python app.py
```

Open <http://127.0.0.1:5001>.

Terminal 3 — submit jobs:

```bash
source .venv/bin/activate
python render_queue.py add examples/animation.html 1920 1080 60
python render_queue.py add /home/josevicente/animations/laberinto.html 1920 1080 120
python render_queue.py add https://jocarsa.com 1920 1080 30 --mode realtime
```

Your known Chromium workaround for trusted, self-contained local HTML is still supported:

```bash
python render_queue.py add examples/animation.html 1920 1080 60 30 --no-sandbox
```

Keep sandboxing enabled for external/untrusted pages; never globally disable AppArmor or run unsandboxed Chromium as a privileged user. If needed, use `--chromium /opt/google/chrome/chrome` with a supported sandbox configuration.

## Adaptive scheduling

By default the worker samples overall machine resources every two seconds, admits at most one new job per sample, and waits ten seconds between admissions while other renders are active. It stops admitting new jobs whenever CPU or RAM reaches the configured limit, or known GPU/NVENC/VRAM usage is saturated while other jobs are active. It never kills jobs simply to lower utilization. Utilization can temporarily overshoot the target because newly launched browsers and encoders consume resources asynchronously.

| Worker option | Default | Purpose |
|---|---:|---|
| `--max-parallel` | 4 | Maximum concurrent jobs; hard cap |
| `--cpu-target` | 92 | CPU admission cutoff (average of latest 3 samples, %) |
| `--min-ram-mb` | 1500 | Minimum available RAM in MiB |
| `--ram-target` | 88 | RAM utilization admission cutoff (%) |
| `--gpu-target` | 95 | GPU utilization cutoff (%) |
| `--nvenc-target` | 90 | Video encoder utilization cutoff (%) |
| `--vram-target` | 90 | GPU memory utilization cutoff (%) |
| `--cooldown` | 8 | Seconds to let a new job stabilize |
| `--sample-interval` | 2 | Resource sampling interval, wall-clock seconds |

Example: a more aggressive scheduler for a dedicated rendering machine:

```bash
python render_queue.py worker --max-parallel 4 --cpu-target 95 --min-ram-mb 1500
```

Example: lower memory pressure:

```bash
python render_queue.py worker --max-parallel 2 --cpu-target 90 --min-ram-mb 2000
```

The scheduler divides available logical CPU threads across the configured parallel limit for jobs whose `--threads` value is automatic. Explicit per-job thread counts are respected. NVENC is tested at the requested resolution before capturing; if unavailable, auto mode uses libx264. Different jobs can compete for GPU encoder sessions and memory; forced GPU jobs report an error if NVENC initialization fails.

CPU/RAM use psutil; NVIDIA telemetry uses nvidia-smi. GPU/NVENC readings not reported by the driver appear as unavailable, not zero. With multiple GPUs, graphs show maximum utilization and the list of detected devices; v3 does not assign jobs to individual GPUs. Resource admission is heuristic, so CPU saturation is a target, not a guarantee. A RAM reserve is important on an 8 GB computer to avoid swap-induced slowdowns.

## Dashboard

- Queue totals, active render progress, live combined capture FPS, rough queue ETA.
- CPU, RAM, GPU and NVENC usage plots with current values and admission thresholds. Historical samples remain visible if the worker is offline; latest values are marked unavailable when stale.
- One active-render tile per job, with a thumbnail from the actual captured frame, progress, FPS, speed, ETA and durably checkpointed duration.
- Select a job to view its configuration, captured frames, checkpoint status, logs, final video and available recovered video. Completed MP4s support playback, range requests and downloads.
- Use **Pause scheduling** to prevent new jobs from launching. Running jobs finish normally. Resume persists across application restarts.
- Select a job and use **Delete job** to remove it. Running jobs receive a stop request and disappear once the renderer exits. Confirmation explicitly states that files are retained. Clean up orphaned output directories manually after checking your backups.

### Individual pauses and sequential mode

These controls are independent of **Pause scheduling** (which only prevents new admissions). The job pause request is persisted in SQLite. An active renderer finishes its current screenshot, drains its bounded JPEG queue into FFmpeg, closes and fsyncs the open MP4 checkpoint, and then waits without capturing or encoding further frames. Resuming keeps the same browser context, the same render attempt and the next frame index; there is no duplicate capture or discarded checkpoint. It may take several seconds to reach **Paused**, especially while loading or encoding a large frame. Finalizing/assembling jobs cannot be paused.

A live paused browser still holds RAM and occupies a concurrency slot, including the sole slot in sequential mode. Resume or delete it to release the slot. The encoder is released at the checkpoint boundary. Fast mode stops advancing Playwright's virtual clock, but arbitrary external activity can still change web state; in realtime mode the page may continue to animate while capture is paused. This is a capture pause, not a VM snapshot. A power interruption retains finalized segments and the pause request, but the live browser state cannot be restored: the job is held pending for a new attempt after restart.

Only two JPEG snapshots per attempt are kept (full resolution and thumbnail), refreshed together at the configured preview interval. Full-resolution snapshots add periodic disk writes and are transferred to the dashboard only when requested by the modal; no extra browser screenshot is taken. Old v2 attempts without a native-size frame fall back to their thumbnail.

The whole-queue ETA is an approximation based on outstanding resolution-weighted frame counts and current aggregate capture throughput. If no live speed is known, it uses the median historical single-job rate; before any measurements, when scheduling is paused with pending jobs, any job is paused/held, or while offline, the ETA is unavailable. It excludes future initialization, checkpoint merge time and changing resource utilization. It is not a guaranteed completion time.

The monitor binds to loopback by default and has no user authentication. Use SSH forwarding to control it from another computer:

```bash
ssh -L 5001:127.0.0.1:5001 user@rendercomputer
```

Then visit <http://127.0.0.1:5001>. To expose a read-only remote view on a trusted LAN, run `python app.py --host 0.0.0.0`. Remote mutations are blocked by default. Only enable `--allow-remote-control` behind a properly authenticated reverse proxy; the dashboard itself has no login. Do not expose it directly to the internet. Mutating requests use a same-origin token and local-host checks by default.

## Durable video recovery

The renderer encodes directly into independently playable segments. Default checkpoint duration is 10 **seconds of video**, not necessarily 10 wall-clock seconds (fast mode advances virtual time). Each segment is closed by FFmpeg, synchronized to disk, and atomically renamed from `.part.mp4` to a numbered `.mp4`. Its checkpoint folder is also synchronized to disk. The dashboard distinguishes captured frames from finalized checkpoint frames.

Once all segments are complete, FFmpeg joins the H.264 streams without recompressing. The final file is checked for its exact frame count, fsynced and atomically renamed. Only after the completion report is also committed are the temporary checkpoints removed. This may require approximately twice the final video's disk space during assembly, in addition to earlier failed attempts.

If a power loss, process kill or other interruption occurs:

1. Closed checkpoints remain on disk. The current unclosed chunk is ignored during recovery.
2. On restart, the scheduler inspects jobs that had been rendering. Already committed final output is recognized; otherwise it assembles the contiguous saved segment prefix as a separate `recovered.mp4`.
3. Interrupted jobs return to pending and can start again from the beginning. On normal renderer failure, the job is marked failed and can be retried.
4. The dashboard exposes the recovered movie as a separate download. The best recovered duration remains available across later attempts.

**This recovers rendered footage, not Chromium's complete live state.** Arbitrary JavaScript, randomness, network requests and browser media state cannot safely be resumed at the exact interrupted frame. v3 therefore does not append a newly generated animation to the saved video. The worst-case unrecovered interval includes the current unfinished chunk and any frames queued but not yet written. Storage failures or corruption can still defeat fsync; keep backups.

Use smaller checkpoints when the captured output is especially valuable:

```bash
python render_queue.py add animation.html 1920 1080 600 --checkpoint-seconds 5
```

Manual recovery of the latest attempt, or a specific attempt:

```bash
python render_queue.py recover 12
python render_queue.py recover 12 --attempt 1
```

For a standalone render with no database, preserve its `*.checkpoints` folder, and run in the project directory:

```bash
python -c 'from checkpoints import join_segments; print(join_segments("/path/to/animation_123.checkpoints", "/path/to/recovered.mp4"))'
```

## Rendering arguments

```text
python render_queue.py add SOURCE WIDTH HEIGHT DURATION [options]
```

Source can be an absolute or relative HTML path, file URI or HTTP(S) URL. Duration is seconds, including decimals. Local paths are canonicalized at submission; keep HTML and assets available until rendering finishes.

| Option | Default | Description |
|---|---|---|
| `--fps` | 30 | Output frames per second (1–120) |
| `--mode` | fast | Virtual-clock fast mode or realtime |
| `--encoder` | auto | auto, gpu or cpu |
| `--quality` | 18 | H.264 CQ/CRF; lower means higher quality |
| `--jpeg-quality` | 85 | Screenshot JPEG quality |
| `--threads` | 0 | CPU encoder threads; automatic when 0 |
| `--buffer` | 16 | Maximum buffered JPEG frames per job |
| `--settle` | 0 | Additional virtual/real seconds after navigation |
| `--checkpoint-seconds` | 30 | Segment length in video seconds (1–600) |
| `--preview-interval` | 5 | Live JPEG interval in wall seconds; 0 disables |
| `--chromium` | bundled | Optional system executable |
| `--no-sandbox` | off | Disable browser sandbox, trusted isolated content only |

```bash
# Force NVIDIA NVENC
python render_queue.py add animation.html 1920 1080 60 --encoder gpu

# Force CPU with explicit threads
python render_queue.py add animation.html 1920 1080 60 --encoder cpu --threads 4

# Vertical video
python render_queue.py add animation.html 1080 1920 60 --fps 30

# Queue all local HTML files
for html in /home/josevicente/animations/*.html; do
  [ -f "$html" ] || continue
  python render_queue.py add "$html" 1920 1080 60
done
```

Virtual time controls supported JavaScript timers and requestAnimationFrame. Native CSS/compositor animations, media playback, networking and other time sources may not follow it. Use realtime for incompatible pages. In realtime mode, missed frame slots repeat the previous image to avoid accelerating the output. Audio is not recorded. Output duration is rounded to a whole frame and odd dimensions are padded to the nearest even dimensions. Output FPS is not necessarily the actual unique capture rate.

## Queue CLI

```bash
python render_queue.py list
python render_queue.py list --status pending
python render_queue.py show 1
python render_queue.py stats
python render_queue.py pause
python render_queue.py resume
python render_queue.py pause 1
python render_queue.py resume 1
python render_queue.py parallel off
python render_queue.py parallel on
python render_queue.py parallel status
python render_queue.py delete 1
python render_queue.py cancel 2
python render_queue.py retry 2
python render_queue.py log 1 --follow
python render_queue.py recover 1
```

`cancel` applies only to pending jobs (the record remains). `delete` removes the record, stopping a running job if necessary, but preserves files. `retry` applies to failed or cancelled jobs, moves them to the end of the pending queue and retains recovered files. `worker --once` drains the queue and exits when empty; resource limits and persisted pauses still apply; held jobs must be resumed or removed before the queue is empty.

Press Ctrl+C or send SIGTERM to stop the scheduler. Active render processes are terminated, their checkpoints recovered where possible, and jobs returned to pending. A file lock guards against two scheduler instances claiming the same queue. Render processes inherit the lock, so a new scheduler waits for orphaned renderers to exit before recovering.

Standalone rendering:

```bash
python record_web.py examples/animation.html 1920 1080 15 --output-dir ./exports
```

## Data layout

```text
jocarsa-renderfarm/
├── app.py                     Flask monitor/API
├── render_queue.py            Adaptive scheduler and CLI
├── record_web.py              Capture and segmented encoder
├── checkpoints.py             Durable chunk commit and recovery
├── resources.py               CPU/RAM/NVIDIA sampling
├── install.sh
├── requirements.txt
├── templates/index.html
├── static/style.css
├── static/app.js
├── examples/animation.html
├── tests/
├── systemd/
└── data/
    ├── render_queue.sqlite
    ├── worker.lock
    ├── logs/job_000001_attempt_001.log
    └── videos/job_000001/attempt_001/
        ├── progress.json
        ├── preview.jpg
        ├── full-preview.jpg
        ├── animation_1797618600.checkpoints/  (during render or after failure)
        │   ├── segment_00000001.mp4
        │   └── segment_00000002.part.mp4
        ├── animation_1797618600.mp4           (completed)
        └── recovered.mp4                      (interrupted attempt)
```

Set `RENDERFARM_DATA=/absolute/path/to/data` for a separate storage disk and use the same value in worker, dashboard and CLI.

## Optional systemd startup

Example user service units are in `systemd/`. They assume the project is in `~/jocarsa-renderfarm`; edit their path and worker arguments if needed.

```bash
mkdir -p ~/.config/systemd/user
cp systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now jocarsa-renderfarm-worker.service jocarsa-renderfarm-monitor.service
journalctl --user -u jocarsa-renderfarm-worker.service -f
```

An administrator can enable lingering with `sudo loginctl enable-linger "$USER"` to start user services before login.

## Tests and verification

```bash
python -m unittest discover -s tests -v
```

Automated tests cover persistent individual holds, sequential admission, schema migration, full-resolution preview endpoints, FIFO, resource admission, pause/resume/delete, crash recovery, exact H.264 frame counts, Flask routes, path restrictions and range downloads. Development smoke tests ran real Chromium and FFmpeg in two concurrent jobs at 640×360/15 FPS, confirmed the expected frame counts, tested fast rendering, and simulated a power interruption by forcibly killing the scheduler and renderer. Three finalized checkpoints were recovered into a playable 45-frame, 3-second MP4. The dashboard was exercised in a real browser.

V3 validation also exercised the full-resolution modal, switched from sequential to parallel and back, paused a real Chromium capture with all captured frames checkpointed, resumed it and verified both output frame counts.

NVIDIA hardware encoding and driver telemetry remain unverified on an actual GTX 1060. Test performance on your machine, and increase the cap gradually while watching RAM and GPU load.

Quick GPU checks:

```bash
nvidia-smi
ffmpeg -encoders | grep nvenc
nvidia-smi dmon -s u
```

V4 dashboard verification used a seeded queue with 64 jobs and four sample active frames. Chromium viewport tests at 1920×1080, 1920×945 and 1366×768 confirmed zero page-level horizontal/vertical overflow; the four previews also fit without scrolling at the two 1920-wide sizes. The 390×844 mobile layout was checked for horizontal overflow. Browser tests exercised the Flask scheduler toggle, parallel toggle, pending hold/resume, live job pause/resume, modal, inspector and deletion. This UI test uses simulated render state; the v3 renderer and its cooperative checkpoint implementation are unchanged.

## Reliability update

The launcher now supervises both Python services and restarts unexpected exits after five seconds. Stop with the launcher before replacing source files. The existing data directory and database are unchanged. The worker detects stalled renderers (300 seconds without stage/frame/checkpoint/byte progress by default; 1800 seconds for assembly), terminates them and attempts checkpoint recovery. Stalled jobs are marked failed, not retried indefinitely; use `retry ID` to retry. Intentional pauses are exempt. Configure with `--stall-timeout 600 --assembly-timeout 3600`. CPU admission thresholds apply to additional concurrent jobs; RAM protection remains active even for the first job. Checkpoint concatenation has a fixed 1800-second timeout. The renderer monitors its parent and kills its process group if the worker disappears. Use either systemd or the shell launcher, not both. The shell launcher restarts exited services, but does not detect every possible live scheduler deadlock or uninterruptible kernel I/O.

### Emergency reset commands

- `./renderfarm.sh hard-reset [worker options]`: force-stop launcher-managed processes and restart, preserving data. Interrupted jobs follow the existing startup recovery logic.
- `./renderfarm.sh clean --yes [worker options]`: permanently delete all queue data, completed videos, checkpoints and logs, then restart. Only the default, non-symlink project data directory is accepted. Source files and virtual environment are retained.
- These commands target launcher-managed processes on Linux, not independently configured systemd services. Stop any external service first. Supply worker options again if needed.

### Output FPS per job

`./renderfarm.sh add examples/animation.html 1920 1080 60 25` submits 60 seconds at 25 FPS. The optional fifth positional argument accepts integers from 1 to 120; omission defaults to 30. `--fps 25` remains supported. Conflicting values are rejected.

## Change parallel limit without restarting

```bash
./renderfarm.sh parallel 8       # enable parallel mode with up to 8 simultaneous jobs
./renderfarm.sh parallel 2       # lower limit; running jobs are not interrupted
./renderfarm.sh parallel status  # configured and effective limits
./renderfarm.sh parallel off     # sequential mode (effective limit 1)
./renderfarm.sh parallel on      # restore remembered parallel limit
```

The dashboard has a **Max jobs** numeric field (1–32) and an Apply button.
These settings are stored in SQLite and take effect on the next scheduler
admission cycle. Resource thresholds and launch cooldown remain in force.
Lowering the limit drains existing jobs naturally, including paused jobs
(which occupy their slots until resumed/finished). Numeric changes enable
parallel mode, but do not resume globally paused scheduling.

The startup option `--max-parallel` seeds the limit on the first worker start
when no persistent limit exists; once saved, the database value wins even
after a supervisor restart. To change it thereafter, use `parallel N`.
A full `clean --yes` resets the limit. Individual FFmpeg thread counts on
already-running jobs do not change; automatic thread allocation for new
jobs uses the current effective concurrency limit.


## Performance update (enabled by default)

Submit exactly as before:

```bash
./renderfarm.sh add animation.html 1920 1080 60 30
```

New jobs automatically use auto capture, JPEG quality 85, 16 buffered frames,
5-second live preview updates, 30-video-second durable checkpoints and
automatic NVENC/CPU selection. Existing queued jobs keep their saved quality,
buffer, preview and checkpoint settings, but use auto capture if the option
is absent. The final encoding CRF/CQ is unchanged. Intermediate JPEG quality
is lower, so very fine textures can show extra compression artifacts, and an
interruption can lose up to a longer unfinished checkpoint.

- `--capture auto` (default): checks a simple full-viewport 2D canvas for
  compatible styling, compares the first four frames to the composited
  screenshot, tests which method is faster, and periodically validates the
  chosen fast path. Falls back to screenshots on differences, overlays,
  unsupported content or extraction errors. Complex CSS, WebGL and multi-canvas
  pages deliberately use screenshots. This is a conservative heuristic, not
  a mathematical guarantee of pixel identity; use screenshot mode for strict
  compositor fidelity.
- `--capture screenshot`: always use the full browser viewport.
- `--capture canvas`: requests direct 2D canvas capture without compositing
  comparisons; falls back if extraction is not possible. It may omit overlays.
- Every job's log and attempt progress.json report capture method and average
  time per output frame spent advancing the clock, capturing, updating preview
  and waiting to enqueue. These figures are not independent GPU timings.
- FFmpeg uses bounded input decoding/filter threads, buffered segment writes
  and avoids faststart relocation on intermediate files. Final MP4s retain
  faststart and validation; closed checkpoints still use durable rename.

The scheduler automatically compares resolution-weighted frame deltas for
stable rendering cohorts. When adding a job causes a sustained degradation
of more than 12%, it temporarily reduces the admission ceiling for 90 seconds,
allowing current jobs to drain naturally, then tries again. It never interrupts
active jobs, never raises your configured parallel limit and retains the CPU,
RAM, GPU and NVENC safeguards. Short or heterogeneous jobs may not produce
a useful comparison; the existing resource-based policy still applies.
The dashboard shows the lowered tuning ceiling when active. Opt out with
`./renderfarm.sh start --no-throughput-tuning`. Normal start enables it.

Inspect the timing summary with `./renderfarm.sh log ID`. For benchmarking
the same input on your server, submit two jobs with identical options except
`--capture auto` versus `--capture screenshot`, ideally running one at a time.
Compare wall time and capture FPS, not just output FPS. Restore parallel mode
after the comparison.
