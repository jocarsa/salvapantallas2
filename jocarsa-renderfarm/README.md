# jocarsa | renderfarm

Render websites and local HTML animations into MP4 videos using a permanent FIFO queue. The Python CLI submits jobs to SQLite, a separate worker processes one job at a time, and the read-only Flask dashboard monitors progress from the browser.

Designed for Linux, particularly an Intel i7 with 12 logical processors, 8 GB RAM and an NVIDIA GTX 1060. The renderer tests NVENC at the requested resolution before starting, uses hardware H.264 encoding when available, and otherwise falls back to CPU encoding. It keeps only a bounded queue of JPEG frames in RAM and streams those frames directly into FFmpeg. No intermediate WebM is created.

## Quick start (Ubuntu / Debian)

Extract the ZIP and open a terminal in the `jocarsa-renderfarm` directory.

```bash
sudo apt update
sudo apt install python3 python3-venv ffmpeg
./install.sh
source .venv/bin/activate
```

If Chromium reports missing shared libraries, install the Playwright browser dependencies using the same environment:

```bash
.venv/bin/python -m playwright install --with-deps chromium
```

Run the worker in terminal 1:

```bash
source .venv/bin/activate
python render_queue.py worker
```

Run the dashboard in terminal 2:

```bash
source .venv/bin/activate
python app.py
```

Open <http://127.0.0.1:5000> in your browser. The dashboard starts independently of the worker and automatically refreshes every two seconds.

Submit jobs from terminal 3 (or any terminal using the same Python environment):

```bash
source .venv/bin/activate
python render_queue.py add examples/animation.html 1920 1080 10
python render_queue.py add /home/josevicente/animations/laberinto.html 1920 1080 60
python render_queue.py add https://jocarsa.com 1920 1080 30 --mode realtime
```

All commands return immediately after adding the job. The worker claims the oldest pending job, completes it, then advances to the next. If there are no jobs, it waits with a one-second polling interval.

## Dashboard

- Worker online / offline / idle status and heartbeat.
- Active render showing captured frame count, percentage, FPS, speed multiplier, estimated remaining time, current output file size and detected encoder.
- Totals for pending, rendering, completed and failed jobs; status filters and search (up to 1,000 jobs, with active and pending first).
- Job inspector with configuration, attempts, dates, error messages and the last 24 KB of the job's log.
- HTML5 playback and MP4 download for successfully completed jobs (HTTP range requests supported).
- No UI commands to submit, cancel, retry or otherwise change the queue. Those operations are CLI-only.

The Flask server binds to loopback by default; it has no authentication. To monitor another render computer securely, use SSH port forwarding from your local computer:

```bash
ssh -L 5000:127.0.0.1:5000 user@rendercomputer
```

Then use <http://127.0.0.1:5000>. To expose it on a trusted LAN instead, `python app.py --host 0.0.0.0 --port 5000` is possible, but anyone with access to that port can inspect job URLs, logs and videos. Do not expose this unauthenticated development server to the public internet. Use an authenticated reverse proxy and a production WSGI server for multi-user deployment.

## Rendering CLI

```text
python render_queue.py add SOURCE WIDTH HEIGHT DURATION [options]
```

The four positional arguments are required. The source can be an absolute or relative HTML path, a file URI, or an HTTP(S) URL. Duration is in seconds, including decimals. Local paths are canonicalized at submission, so the worker can launch each job in its own directory. Keep the HTML and its assets at that location until rendering has completed; sources are not copied automatically.

| Option | Default | Description |
|---|---|---|
| `--fps` | `30` | Output frame rate (1–120) |
| `--mode` | `fast` | Virtual-clock rendering (`fast`) or wall-clock capture (`realtime`) |
| `--encoder` | `auto` | Try NVIDIA NVENC then CPU (`auto`), force NVENC (`gpu`), force CPU (`cpu`) |
| `--quality` | `18` | H.264 CQ/CRF, lower means higher quality and generally more storage |
| `--jpeg-quality` | `92` | Screenshot JPEG quality (1–100) |
| `--threads` | `0` | CPU encoding threads (`0` selects available logical CPUs) |
| `--buffer` | `8` | Maximum queued JPEG frames (1–32) |
| `--settle` | `0` | Additional virtual or real seconds after DOM content loads |
| `--chromium` | bundled | Optional absolute path to a system Chromium executable |
| `--no-sandbox` | off | Explicitly disable the Chromium sandbox, for trusted content only |

Use the defaults initially, then compare actual render speed and quality. The renderer cannot guarantee that Chromium uses the GPU for rasterization on every driver configuration.

```bash
# 1080p 60 seconds, hardware acceleration if usable
python render_queue.py add examples/animation.html 1920 1080 60 --encoder auto

# Force NVIDIA hardware encoder (fail if unavailable)
python render_queue.py add examples/animation.html 1920 1080 60 --encoder gpu

# Use CPU with 12 threads
python render_queue.py add examples/animation.html 1920 1080 60 --encoder cpu --threads 12

# Record a site normally, with five seconds of pre-roll
python render_queue.py add https://jocarsa.com 1920 1080 30 --mode realtime --settle 5

# Vertical video
python render_queue.py add examples/animation.html 1080 1920 15 --fps 30
```

## Queue CLI

```bash
python render_queue.py list
python render_queue.py list --status pending
python render_queue.py show 1
python render_queue.py stats
python render_queue.py log 1
python render_queue.py log 1 --follow
python render_queue.py cancel 2
python render_queue.py retry 2
```

`cancel` applies only to pending jobs. `retry` applies only to failed or cancelled jobs and places them at the end of the queue. `worker --once` drains existing jobs and exits when the queue is empty, useful for testing or batch execution.

Press Ctrl+C or send SIGTERM to stop the worker. It terminates the child process group, returns the active job to pending and retains the partial attempt. On startup it recovers interrupted rendering jobs. Every retry renders from the beginning. An exclusive file lock prevents accidentally starting two workers against the same data directory; a child inherits the lock to guard against a duplicate render after an abrupt worker crash. A failure does not stop subsequent jobs.

### Batch submission

```bash
for html in /home/josevicente/animations/*.html; do
  [ -f "$html" ] || continue
  python render_queue.py add "$html" 1920 1080 60 --encoder auto
done
```

## Standalone renderer

The same renderer can run without the queue or Flask:

```bash
python record_web.py examples/animation.html 1920 1080 15 --output-dir ./exports
```

By default standalone output goes to the current working directory. During recording a fragmented MP4 is progressively written with a `.partial.mp4` suffix, then renamed to the final name only when FFmpeg exits successfully. A failed/interrupted partial is not advertised as a completed video. Completed names are based on the source plus a Unix epoch timestamp. Odd resolutions are padded up to the nearest even dimensions for H.264/yuv420p compatibility.

### What "fast" mode means

The Playwright virtual clock is paused before navigation and advanced to the intended millisecond timestamp for every frame. This is most suitable for JavaScript/Canvas animations using supported timers and `requestAnimationFrame`. There is no intentional real-time sleep, so output may render faster or slower than real time while the generated video has a fixed target frame rate and duration (rounded to a whole frame). Native CSS/compositor animations, media playback, networking, workers or other time sources may not follow the virtual clock. Some websites need `--mode realtime`, especially if their initialization depends on active timers or network state. The browser navigation timeout is 60 seconds.

In `realtime` mode, missed frame slots repeat the previous image to avoid accelerating the output timeline; high-resolution/slow captures can therefore have duplicate frames. Screenshot capture is the primary potential bottleneck. `--fps 60` is not a guarantee of 60 unique screenshots per actual second. Even with NVENC, JavaScript and screenshot processing do not automatically use every CPU core.

Audio is not recorded. The dashboard's progress is based on frames submitted to the encoding queue, and 100% can be shown during finalization before the completed video becomes available. FPS/speed are average capture-throughput indicators, not hardware utilization. ETA excludes initial navigation and final container closure, and will fluctuate. NVENC automatic fallback happens at startup; a later encoding failure is logged and the job can be retried with CPU.

### Troubleshooting

```bash
nvidia-smi
ffmpeg -encoders | grep nvenc
nvidia-smi dmon -s u
```

If NVENC is listed but initialization fails, check your driver and FFmpeg's supported NVENC SDK; auto mode uses libx264 if the test fails. Older FFmpeg builds without the `p1` preset will also fall back to CPU. Try `--encoder cpu` if needed. If browser installation fails, install the required Chromium build with Playwright, or use `--chromium /path/to/chromium`. Chromium sandboxing is enabled by default; if unsupported by a restricted machine, fix its sandbox/user namespace configuration. Only use `--no-sandbox` with HTML you trust, in an isolated unprivileged environment.

## Data layout

```text
jocarsa-renderfarm/
├── app.py                       Flask monitor
├── render_queue.py              CLI and worker
├── record_web.py                progressive rendering engine
├── install.sh
├── requirements.txt
├── README.md
├── templates/index.html
├── static/style.css
├── static/app.js
├── examples/animation.html
├── tests/test_renderfarm.py
└── data/                        automatically created; persists on disk
    ├── render_queue.sqlite
    ├── worker.lock
    ├── logs/job_000001_attempt_001.log
    └── videos/job_000001/attempt_001/
        ├── progress.json
        └── animation_1797618600.mp4
```

Set `RENDERFARM_DATA=/absolute/path/to/data` if you want to store queue state and video output on a separate disk. Set the same variable in **all three processes** (worker, Flask, CLI). Back up the data directory when the worker is stopped. Deleting that directory removes queue history and rendered videos; the project itself does not automatically delete files or old attempts.

## Optional automatic startup (systemd user services)

The `systemd/` directory contains example units for the worker and monitor. They assume the project is in `~/jocarsa-renderfarm` and its virtual environment is in `.venv`; edit them if your paths differ. The dashboard remains loopback-only.

```bash
mkdir -p ~/.config/systemd/user
cp systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now jocarsa-renderfarm-worker.service jocarsa-renderfarm-monitor.service
systemctl --user status jocarsa-renderfarm-worker.service
journalctl --user -u jocarsa-renderfarm-worker.service -f
```

To allow user services to start at system boot before login, a system administrator can enable lingering for your account: `sudo loginctl enable-linger "$USER"`.

## Tests

```bash
# Optional Pillow enables the mock-capture / real-FFmpeg test.
python -m pip install Pillow
python -m unittest discover -s tests -v
```

The four automated tests exercise SQLite FIFO/retry/recovery, successful and failed subprocess jobs, Flask API and ranged video downloads, file path restrictions, and actual H.264/MP4 streaming from mocked browser frames. Development smoke tests also rendered the example animation through real Chromium in both fast and realtime modes (640×360, 15 FPS, two seconds), verified both outputs with FFprobe, confirmed a growing partial MP4 during a six-second capture, and loaded the dashboard in Chromium without JavaScript errors. An alternate Chromium executable was used because the standard Playwright browser download was blocked in the test environment. NVENC automatically fell back to CPU there; actual GTX 1060 encoding and performance have not been tested. Use the example animation for a small real smoke test on your own machine:

```bash
python render_queue.py add examples/animation.html 640 360 5 --encoder auto
python render_queue.py worker --once
python render_queue.py list
python app.py
```

The project is intentionally single-worker-per-data-directory to keep the workload within 8 GB RAM. For a true distributed farm, the queue would need a server-backed database/API and worker leases.
