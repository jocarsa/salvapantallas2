
import argparse
import os
import time
import re
import math
import shutil
import subprocess
import threading
import queue

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, unquote
from playwright.sync_api import sync_playwright


# ==========================================
# CONFIGURATION
# ==========================================

DEFAULT_FPS = 30
DEFAULT_MODE = "fast"

HEADLESS = True

JPEG_QUALITY = 95
VIDEO_QUALITY = 18

CPU_THREADS = os.cpu_count() or 4

# Keep memory consumption under control
# Especially important with 8 GB RAM

QUEUE_SIZE = 16

# NVIDIA GTX 1060 supports H.264 NVENC

PREFER_GPU = True


# ==========================================
# CLI PARAMETERS
# ==========================================

parser = argparse.ArgumentParser(
    description="High-performance HTML to MP4 recorder"
)

parser.add_argument(
    "source",
    type=str,
    help="Website URL or local HTML file"
)

parser.add_argument(
    "width",
    type=int,
    help="Video width"
)

parser.add_argument(
    "height",
    type=int,
    help="Video height"
)

parser.add_argument(
    "duration",
    type=float,
    help="Video duration in seconds"
)

parser.add_argument(
    "--fps",
    type=int,
    default=DEFAULT_FPS
)

parser.add_argument(
    "--mode",
    choices=["fast", "realtime"],
    default=DEFAULT_MODE
)

parser.add_argument(
    "--encoder",
    choices=["auto", "gpu", "cpu"],
    default="auto"
)

parser.add_argument(
    "--quality",
    type=int,
    default=VIDEO_QUALITY
)

args = parser.parse_args()

source = args.source
width = args.width
height = args.height
duration = args.duration
fps = args.fps
mode = args.mode
quality = args.quality


# ==========================================
# VALIDATION
# ==========================================

if width <= 0 or height <= 0:
    parser.error("Invalid resolution")

if not math.isfinite(duration) or duration <= 0:
    parser.error("Invalid duration")

if fps <= 0:
    parser.error("FPS must be positive")

if not 0 <= quality <= 51:
    parser.error("Quality must be between 0 and 51")

if shutil.which("ffmpeg") is None:
    parser.error("FFmpeg is not installed")


# ==========================================
# DETECT SOURCE
# ==========================================

local_file = Path(source).expanduser().resolve()

if local_file.is_file():

    url = local_file.as_uri()
    source_name = local_file.stem

elif source.startswith("file://"):

    url = source

    local_file = Path(
        unquote(urlparse(url).path)
    )

    if not local_file.is_file():
        parser.error("Local file not found")

    source_name = local_file.stem

else:

    if not source.startswith(("http://", "https://")):

        if source.lower().endswith((".html", ".htm")):
            parser.error(f"HTML file not found: {source}")

        url = "https://" + source

    else:

        url = source

    parsed_url = urlparse(url)

    source_name = (
        parsed_url.hostname or "website"
    ) + parsed_url.path


# ==========================================
# OUTPUT FILENAME
# ==========================================

source_name = re.sub(
    r"[^a-zA-Z0-9_-]",
    "_",
    source_name
)

source_name = re.sub(
    r"_+",
    "_",
    source_name
)

source_name = source_name.strip("_")[:150]

if not source_name:
    source_name = "recording"

timestamp = int(time.time())

output_file = Path(
    f"{source_name}_{timestamp}.mp4"
).resolve()


# ==========================================
# DETECT NVIDIA HARDWARE ENCODER
# ==========================================

def check_nvenc():

    try:

        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",

                "-f", "lavfi",
                "-i", "color=size=128x128:rate=30",

                "-frames:v", "1",

                "-c:v", "h264_nvenc",

                "-f", "null",
                "-"
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15
        )

        return result.returncode == 0

    except Exception:

        return False


print("Detecting available video encoders...")

use_gpu = False

if args.encoder == "gpu":

    if not check_nvenc():
        parser.error("NVIDIA NVENC is not available")

    use_gpu = True

elif args.encoder == "auto" and PREFER_GPU:

    use_gpu = check_nvenc()


# ==========================================
# SELECT ENCODER
# ==========================================

if use_gpu:

    encoder_name = "NVIDIA NVENC"

    encoder_parameters = [

        "-c:v", "h264_nvenc",

        "-preset", "p1",

        "-tune", "hq",

        "-rc", "vbr",

        "-cq", str(quality),

        "-b:v", "0",

        "-rc-lookahead", "0",

        "-bf", "0"
    ]

else:

    encoder_name = "CPU - libx264"

    encoder_parameters = [

        "-c:v", "libx264",

        "-preset", "ultrafast",

        "-tune", "zerolatency",

        "-crf", str(quality),

        "-threads", str(CPU_THREADS)
    ]


# ==========================================
# RECORDING PARAMETERS
# ==========================================

total_frames = max(
    1,
    round(duration * fps)
)

frame_interval = 1.0 / fps

frame_queue = queue.Queue(
    maxsize=QUEUE_SIZE
)

stop_event = threading.Event()

encoder_errors = []

statistics = {
    "captured": 0,
    "encoded": 0
}


# ==========================================
# FFMPEG COMMAND
# ==========================================

ffmpeg_command = [

    "ffmpeg",

    "-y",

    "-hide_banner",

    "-loglevel", "error",

    # Input image stream

    "-f", "image2pipe",

    "-framerate", str(fps),

    "-vcodec", "mjpeg",

    "-i", "pipe:0",

    # Encoding parameters

    *encoder_parameters,

    # Compatible pixel format

    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",

    "-pix_fmt", "yuv420p",

    # No audio

    "-an",

    # Keyframe every second

    "-g", str(fps),

    # Progressive fragmented MP4

    "-movflags",
    "+frag_keyframe+empty_moov+default_base_moof",

    "-flush_packets", "1",

    str(output_file)
]


# ==========================================
# ENCODER WORKER
# ==========================================

def encoder_worker():

    process = None

    try:

        process = subprocess.Popen(
            ffmpeg_command,
            stdin=subprocess.PIPE
        )

        while True:

            frame = frame_queue.get()

            try:

                if frame is None:
                    break

                process.stdin.write(frame)

                statistics["encoded"] += 1

            finally:

                frame_queue.task_done()

        process.stdin.close()

        return_code = process.wait()

        if return_code != 0:

            raise RuntimeError(
                f"FFmpeg exited with code {return_code}"
            )

    except Exception as error:

        encoder_errors.append(str(error))

        stop_event.set()

    finally:

        if process is not None:

            if process.stdin and not process.stdin.closed:

                try:
                    process.stdin.close()
                except Exception:
                    pass

            if process.poll() is None:

                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


# ==========================================
# SAFE QUEUE INSERTION
# ==========================================

def send_frame(frame):

    while not stop_event.is_set():

        try:

            frame_queue.put(
                frame,
                timeout=0.1
            )

            return True

        except queue.Full:

            continue

    return False


# ==========================================
# DISPLAY CONFIGURATION
# ==========================================

print("")
print("=" * 65)
print("HIGH-PERFORMANCE WEB VIDEO RECORDER")
print("=" * 65)

print(f"Source:       {url}")
print(f"Resolution:   {width}x{height}")
print(f"Duration:     {duration} seconds")
print(f"FPS:          {fps}")
print(f"Total frames: {total_frames}")
print(f"CPU threads:  {CPU_THREADS}")
print(f"Encoder:      {encoder_name}")
print(f"Mode:         {mode}")
print(f"Queue size:   {QUEUE_SIZE} frames")
print(f"Output:       {output_file}")

print("=" * 65)
print("")


# ==========================================
# START PLAYWRIGHT
# ==========================================

recording_start = None

capture_error = None

worker = None

with sync_playwright() as playwright:

    browser = playwright.chromium.launch(

        headless=HEADLESS,

        args=[

            "--autoplay-policy=no-user-gesture-required",

            "--disable-background-timer-throttling",

            "--disable-backgrounding-occluded-windows",

            "--disable-renderer-backgrounding",

            "--disable-dev-shm-usage",

            "--enable-gpu-rasterization"
        ]
    )

    context = browser.new_context(

        viewport={
            "width": width,
            "height": height
        },

        device_scale_factor=1
    )

    page = context.new_page()


    # ======================================
    # INSTALL VIRTUAL CLOCK
    # ======================================

    if mode == "fast":

        print("Installing virtual browser clock...")

        now = datetime.now(timezone.utc)

        page.clock.install(time=now)

        page.clock.pause_at(now)


    # ======================================
    # LOAD WEBSITE
    # ======================================

    print("Loading website...")

    page.goto(
        url,
        wait_until="domcontentloaded",
        timeout=60000
    )


    # ======================================
    # START ENCODER THREAD
    # ======================================

    worker = threading.Thread(

        target=encoder_worker,

        name="FFmpegEncoder",

        daemon=True
    )

    worker.start()

    print("Recording...")
    print("Press Ctrl+C to stop.")
    print("")

    recording_start = time.monotonic()

    previous_virtual_ms = 0

    last_progress_update = 0

    last_frame = None


    # ======================================
    # FRAME CAPTURE LOOP
    # ======================================

    try:

        for frame_number in range(total_frames):

            if stop_event.is_set():
                break


            # ==============================
            # FAST MODE
            # ==============================

            if mode == "fast":

                target_virtual_ms = round(
                    frame_number * 1000 / fps
                )

                advance_ms = (
                    target_virtual_ms
                    - previous_virtual_ms
                )

                if advance_ms > 0:

                    page.clock.run_for(
                        advance_ms
                    )

                previous_virtual_ms = (
                    target_virtual_ms
                )


            # ==============================
            # REALTIME MODE
            # ==============================

            else:

                target_time = (
                    recording_start
                    + frame_number * frame_interval
                )

                remaining = (
                    target_time
                    - time.monotonic()
                )

                if remaining > 0:

                    time.sleep(remaining)


            # ==============================
            # CAPTURE FRAME
            # ==============================

            # In realtime mode, repeat the previous
            # frame if capture has fallen behind.

            elapsed = (
                time.monotonic()
                - recording_start
            )

            if (
                mode == "realtime"
                and last_frame is not None
                and elapsed > (
                    frame_number + 1
                ) * frame_interval
            ):

                frame = last_frame

            else:

                frame = page.screenshot(

                    type="jpeg",

                    quality=JPEG_QUALITY,

                    timeout=30000
                )

                last_frame = frame


            # ==============================
            # SEND FRAME TO ENCODER
            # ==============================

            if not send_frame(frame):
                break

            statistics["captured"] += 1


            # ==============================
            # PERFORMANCE STATISTICS
            # ==============================

            current_time = time.monotonic()

            if (
                current_time - last_progress_update < 0.25
                and frame_number != total_frames - 1
            ):

                continue

            last_progress_update = current_time

            elapsed = (
                current_time
                - recording_start
            )

            captured = statistics["captured"]

            effective_fps = (
                captured / max(elapsed, 0.001)
            )

            video_duration = captured / fps

            speed = (
                video_duration
                / max(elapsed, 0.001)
            )

            percentage = (
                captured / total_frames * 100
            )

            remaining_frames = (
                total_frames - captured
            )

            eta = (
                remaining_frames
                / max(effective_fps, 0.001)
            )

            completed = int(
                percentage / 100 * 25
            )

            progress_bar = (
                "#" * completed
                + "-" * (25 - completed)
            )

            file_size = 0

            if output_file.exists():

                file_size = (
                    output_file.stat().st_size
                    / (1024 * 1024)
                )

            print(

                f"\r[{progress_bar}] "

                f"{percentage:6.2f}% | "

                f"{effective_fps:5.1f} FPS | "

                f"{speed:4.2f}x | "

                f"Queue: {frame_queue.qsize():2d} | "

                f"{file_size:7.2f} MB | "

                f"ETA: {eta:6.1f}s",

                end="",

                flush=True
            )


    except KeyboardInterrupt:

        print("\nRecording interrupted by user.")


    except Exception as error:

        capture_error = error


    finally:

        print("\nFinishing video encoding...")

        if not stop_event.is_set():

            send_frame(None)

        if worker is not None:

            worker.join()

        context.close()

        browser.close()


# ==========================================
# VALIDATE RESULT
# ==========================================

if encoder_errors:

    raise RuntimeError(
        "\n".join(encoder_errors)
    )

if capture_error is not None:

    raise RuntimeError(
        f"Capture error: {capture_error}"
    )

if statistics["encoded"] == 0:

    raise RuntimeError(
        "No frames were encoded"
    )

if not output_file.exists():

    raise RuntimeError(
        "Output video was not created"
    )


# ==========================================
# FINAL STATISTICS
# ==========================================

total_time = (
    time.monotonic()
    - recording_start
)

actual_duration = (
    statistics["encoded"] / fps
)

file_size = (
    output_file.stat().st_size
    / (1024 * 1024)
)

average_fps = (
    statistics["encoded"]
    / max(total_time, 0.001)
)

render_speed = (
    actual_duration
    / max(total_time, 0.001)
)

print("")
print("=" * 65)
print("RECORDING COMPLETED")
print("=" * 65)

print(f"File:           {output_file}")
print(f"Encoder:        {encoder_name}")
print(f"Frames:         {statistics['encoded']}")
print(f"Video duration: {actual_duration:.2f} seconds")
print(f"Rendering time: {total_time:.2f} seconds")
print(f"Average FPS:    {average_fps:.2f}")
print(f"Rendering speed:{render_speed:.2f}x")
print(f"File size:      {file_size:.2f} MB")

print("=" * 65)

