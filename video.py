import argparse
import time
import re
import math
import shutil
import subprocess
import tempfile

from pathlib import Path
from urllib.parse import urlparse, unquote
from playwright.sync_api import sync_playwright


# ==========================================
# CONFIGURATION
# ==========================================

FPS = 30
HEADLESS = True
QUALITY = 18


# ==========================================
# CLI PARAMETERS
# ==========================================

parser = argparse.ArgumentParser(
    description="Record a website or local HTML file as MP4"
)

parser.add_argument(
    "source",
    type=str,
    help="Website URL or local HTML file"
)

parser.add_argument(
    "width",
    type=int,
    help="Video width in pixels"
)

parser.add_argument(
    "height",
    type=int,
    help="Video height in pixels"
)

parser.add_argument(
    "duration",
    type=float,
    help="Recording duration in seconds"
)

args = parser.parse_args()

source = args.source
width = args.width
height = args.height
duration = args.duration


# ==========================================
# VALIDATION
# ==========================================

if width <= 0 or height <= 0:
    parser.error("Width and height must be positive")

if not math.isfinite(duration) or duration <= 0:
    parser.error("Duration must be a positive number")

if shutil.which("ffmpeg") is None:
    parser.error("FFmpeg is not installed")


# ==========================================
# DETECT SOURCE TYPE
# ==========================================

local_file = Path(source).expanduser().resolve()

if local_file.is_file():

    url = local_file.as_uri()
    source_name = local_file.stem

    print("Source type: Local HTML file")

elif source.startswith("file://"):

    url = source
    parsed_url = urlparse(url)

    local_file = Path(unquote(parsed_url.path))

    if not local_file.is_file():
        parser.error("Local HTML file does not exist")

    source_name = local_file.stem

    print("Source type: Local file URI")

else:

    if source.lower().endswith((".html", ".htm")):
        if not source.startswith(("http://", "https://")):
            parser.error(f"HTML file not found: {source}")

    if not source.startswith(("http://", "https://")):
        url = "https://" + source
    else:
        url = source

    parsed_url = urlparse(url)

    source_name = (
        parsed_url.hostname or "website"
    ) + parsed_url.path

    print("Source type: Remote website")


# ==========================================
# GENERATE OUTPUT FILENAME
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
# DISPLAY RECORDING INFORMATION
# ==========================================

print("")
print("=" * 50)
print("WEB VIDEO RECORDER")
print("=" * 50)
print(f"Source:     {url}")
print(f"Width:      {width} px")
print(f"Height:     {height} px")
print(f"Duration:   {duration} seconds")
print(f"Output FPS: {FPS}")
print(f"Output:     {output_file}")
print("=" * 50)
print("")


# ==========================================
# RECORD WEBSITE
# ==========================================

with tempfile.TemporaryDirectory() as temp_dir:

    with sync_playwright() as playwright:

        browser = playwright.chromium.launch(
            headless=HEADLESS,
            args=[
                "--autoplay-policy=no-user-gesture-required",
                "--disable-background-timer-throttling",
                "--disable-backgrounding-occluded-windows",
                "--disable-renderer-backgrounding"
            ]
        )

        context = browser.new_context(

            viewport={
                "width": width,
                "height": height
            },

            record_video_dir=temp_dir,

            record_video_size={
                "width": width,
                "height": height
            },

            device_scale_factor=1
        )

        page = context.new_page()

        video = page.video

        interrupted = False

        try:

            print("Opening source...")

            page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=60000
            )

            print("Recording...")

            start_time = time.monotonic()

            while True:

                elapsed = time.monotonic() - start_time

                remaining = duration - elapsed

                if remaining <= 0:
                    break

                percentage = min(
                    100,
                    elapsed / duration * 100
                )

                bar_width = 30

                completed = int(
                    percentage / 100 * bar_width
                )

                progress_bar = (
                    "#" * completed
                    + "-" * (bar_width - completed)
                )

                print(
                    f"\r[{progress_bar}] "
                    f"{percentage:6.2f}% | "
                    f"{elapsed:.1f}/{duration:.1f}s",
                    end="",
                    flush=True
                )

                page.wait_for_timeout(
                    min(100, remaining * 1000)
                )

            print(
                f"\r[{'#' * 30}] "
                f"100.00% | "
                f"{duration:.1f}/{duration:.1f}s"
            )

        except KeyboardInterrupt:

            interrupted = True

            print("\nRecording stopped by user.")

        finally:

            print("Finalizing recording...")

            context.close()

            video_path = video.path()

            browser.close()


    # ==========================================
    # CONVERT WEBM TO MP4
    # ==========================================

    print("")
    print("Converting WebM to MP4...")

    command = [

        "ffmpeg",

        "-y",

        "-hide_banner",

        "-loglevel", "warning",

        "-stats",

        "-i", str(video_path),

        "-c:v", "libx264",

        "-preset", "medium",

        "-crf", str(QUALITY),

        "-r", str(FPS),

        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",

        "-pix_fmt", "yuv420p",

        "-movflags", "+faststart",

        str(output_file)
    ]

    subprocess.run(
        command,
        check=True
    )


# ==========================================
# FINAL INFORMATION
# ==========================================

file_size = output_file.stat().st_size / (1024 * 1024)

print("")
print("=" * 50)
print("RECORDING COMPLETED")
print("=" * 50)
print(f"File: {output_file}")
print(f"Size: {file_size:.2f} MB")
print("=" * 50)
