import argparse
import time
import re
import math
import shutil
import subprocess

from pathlib import Path
from urllib.parse import urlparse, unquote
from playwright.sync_api import sync_playwright


# ==========================================
# CONFIGURATION
# ==========================================

FPS = 30
HEADLESS = True
QUALITY = 18
JPEG_QUALITY = 95
PRESET = "veryfast"


# ==========================================
# CLI PARAMETERS
# ==========================================

parser = argparse.ArgumentParser(
    description="Record HTML or websites directly to MP4"
)

parser.add_argument("source", type=str)
parser.add_argument("width", type=int)
parser.add_argument("height", type=int)
parser.add_argument("duration", type=float)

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
    parser.error("Duration must be positive")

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
        parser.error("Local file does not exist")

    source_name = local_file.stem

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


# ==========================================
# OUTPUT FILENAME
# ==========================================

source_name = re.sub(
    r"[^a-zA-Z0-9_-]",
    "_",
    source_name
)

source_name = re.sub(r"_+", "_", source_name)
source_name = source_name.strip("_")[:150]

if not source_name:
    source_name = "recording"

timestamp = int(time.time())

output_file = Path(
    f"{source_name}_{timestamp}.mp4"
).resolve()


# ==========================================
# RECORDING PARAMETERS
# ==========================================

total_frames = max(1, round(duration * FPS))
frame_interval = 1.0 / FPS

print("")
print("=" * 60)
print("PROGRESSIVE WEB VIDEO RECORDER")
print("=" * 60)
print(f"Source:       {url}")
print(f"Resolution:   {width}x{height}")
print(f"Duration:     {duration} seconds")
print(f"FPS:          {FPS}")
print(f"Total frames: {total_frames}")
print(f"Output:       {output_file}")
print("=" * 60)
print("")


# ==========================================
# FFMPEG COMMAND
# ==========================================

ffmpeg_command = [

    "ffmpeg",

    "-y",

    "-hide_banner",

    "-loglevel", "error",

    # Read images from standard input

    "-f", "image2pipe",

    "-framerate", str(FPS),

    "-vcodec", "mjpeg",

    "-i", "pipe:0",

    # Video encoding

    "-c:v", "libx264",

    "-preset", PRESET,

    "-crf", str(QUALITY),

    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",

    "-pix_fmt", "yuv420p",

    # Progressive fragmented MP4

    "-g", str(FPS),

    "-movflags",
    "+frag_keyframe+empty_moov+default_base_moof",

    "-flush_packets", "1",

    str(output_file)
]


# ==========================================
# START PLAYWRIGHT
# ==========================================

captured_frames = 0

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

        device_scale_factor=1
    )

    page = context.new_page()

    print("Opening source...")

    page.goto(
        url,
        wait_until="domcontentloaded",
        timeout=60000
    )


    # ======================================
    # START FFMPEG PROCESS
    # ======================================

    print("Starting FFmpeg encoder...")

    ffmpeg = subprocess.Popen(

        ffmpeg_command,

        stdin=subprocess.PIPE
    )

    print("Recording...")
    print("Press Ctrl+C to stop.")
    print("")

    start_time = time.monotonic()


    # ======================================
    # CAPTURE AND ENCODE PROGRESSIVELY
    # ======================================

    try:

        for frame_number in range(total_frames):

            target_time = (
                start_time
                + frame_number * frame_interval
            )

            remaining = target_time - time.monotonic()

            if remaining > 0:
                time.sleep(remaining)


            # Capture screenshot directly into memory

            frame = page.screenshot(
                type="jpeg",
                quality=JPEG_QUALITY,
                timeout=30000
            )


            # Send screenshot directly to FFmpeg

            ffmpeg.stdin.write(frame)

            captured_frames += 1


            # Calculate recording statistics

            elapsed = time.monotonic() - start_time

            percentage = (
                captured_frames / total_frames * 100
            )

            effective_fps = (
                captured_frames / max(elapsed, 0.001)
            )

            video_duration = captured_frames / FPS

            bar_width = 30

            completed = int(
                percentage / 100 * bar_width
            )

            progress_bar = (
                "#" * completed
                + "-" * (bar_width - completed)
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
                f"{video_duration:.1f}/{duration:.1f}s | "
                f"{effective_fps:.1f} FPS | "
                f"{file_size:.2f} MB",
                end="",
                flush=True
            )


    except KeyboardInterrupt:

        print("\nRecording stopped by user.")

    except BrokenPipeError:

        print("\nFFmpeg stopped unexpectedly.")
        raise

    finally:

        print("\nFinalizing MP4...")

        try:
            ffmpeg.stdin.close()
        except BrokenPipeError:
            pass

        return_code = ffmpeg.wait()

        context.close()
        browser.close()

        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg exited with code {return_code}"
            )


# ==========================================
# FINAL STATISTICS
# ==========================================

if captured_frames == 0:
    raise RuntimeError("No frames were captured")

file_size = output_file.stat().st_size / (1024 * 1024)

print("")
print("=" * 60)
print("RECORDING COMPLETED")
print("=" * 60)
print(f"File:     {output_file}")
print(f"Frames:   {captured_frames}")
print(f"Duration: {captured_frames / FPS:.2f} seconds")
print(f"Size:     {file_size:.2f} MB")
print("=" * 60)
