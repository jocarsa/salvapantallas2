#!/usr/bin/env python3
import importlib
import sys
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# -----------------------------
# Config (video & layout)
# -----------------------------
WIDTH, HEIGHT = 1920, 1080
OUTPUT = "matrix_1080p.mp4"

# If you want to force a duration (seconds), set >0. If 0, compute from frames argument.
DURATION_SECONDS = 15  # change as you like
FPS_FALLBACK = 30      # if your module FPS isn't available

# Margins around the “terminal”
MARGIN_X = 20
MARGIN_Y = 20

# Optional: set a specific font path with good CJK coverage for Katakana.
# This list is tried in order until one loads.
CANDIDATE_FONTS = [
    # Popular Noto fonts (great CJK coverage)
    "/usr/share/fonts/opentype/noto/NotoSansMonoCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansJP-Regular.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Osaka.ttf",
    "/System/Library/Fonts/SFNSMono.ttf",
    # Windows (if running there)
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/lucon.ttf",
]

# Font size will be auto-selected to maximize rows/cols, but you can pin it:
FORCE_FONT_SIZE = None  # e.g., 20 to force a size, or None to auto

# -----------------------------
# Import your module
# -----------------------------
MODULE_NAME = "matrix"  # <-- your file must be named matrix_rain.py
if not Path(MODULE_NAME + ".py").exists():
    print("ERROR: Save your original code as matrix_rain.py in the same folder.", file=sys.stderr)
    sys.exit(1)

MR = importlib.import_module(MODULE_NAME)

# Required attrs we’ll use from your module (with safe fallbacks)
MIN_LEN = getattr(MR, "MIN_LEN", 6)
MAX_LEN = getattr(MR, "MAX_LEN", 20)
HEAD_COLOR = getattr(MR, "HEAD_COLOR", (190, 255, 190))
TAIL_BASE = getattr(MR, "TAIL_BASE", (30, 180, 60))
MOVE_PROB_PER_FRAME = getattr(MR, "MOVE_PROB_PER_FRAME", 1.0)
FPS = getattr(MR, "FPS", FPS_FALLBACK)

# Functions & dataclass from your module
Drop = getattr(MR, "Drop")
new_drop = getattr(MR, "new_drop")
gradient_color = getattr(MR, "gradient_color")
rand_char = getattr(MR, "rand_char")

# -----------------------------
# Font utilities
# -----------------------------
def load_font(size: int) -> ImageFont.FreeTypeFont:
    last_err = None
    for path in CANDIDATE_FONTS:
        try:
            return ImageFont.truetype(path, size)
        except Exception as e:
            last_err = e
            continue
    # Fallback to PIL default (limited glyph coverage)
    try:
        return ImageFont.load_default()
    except Exception as e:
        raise RuntimeError(f"Could not load any font. Last error: {last_err}") from e

def measure_cell(font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    # Use representative wide characters to ensure we size generously
    # getbbox returns (left, top, right, bottom)
    sample = "ＭWあ"  # include wide Latin & kana to approximate max width/height
    bbox = font.getbbox(sample)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    # Conservative per-cell size: width/len(sample) for mono estimation
    cell_w = max(1, int(round(w / len(sample))))
    cell_h = h
    return cell_w, cell_h

# -----------------------------
# Layout & grid computation
# -----------------------------
def pick_font_and_grid():
    # If FORCE_FONT_SIZE is set, use that; else search for largest size that fits comfortably.
    if FORCE_FONT_SIZE:
        font = load_font(FORCE_FONT_SIZE)
        cell_w, cell_h = measure_cell(font)
        cols = max(1, (WIDTH - 2 * MARGIN_X) // cell_w)
        rows = max(1, (HEIGHT - 2 * MARGIN_Y) // cell_h)
        return font, cell_w, cell_h, cols, rows

    # Auto: try sizes from large to small to maximize cell count without overflow
    for size in range(28, 11, -1):  # 28→12
        font = load_font(size)
        cell_w, cell_h = measure_cell(font)
        cols = (WIDTH - 2 * MARGIN_X) // cell_w
        rows = (HEIGHT - 2 * MARGIN_Y) // cell_h
        if cols >= 40 and rows >= 15:
            return font, cell_w, cell_h, cols, rows

    # If everything is too big, fall back to smallest
    size = 12
    font = load_font(size)
    cell_w, cell_h = measure_cell(font)
    cols = max(1, (WIDTH - 2 * MARGIN_X) // cell_w)
    rows = max(1, (HEIGHT - 2 * MARGIN_Y) // cell_h)
    return font, cell_w, cell_h, cols, rows

# -----------------------------
# Renderer
# -----------------------------
def render_frame(drops, font, cell_w, cell_h, cols, rows) -> np.ndarray:
    # Start with black background
    img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Helper: map terminal (row/col starting at 1) to pixel positions
    def to_px(y_cell: int, x_cell: int):
        x = MARGIN_X + (x_cell - 1) * cell_w
        y = MARGIN_Y + (y_cell - 1) * cell_h
        return x, y

    for d in drops:
        # Draw head
        if 1 <= d.y <= rows:
            x, y = to_px(d.y, d.col)
            draw.text((x, y), rand_char(), font=font, fill=tuple(HEAD_COLOR))

        # Draw tail (fading)
        if d.length > 0:
            t = 1
            y_cell = d.y - 1
            while t <= d.length and y_cell >= 1:
                if y_cell <= rows:
                    x, y = to_px(y_cell, d.col)
                    color = gradient_color(t, d.length)
                    # slight flicker: redraw a random char
                    draw.text((x, y), rand_char(), font=font, fill=tuple(color))
                t += 1
                y_cell -= 1

    # Convert PIL->OpenCV (RGB->BGR)
    frame = np.array(img)[:, :, ::-1]
    return frame

# -----------------------------
# Simulation loop (no terminal)
# -----------------------------
def main():
    # Font & grid
    font, cell_w, cell_h, cols, rows = pick_font_and_grid()
    # mimic your original: avoid the rightmost column to reduce wrapping artifacts
    used_cols = max(1, cols - 1)

    # Build initial drops: one per visible column
    drops = [new_drop(col + 1, rows) for col in range(used_cols)]

    # Timing
    fps = FPS or FPS_FALLBACK
    total_frames = int(round((DURATION_SECONDS if DURATION_SECONDS > 0 else 10) * fps))

    # Video writer (try H.264 then mp4v)
    chosen = None
    for fourcc_name in ("avc1", "H264", "h264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        vw = cv2.VideoWriter(OUTPUT, fourcc, fps, (WIDTH, HEIGHT))
        if vw.isOpened():
            chosen = fourcc_name
            break
    if not chosen:
        print("ERROR: Could not open VideoWriter for MP4.", file=sys.stderr)
        sys.exit(1)

    print(f"[i] Encoding {OUTPUT} {WIDTH}x{HEIGHT}@{fps} using {chosen}")
    print(f"[i] Grid: {cols} cols x {rows} rows  (using {used_cols} cols)")
    print(f"[i] Cell: {cell_w}x{cell_h}px  Font size: {font.size}")

    # Simulate frames (reuse your movement logic)
    for frame_idx in range(total_frames):
        for d in drops:
            d.tick += 1
            moved = (d.tick % d.delay == 0)
            if moved and MR.random.random() < MOVE_PROB_PER_FRAME:
                d.y += 1

            # recycle after fully out of screen
            if d.y - d.length > rows + 3:
                nd = new_drop(d.col, rows)
                d.y, d.length, d.tick, d.delay = nd.y, nd.length, 0, nd.delay

        frame = render_frame(drops, font, cell_w, cell_h, cols, rows)
        vw.write(frame)

    vw.release()
    print("✅ Done:", OUTPUT)

if __name__ == "__main__":
    main()

