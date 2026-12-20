#!/usr/bin/env python3
"""
Matrix-style digital rain renderer - faster OpenCV/NumPy version.

Acceleration strategy:
- PIL is used only once at startup to rasterize characters into masks.
- During video generation there is no PIL drawing.
- Every character/color level is pre-rendered as a tiny BGR tile.
- Each frame is composed with NumPy ROI maximum copies.
- Glow is done with cv2.GaussianBlur instead of PIL blur.
- Includes benchmarking switches to identify bottlenecks.

Ubuntu recommended font:
    sudo apt install fonts-noto-cjk

Examples:
    python3 matrix_real_mixed_opencv_fast.py
    python3 matrix_real_mixed_opencv_fast.py --width 1920 --height 1080 --duration 30
    python3 matrix_real_mixed_opencv_fast.py --no-glow
    python3 matrix_real_mixed_opencv_fast.py --benchmark-render-only
"""

import argparse
import math
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ------------------------------------------------------------
# Font candidates
# ------------------------------------------------------------
CANDIDATE_FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansMonoCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansMonoCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansJP-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSerifJP-Regular.otf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-mincho.ttf",
    "/usr/share/fonts/truetype/takao-gothic/TakaoGothic.ttf",
    "/usr/share/fonts/truetype/takao-mincho/TakaoMincho.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/Supplemental/Osaka.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "C:/Windows/Fonts/msgothic.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
    "C:/Windows/Fonts/consola.ttf",
]


# ------------------------------------------------------------
# Character pool
# ------------------------------------------------------------
ROMAJI = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
NUMBERS = "0123456789"
SYMBOLS = "@#$%&*+-=/\\|[]{}()<>:;,.!?~^_"
HALFWIDTH_KATAKANA = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜｦﾝ"
FULL_KATAKANA = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン"
HIRAGANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
KANJI = (
    "日月火水木金土天地人大中小上下左右東西南北山川田口目耳手足心力子女学先生成年時分秒"
    "電脳情報記憶通信暗号光影夢現真偽無有空風雨雪花龍神道門線数式機械都市未来現在過去"
    "壱弐参四五六七八九十百千万円語文書図面音色黒白緑青赤透明速度落下再起動接続断片"
)

CHAR_POOL = (
    ROMAJI * 2
    + NUMBERS * 3
    + SYMBOLS * 2
    + HALFWIDTH_KATAKANA * 5
    + FULL_KATAKANA * 3
    + HIRAGANA
    + KANJI * 2
)
UNIQUE_CHARS = sorted(set(CHAR_POOL))
CHAR_TO_INDEX = {ch: i for i, ch in enumerate(UNIQUE_CHARS)}

# BGR because OpenCV writes BGR frames.
HEAD_COLORS_BGR = np.array(
    [
        (245, 255, 245),
        (220, 255, 220),
        (195, 255, 190),
    ],
    dtype=np.uint8,
)


@dataclass
class Drop:
    col: int
    rows: int
    y: float = field(default=0.0)
    length: int = field(default=20)
    speed: float = field(default=1.0)
    active: bool = field(default=True)
    brightness: float = field(default=1.0)

    def reset(self, args, start_above: bool = True) -> None:
        self.length = random.randint(args.trail_min, args.trail_max)
        self.speed = random.uniform(args.speed_min, args.speed_max)
        self.y = random.uniform(-self.rows, 0) if start_above else random.uniform(0, self.rows)
        self.active = random.random() < args.spawn
        self.brightness = random.uniform(0.70, 1.0)

    def step(self, args) -> None:
        if not self.active:
            if random.random() < 0.018:
                self.reset(args, start_above=True)
            return
        self.y += self.speed
        if self.y - self.length > self.rows + random.randint(1, 10):
            self.reset(args, start_above=True)


def random_char_index() -> int:
    return CHAR_TO_INDEX[random.choice(CHAR_POOL)]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    last_error = None
    for path in CANDIDATE_FONTS:
        try:
            if Path(path).exists() or path.startswith("C:/"):
                return ImageFont.truetype(path, size)
        except Exception as exc:
            last_error = exc

    print("WARNING: CJK font not found. Install fonts-noto-cjk for the real effect.", file=sys.stderr)
    if last_error:
        print(f"Last font error: {last_error}", file=sys.stderr)
    return ImageFont.load_default()


def measure_cell(font: ImageFont.FreeTypeFont, font_size: int, column_gap: int) -> tuple[int, int]:
    sample = "WＭ田ｶアA0"
    bbox = font.getbbox(sample)
    w = max(1, bbox[2] - bbox[0])
    h = max(1, bbox[3] - bbox[1])
    avg_w = max(8, int(math.ceil(w / len(sample))))
    cell_w = avg_w + column_gap
    cell_h = max(font_size + 1, int(h * 1.15))
    return cell_w, cell_h


def build_alpha_masks(font: ImageFont.FreeTypeFont, cell_w: int, cell_h: int) -> np.ndarray:
    """Build uint8 alpha masks [char, h, w]. PIL is used only here."""
    masks = np.zeros((len(UNIQUE_CHARS), cell_h, cell_w), dtype=np.uint8)

    for i, ch in enumerate(UNIQUE_CHARS):
        img = Image.new("L", (cell_w, cell_h), 0)
        draw = ImageDraw.Draw(img)
        try:
            bbox = draw.textbbox((0, 0), ch, font=font)
            glyph_w = bbox[2] - bbox[0]
            glyph_h = bbox[3] - bbox[1]
            x = max(0, (cell_w - glyph_w) // 2 - bbox[0])
            y = max(0, (cell_h - glyph_h) // 2 - bbox[1])
        except Exception:
            x, y = 0, 0
        draw.text((x, y), ch, font=font, fill=255)
        masks[i] = np.asarray(img, dtype=np.uint8)
    return masks


def make_color_levels(level_count: int) -> np.ndarray:
    """Return BGR colors from black-ish green to bright Matrix green."""
    colors = np.zeros((level_count, 3), dtype=np.uint8)
    for i in range(level_count):
        t = i / max(1, level_count - 1)
        g = int(8 + 247 * (t ** 1.15))
        b = int(g * 0.16)
        r = int(g * 0.08)
        colors[i] = (b, g, r)
    return colors


def build_tile_atlas(masks: np.ndarray, level_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build pre-colored BGR tiles:
      regular_tiles[char, level, h, w, 3]
      glow_tiles[char, level, h, w, 3]
      head_tiles[char, head_variant, h, w, 3]
    """
    char_count, h, w = masks.shape
    levels = make_color_levels(level_count)
    regular_tiles = np.zeros((char_count, level_count, h, w, 3), dtype=np.uint8)
    glow_tiles = np.zeros((char_count, level_count, h, w, 3), dtype=np.uint8)
    head_tiles = np.zeros((char_count, len(HEAD_COLORS_BGR), h, w, 3), dtype=np.uint8)

    alpha = masks.astype(np.uint16)
    for ch in range(char_count):
        a = alpha[ch, :, :, None]
        for level in range(level_count):
            color = levels[level].astype(np.uint16).reshape(1, 1, 3)
            regular_tiles[ch, level] = ((a * color) // 255).astype(np.uint8)
            glow_color = np.array((0, min(255, int(levels[level, 1] * 0.9)), 0), dtype=np.uint16).reshape(1, 1, 3)
            glow_tiles[ch, level] = ((a * glow_color) // 255).astype(np.uint8)
        for k, color_bgr in enumerate(HEAD_COLORS_BGR):
            color = color_bgr.astype(np.uint16).reshape(1, 1, 3)
            head_tiles[ch, k] = ((a * color) // 255).astype(np.uint8)

    return regular_tiles, glow_tiles, head_tiles


def make_initial_grid(rows: int, cols: int) -> np.ndarray:
    return np.array([[random_char_index() for _ in range(cols)] for _ in range(rows)], dtype=np.int32)


def make_vignette(width: int, height: int) -> np.ndarray:
    y = np.linspace(-1, 1, height)
    x = np.linspace(-1, 1, width)
    xx, yy = np.meshgrid(x, y)
    dist = np.sqrt(xx * xx + yy * yy)
    mask = 1.0 - np.clip((dist - 0.15) / 0.95, 0, 1) * 0.62
    return (mask * 255).astype(np.uint8)


def apply_vignette_inplace(frame: np.ndarray, vignette_u8: np.ndarray) -> None:
    # uint16 avoids overflow, then divide back.
    frame[:] = ((frame.astype(np.uint16) * vignette_u8[:, :, None].astype(np.uint16)) // 255).astype(np.uint8)


def level_from_intensity(intensity: float, level_count: int) -> int:
    if intensity <= 0:
        return 0
    if intensity >= 1:
        return level_count - 1
    return int(intensity * (level_count - 1))


def max_tile(frame: np.ndarray, tile: np.ndarray, x: int, y: int) -> None:
    h, w = tile.shape[:2]
    roi = frame[y:y + h, x:x + w]
    if roi.shape[0] == h and roi.shape[1] == w:
        np.maximum(roi, tile, out=roi)


def render_frame(
    args,
    drops: list[Drop],
    grid: np.ndarray,
    afterglow: np.ndarray,
    lit_distance: np.ndarray,
    lit_length: np.ndarray,
    lit_brightness: np.ndarray,
    regular_tiles: np.ndarray,
    glow_tiles: np.ndarray,
    head_tiles: np.ndarray,
    frame: np.ndarray,
    glow: np.ndarray,
    cell_w: int,
    cell_h: int,
    rows: int,
    cols: int,
    vignette_u8: np.ndarray,
) -> np.ndarray:
    frame.fill(0)
    if not args.no_glow:
        glow.fill(0)

    afterglow *= args.afterglow_decay
    lit_distance.fill(-1)
    lit_length.fill(0)
    lit_brightness.fill(0)

    # Vectorized rare dark mutations.
    mutation_mask = np.random.random((rows, cols)) < args.background_mutation
    if mutation_mask.any():
        grid[mutation_mask] = np.random.randint(0, len(UNIQUE_CHARS), size=int(mutation_mask.sum()), dtype=np.int32)

    # Update lighting map. This loop is cheap compared with 4K pixel work.
    for d in drops:
        if not d.active:
            continue
        head_row = int(d.y)
        col = d.col
        for distance in range(d.length):
            row = head_row - distance
            if row < 0 or row >= rows:
                continue

            if distance == 0:
                if random.random() < args.head_char_change:
                    grid[row, col] = random_char_index()
            elif random.random() < args.lit_char_change:
                grid[row, col] = random_char_index()

            intensity = ((1.0 - distance / max(1, d.length)) ** 2.1) * d.brightness
            if intensity > afterglow[row, col]:
                afterglow[row, col] = intensity
            if lit_distance[row, col] < 0 or distance < lit_distance[row, col]:
                lit_distance[row, col] = distance
                lit_length[row, col] = d.length
                lit_brightness[row, col] = d.brightness

    visible_rows, visible_cols = np.where(afterglow >= args.background_visibility)
    level_count = regular_tiles.shape[1]

    # Compose visible fixed cells.
    for row, col in zip(visible_rows, visible_cols):
        ch = int(grid[row, col])
        x = int(col) * cell_w
        y = int(row) * cell_h

        if lit_distance[row, col] == 0:
            variant = random.randrange(head_tiles.shape[1])
            max_tile(frame, head_tiles[ch, variant], x, y)
            if not args.no_glow:
                max_tile(glow, glow_tiles[ch, level_count - 1], x, y)
            continue

        if lit_distance[row, col] > 0:
            distance = int(lit_distance[row, col])
            length = int(lit_length[row, col])
            brightness = float(lit_brightness[row, col])
            intensity = ((1.0 - distance / max(1, length)) ** 2.35) * brightness
        else:
            intensity = min(1.0, float(afterglow[row, col]) * 0.50)

        level = level_from_intensity(intensity, level_count)
        max_tile(frame, regular_tiles[ch, level], x, y)
        if not args.no_glow and intensity > 0.08:
            max_tile(glow, glow_tiles[ch, level], x, y)

    if not args.no_glow:
        if args.glow_blur > 0:
            k = int(max(3, args.glow_blur * 6))
            if k % 2 == 0:
                k += 1
            cv2.GaussianBlur(glow, (k, k), args.glow_blur, dst=glow)
        cv2.addWeighted(glow, 0.42, frame, 1.0, 0, dst=frame)

    if not args.no_vignette:
        apply_vignette_inplace(frame, vignette_u8)

    if not args.no_scanlines:
        frame[1::3, :, :] = (frame[1::3, :, :] * 0.72).astype(np.uint8)

    return frame


def open_writer(output: str, fps: int, width: int, height: int):
    for codec in ("avc1", "H264", "h264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(output, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, codec
    raise RuntimeError("Could not open MP4 VideoWriter.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast OpenCV/NumPy Matrix digital rain renderer.")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=int, default=3600)
    parser.add_argument("--font-size", type=int, default=22)
    parser.add_argument("--column-gap", type=int, default=0)
    parser.add_argument("--trail-min", type=int, default=10)
    parser.add_argument("--trail-max", type=int, default=38)
    parser.add_argument("--speed-min", type=float, default=0.35)
    parser.add_argument("--speed-max", type=float, default=1.25)
    parser.add_argument("--spawn", type=float, default=0.985)
    parser.add_argument("--output-prefix", type=str, default="matrix_real_mixed_opencv_fast")
    parser.add_argument("--levels", type=int, default=64, help="Pre-rendered green intensity levels. 32 is faster/lighter; 64 is smoother.")
    parser.add_argument("--no-glow", action="store_true", help="Disable glow layer and blur. Very useful for speed testing.")
    parser.add_argument("--glow-blur", type=float, default=2.1)
    parser.add_argument("--no-scanlines", action="store_true")
    parser.add_argument("--no-vignette", action="store_true")
    parser.add_argument("--afterglow-decay", type=float, default=0.78)
    parser.add_argument("--background-visibility", type=float, default=0.018)
    parser.add_argument("--background-mutation", type=float, default=0.0008)
    parser.add_argument("--lit-char-change", type=float, default=0.16)
    parser.add_argument("--head-char-change", type=float, default=0.45)
    parser.add_argument("--benchmark-render-only", action="store_true", help="Do not write video; measures rendering speed only.")
    parser.add_argument("--benchmark-frames", type=int, default=0, help="Override frame count for benchmark tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed()
    np.random.seed(None)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = f"{args.output_prefix}_{stamp}.mp4"

    font = load_font(args.font_size)
    cell_w, cell_h = measure_cell(font, args.font_size, args.column_gap)
    cols = max(1, args.width // cell_w)
    rows = max(1, args.height // cell_h)

    print("Building alpha masks...")
    masks = build_alpha_masks(font, cell_w, cell_h)
    print("Building pre-colored tile atlas...")
    regular_tiles, glow_tiles, head_tiles = build_tile_atlas(masks, args.levels)

    grid = make_initial_grid(rows, cols)
    afterglow = np.zeros((rows, cols), dtype=np.float32)
    lit_distance = np.full((rows, cols), -1, dtype=np.int16)
    lit_length = np.zeros((rows, cols), dtype=np.int16)
    lit_brightness = np.zeros((rows, cols), dtype=np.float32)

    drops = [Drop(col=i, rows=rows) for i in range(cols)]
    for d in drops:
        d.reset(args, start_above=False)

    total_frames = args.benchmark_frames if args.benchmark_frames > 0 else int(args.duration * args.fps)
    writer = None
    codec = "none"
    if not args.benchmark_render_only:
        writer, codec = open_writer(output, args.fps, args.width, args.height)

    frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    glow = np.zeros_like(frame)
    vignette_u8 = make_vignette(args.width, args.height)

    print(f"Output: {output if writer else '(render benchmark only)'}")
    print(f"Size: {args.width}x{args.height} @ {args.fps} fps, frames: {total_frames}")
    print(f"Grid: {cols} columns x {rows} rows")
    print(f"Cell: {cell_w}x{cell_h}px | Font size: {args.font_size} | Codec: {codec}")
    print(f"Glyphs: {len(UNIQUE_CHARS)} | Levels: {args.levels} | Glow: {not args.no_glow}")
    print("Mode: OpenCV/NumPy composition; no PIL drawing during frames")

    t0 = time.perf_counter()
    last = t0
    for frame_index in range(total_frames):
        for d in drops:
            d.step(args)

        out = render_frame(
            args=args,
            drops=drops,
            grid=grid,
            afterglow=afterglow,
            lit_distance=lit_distance,
            lit_length=lit_length,
            lit_brightness=lit_brightness,
            regular_tiles=regular_tiles,
            glow_tiles=glow_tiles,
            head_tiles=head_tiles,
            frame=frame,
            glow=glow,
            cell_w=cell_w,
            cell_h=cell_h,
            rows=rows,
            cols=cols,
            vignette_u8=vignette_u8,
        )

        if writer is not None:
            writer.write(out)

        if (frame_index + 1) % max(1, args.fps) == 0:
            now = time.perf_counter()
            batch_fps = args.fps / max(1e-9, now - last)
            total_fps = (frame_index + 1) / max(1e-9, now - t0)
            print(f"Frame {frame_index + 1}/{total_frames} | recent {batch_fps:.2f} fps | avg {total_fps:.2f} fps")
            last = now

    if writer is not None:
        writer.release()

    elapsed = time.perf_counter() - t0
    print(f"Done. Elapsed: {elapsed:.2f}s | Average: {total_frames / max(1e-9, elapsed):.2f} fps")
    if writer is not None:
        print("Saved:", output)


if __name__ == "__main__":
    main()
