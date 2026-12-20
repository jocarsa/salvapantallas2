#!/usr/bin/env python3
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# -----------------------------
# Configuración del vídeo
# -----------------------------
WIDTH, HEIGHT = 1920, 1080
OUTPUT = "matrix_kanji_1080p.mp4"
DURATION_SECONDS = 15
FPS_FALLBACK = 30

MARGIN_X = 20
MARGIN_Y = 20
FORCE_FONT_SIZE = None  # Ejemplo: 22, o None para automático

# -----------------------------
# Fuente japonesa / kanji
# -----------------------------
# Para Ubuntu, instala una de estas familias si no existe:
# sudo apt install fonts-noto-cjk fonts-takao fonts-ipafont fonts-vlgothic
CANDIDATE_FONTS = [
    # Ubuntu / Debian - Noto CJK, la opción recomendada
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKjp-Regular.otf",
    "/usr/share/fonts/opentype/noto/NotoSansMonoCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",

    # Ubuntu / Debian - otras fuentes japonesas frecuentes
    "/usr/share/fonts/truetype/takao-gothic/TakaoGothic.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-mincho.ttf",
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/opentype/ipafont-mincho/ipam.ttf",
    "/usr/share/fonts/truetype/vlgothic/VL-Gothic-Regular.ttf",

    # macOS
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/Supplemental/Osaka.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",

    # Windows
    "C:/Windows/Fonts/msgothic.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
]

# Caracteres estilo Matrix: kanji + kana + dígitos. La película usa sobre todo kana,
# pero añadir kanji aumenta mucho la sensación japonesa/cyberpunk.
KANJI_CHARS = (
    "日月火水木金土天地人大小中上下左右東西南北山川田口目耳手足心力女男子学"
    "生先名年時分今明昨日毎何語書読見聞話行来食飲買売電車駅空雨風花森海魚鳥"
    "春夏秋冬白黒赤青緑光影夢愛戦神龍王門国道京阪東京大阪京都未来現在過去零壱弐参"
    "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモ"
    "ヤユヨラリルレロワヲンァィゥェォッャュョ"
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)

# -----------------------------
# Importar el módulo original
# -----------------------------
# Debe existir matrix.py en la misma carpeta.
MODULE_NAME = "matrix"
if not Path(MODULE_NAME + ".py").exists():
    print(f"ERROR: Guarda tu simulación original como {MODULE_NAME}.py en la misma carpeta.", file=sys.stderr)
    sys.exit(1)

MR = importlib.import_module(MODULE_NAME)

MIN_LEN = getattr(MR, "MIN_LEN", 6)
MAX_LEN = getattr(MR, "MAX_LEN", 20)
HEAD_COLOR = getattr(MR, "HEAD_COLOR", (205, 255, 205))
MOVE_PROB_PER_FRAME = getattr(MR, "MOVE_PROB_PER_FRAME", 1.0)
FPS = getattr(MR, "FPS", FPS_FALLBACK)

Drop = getattr(MR, "Drop")
new_drop = getattr(MR, "new_drop")
gradient_color = getattr(MR, "gradient_color")


def rand_kanji_char() -> str:
    return MR.random.choice(KANJI_CHARS)


# -----------------------------
# Utilidades de fuente
# -----------------------------
def load_font(size: int) -> ImageFont.FreeTypeFont:
    errors = []
    for path in CANDIDATE_FONTS:
        try:
            font = ImageFont.truetype(path, size)
            print(f"[i] Fuente cargada: {path}")
            return font
        except Exception as e:
            errors.append(f"{path}: {e}")

    print("ERROR: No se ha encontrado una fuente japonesa/CJK válida.", file=sys.stderr)
    print("Instala una fuente CJK, por ejemplo:", file=sys.stderr)
    print("sudo apt install fonts-noto-cjk", file=sys.stderr)
    sys.exit(1)


def measure_cell(font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    # Caracteres representativos de anchura japonesa completa.
    sample = "漢語界雨龍電夢森東亜"
    bbox = font.getbbox(sample)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    cell_w = max(1, int(round(w / len(sample))))
    cell_h = max(1, int(round(h * 1.18)))
    return cell_w, cell_h


def pick_font_and_grid():
    if FORCE_FONT_SIZE:
        font = load_font(FORCE_FONT_SIZE)
        cell_w, cell_h = measure_cell(font)
        cols = max(1, (WIDTH - 2 * MARGIN_X) // cell_w)
        rows = max(1, (HEIGHT - 2 * MARGIN_Y) // cell_h)
        return font, cell_w, cell_h, cols, rows

    # Para un efecto Matrix más denso, no interesa que la fuente sea enorme.
    for size in range(30, 11, -1):
        font = load_font(size)
        cell_w, cell_h = measure_cell(font)
        cols = (WIDTH - 2 * MARGIN_X) // cell_w
        rows = (HEIGHT - 2 * MARGIN_Y) // cell_h
        if cols >= 70 and rows >= 35:
            return font, cell_w, cell_h, cols, rows

    font = load_font(12)
    cell_w, cell_h = measure_cell(font)
    cols = max(1, (WIDTH - 2 * MARGIN_X) // cell_w)
    rows = max(1, (HEIGHT - 2 * MARGIN_Y) // cell_h)
    return font, cell_w, cell_h, cols, rows


# -----------------------------
# Renderizado
# -----------------------------
def render_frame(drops, font, cell_w, cell_h, cols, rows) -> np.ndarray:
    img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    def to_px(y_cell: int, x_cell: int):
        x = MARGIN_X + (x_cell - 1) * cell_w
        y = MARGIN_Y + (y_cell - 1) * cell_h
        return x, y

    for d in drops:
        # Cabeza blanca/verde clara
        if 1 <= d.y <= rows:
            x, y = to_px(d.y, d.col)
            draw.text((x, y), rand_kanji_char(), font=font, fill=tuple(HEAD_COLOR))

        # Cola degradada
        y_cell = d.y - 1
        for t in range(1, d.length + 1):
            if y_cell < 1:
                break
            if y_cell <= rows:
                x, y = to_px(y_cell, d.col)
                color = gradient_color(t, d.length)
                draw.text((x, y), rand_kanji_char(), font=font, fill=tuple(color))
            y_cell -= 1

    return np.array(img)[:, :, ::-1]


# -----------------------------
# Bucle principal
# -----------------------------
def main():
    font, cell_w, cell_h, cols, rows = pick_font_and_grid()
    used_cols = max(1, cols - 1)

    drops = [new_drop(col + 1, rows) for col in range(used_cols)]

    fps = FPS or FPS_FALLBACK
    total_frames = int(round(DURATION_SECONDS * fps))

    chosen = None
    writer = None
    for fourcc_name in ("avc1", "H264", "h264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(OUTPUT, fourcc, fps, (WIDTH, HEIGHT))
        if writer.isOpened():
            chosen = fourcc_name
            break

    if not chosen or writer is None:
        print("ERROR: No se ha podido abrir VideoWriter para MP4.", file=sys.stderr)
        sys.exit(1)

    print(f"[i] Codificando {OUTPUT} {WIDTH}x{HEIGHT}@{fps} con {chosen}")
    print(f"[i] Rejilla: {cols} columnas x {rows} filas")
    print(f"[i] Celda: {cell_w}x{cell_h}px")

    for _ in range(total_frames):
        for d in drops:
            d.tick += 1
            moved = d.tick % d.delay == 0
            if moved and MR.random.random() < MOVE_PROB_PER_FRAME:
                d.y += 1

            if d.y - d.length > rows + 3:
                nd = new_drop(d.col, rows)
                d.y = nd.y
                d.length = nd.length
                d.tick = 0
                d.delay = nd.delay

        frame = render_frame(drops, font, cell_w, cell_h, cols, rows)
        writer.write(frame)

    writer.release()
    print("✅ Hecho:", OUTPUT)


if __name__ == "__main__":
    main()
