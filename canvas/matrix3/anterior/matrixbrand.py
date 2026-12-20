#!/usr/bin/env python3

import random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass

# ---------------- CONFIG ----------------

OUTPUT_FILE = "matrix_ceac.mp4"

WIDTH = 1920
HEIGHT = 1080
FPS = 30
DURATION_SECONDS = 60

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

FONT_SIZE = 32
TITLE_FONT_SIZE = 38

COLUMN_SPACING = 26
ROW_SPACING = 34

# Más parecido al código Matrix: mucho katakana y símbolos.
KATAKANA = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜｦﾝ"
GLYPHS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ@#$%&*+-=<>"

MIN_LEN = 6
MAX_LEN = 20

HEAD_COLOR = (210, 255, 210)
TAIL_BASE = (30, 180, 60)
TEXT_COLOR = (220, 255, 220)

TITLE_TEXT = "José Vicente Carratalá Sanchis"

SECOND_TEXTS = [
    "Desarrollo de Aplicaciones Multiplataforma",
    "Desarrollo de Aplicaciones Web",
    "Administración de Sistemas Informáticos y Redes",
]

TEXT_CHANGE_SECONDS = 20

BACKGROUND_FADE = 0.82

# Probabilidad de que una letra fijada empiece su proceso de erosión.
EROSION_START_PROBABILITY_PER_FRAME = 0.0015

# Duración de la erosión: durante estos frames cicla letras aleatorias
# y se oscurece progresivamente antes de desaparecer.
EROSION_FRAMES_MIN = 12
EROSION_FRAMES_MAX = 32

CELL_CLEAR_PADDING_X = 3
CELL_CLEAR_PADDING_Y = 2


# ---------------- MODEL ----------------

@dataclass
class Drop:
    row: int
    length: int
    delay: int
    tick: int
    col: int


@dataclass
class ErodingLetter:
    frames_left: int
    total_frames: int


def rand_matrix_char():
    # Ahora sí: katakana con mucha más presencia.
    if random.random() < 0.72:
        return random.choice(KATAKANA)
    return random.choice(GLYPHS)


def gradient_color(t, length):
    fade = max(0.0, 1.0 - (t / (length + 1)))
    return (
        int(TAIL_BASE[0] * fade),
        int(TAIL_BASE[1] * fade + 10),
        int(TAIL_BASE[2] * fade),
    )


def scale_color(color, factor):
    factor = max(0.0, min(1.0, factor))
    return (
        int(color[0] * factor),
        int(color[1] * factor),
        int(color[2] * factor),
    )


def new_drop(col, total_rows):
    return Drop(
        row=random.randint(-total_rows, 0),
        length=random.randint(MIN_LEN, MAX_LEN),
        delay=random.randint(1, 4),
        tick=0,
        col=col,
    )


def centered_targets(row, text, total_cols):
    if len(text) > total_cols - 4:
        text = text[:max(1, total_cols - 7)] + "..."

    start_col = max(0, (total_cols - len(text)) // 2)

    targets = {}
    for i, ch in enumerate(text):
        if ch != " ":
            targets[(row, start_col + i)] = ch

    return targets


def build_targets(total_cols, total_rows, subtitle):
    title_row = max(1, total_rows // 3)
    subtitle_row = max(3, (total_rows * 2) // 3)

    targets = {}
    targets.update(centered_targets(title_row, TITLE_TEXT, total_cols))
    targets.update(centered_targets(subtitle_row, subtitle, total_cols))

    return targets


def clear_cell(draw, x, y):
    draw.rectangle(
        (
            x - CELL_CLEAR_PADDING_X,
            y - CELL_CLEAR_PADDING_Y,
            x + COLUMN_SPACING + CELL_CLEAR_PADDING_X,
            y + ROW_SPACING + CELL_CLEAR_PADDING_Y,
        ),
        fill=(0, 0, 0),
    )


def draw_glow_text(draw, x, y, text, font, color, clear=True):
    if clear:
        clear_cell(draw, x, y)

    shadow = scale_color(color, 0.22)
    draw.text((x + 2, y + 2), text, font=font, fill=shadow)
    draw.text((x, y), text, font=font, fill=color)


def update_erosion(locked, eroding):
    # Algunas letras bloqueadas empiezan a erosionarse.
    for key in list(locked.keys()):
        if key not in eroding and random.random() < EROSION_START_PROBABILITY_PER_FRAME:
            total = random.randint(EROSION_FRAMES_MIN, EROSION_FRAMES_MAX)
            eroding[key] = ErodingLetter(
                frames_left=total,
                total_frames=total,
            )

    # Las letras erosionadas avanzan hasta desaparecer.
    for key in list(eroding.keys()):
        eroding[key].frames_left -= 1

        if eroding[key].frames_left <= 0:
            if key in locked:
                del locked[key]
            del eroding[key]


def main():
    random.seed()

    total_cols = WIDTH // COLUMN_SPACING
    total_rows = HEIGHT // ROW_SPACING

    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    title_font = ImageFont.truetype(FONT_PATH, TITLE_FONT_SIZE)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_FILE, fourcc, FPS, (WIDTH, HEIGHT))

    if not writer.isOpened():
        raise RuntimeError("No se pudo crear el archivo MP4")

    drops = [new_drop(col, total_rows) for col in range(total_cols)]

    current_subtitle_index = -1
    targets = {}
    locked = {}
    eroding = {}

    background = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))

    total_frames = FPS * DURATION_SECONDS

    for frame in range(total_frames):
        seconds = frame / FPS
        subtitle_index = int(seconds // TEXT_CHANGE_SECONDS) % len(SECOND_TEXTS)

        if subtitle_index != current_subtitle_index:
            current_subtitle_index = subtitle_index
            targets = build_targets(
                total_cols,
                total_rows,
                SECOND_TEXTS[current_subtitle_index],
            )

            # No se reinicia la simulación.
            # Solo se eliminan letras fijadas que ya no pertenezcan al texto actual.
            locked = {
                key: value
                for key, value in locked.items()
                if key in targets and targets[key] == value
            }

            eroding = {
                key: value
                for key, value in eroding.items()
                if key in locked
            }

        frame_img = Image.blend(
            Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0)),
            background,
            BACKGROUND_FADE,
        )

        draw = ImageDraw.Draw(frame_img)

        update_erosion(locked, eroding)

        occupied = set()

        for d in drops:
            d.tick += 1

            if d.tick % d.delay == 0:
                d.row += 1

            positions = []

            if 0 <= d.row < total_rows:
                positions.append((d.row, d.col, 0))

            for t in range(1, d.length + 1):
                r = d.row - t
                if 0 <= r < total_rows:
                    positions.append((r, d.col, t))

            for r, c, t in positions:
                key = (r, c)

                if key in occupied:
                    continue

                occupied.add(key)

                x = c * COLUMN_SPACING
                y = r * ROW_SPACING

                # Si la lluvia toca una letra objetivo, siempre la deja fijada.
                if key in targets:
                    correct_char = targets[key]
                    locked[key] = correct_char

                    # Si estaba erosionándose, se regenera.
                    if key in eroding:
                        del eroding[key]

                    draw_glow_text(
                        draw,
                        x,
                        y,
                        correct_char,
                        title_font,
                        TEXT_COLOR,
                    )
                    continue

                if key in locked:
                    continue

                ch = rand_matrix_char()
                color = HEAD_COLOR if t == 0 else gradient_color(t, d.length)

                clear_cell(draw, x, y)
                draw.text((x, y), ch, font=font, fill=color)

            if d.row - d.length > total_rows + 3:
                nd = new_drop(d.col, total_rows)
                d.row = nd.row
                d.length = nd.length
                d.delay = nd.delay
                d.tick = 0

        # Dibujo final de letras fijadas y letras erosionándose.
        for (r, c), ch in list(locked.items()):
            key = (r, c)

            if key in occupied:
                continue

            occupied.add(key)

            x = c * COLUMN_SPACING
            y = r * ROW_SPACING

            if key in eroding:
                erosion = eroding[key]
                factor = erosion.frames_left / erosion.total_frames

                # Durante la erosión, ya no muestra la letra correcta:
                # cicla caracteres aleatorios y se va apagando.
                random_char = rand_matrix_char()
                color = scale_color(TEXT_COLOR, factor)

                draw_glow_text(
                    draw,
                    x,
                    y,
                    random_char,
                    title_font,
                    color,
                )
            else:
                draw_glow_text(
                    draw,
                    x,
                    y,
                    ch,
                    title_font,
                    TEXT_COLOR,
                )

        background = frame_img.copy()

        frame_bgr = cv2.cvtColor(np.array(frame_img), cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

        if frame % FPS == 0:
            print(f"Renderizando: {int(seconds):3d}/{DURATION_SECONDS} segundos")

    writer.release()
    print(f"Vídeo guardado en: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
