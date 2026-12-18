#!/usr/bin/env python3
"""Headless 1920x1080 elliptical billiard with musical perimeter notes.
Requires numpy, opencv-python-headless, FFmpeg. Runs faster than real time if hardware permits.
"""
import argparse
import colorsys
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime

import cv2
import numpy as np

W, H, PAD, BALL_RADIUS = 1920, 1080, 65, 10
CX, CY = W / 2, H / 2
A, B = CX - PAD - BALL_RADIUS, CY - PAD - BALL_RADIUS


def light_color(rng):
    """RGB components each >=127, bright but with visible chroma."""
    hue = rng.random()
    saturation = rng.uniform(.40, 1.0)
    value = rng.uniform(.80, 1.0)
    return hue, saturation, value


def to_bgr(hsv):
    rgb = colorsys.hsv_to_rgb(*hsv)
    # Preserve hue while guaranteeing each RGB channel >= 127.
    return tuple(int(round(127 + 128 * v)) for v in rgb[::-1])


def nvenc_works():
    p = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi',
                        '-i', 'color=c=black:s=64x64:r=1', '-frames:v', '1',
                        '-c:v', 'h264_nvenc', '-f', 'null', '-'], capture_output=True)
    return p.returncode == 0


def next_collision(x, y, vx, vy):
    dx, dy = x-CX, y-CY
    qa = vx*vx/(A*A) + vy*vy/(B*B)
    qb = 2*(dx*vx/(A*A) + dy*vy/(B*B))
    qc = dx*dx/(A*A) + dy*dy/(B*B) - 1
    return max(0., (-qb + math.sqrt(max(0., qb*qb-4*qa*qc)))/(2*qa))


# Seven natural notes per repetition; each repetition uses the same pitch octave.
NOTE_NAMES = ('C', 'D', 'E', 'F', 'G', 'A', 'B')
NOTE_SEMITONES = (0, 2, 4, 5, 7, 9, 11)
# Common rainbow / Boomwhackers-inspired note palette (RGB).
NOTE_RGB = ((255, 55, 55), (255, 145, 30), (255, 225, 35),
            (55, 210, 75), (45, 130, 255), (95, 65, 210), (205, 65, 240))
NOTE_BGR = tuple(tuple(reversed(rgb)) for rgb in NOTE_RGB)



def perimeter_lookup(samples=16384):
    """Map polar parameter to true cumulative ellipse arc length."""
    theta = np.linspace(0, 2 * math.pi, samples + 1)
    speeds = np.hypot(A * np.sin(theta), B * np.cos(theta))
    lengths = np.zeros(samples + 1)
    lengths[1:] = np.cumsum((speeds[1:] + speeds[:-1]) * np.diff(theta) / 2)
    return theta, lengths / lengths[-1]


PERIMETER_THETA, PERIMETER_FRACTION = perimeter_lookup()


def collision_segment(x, y, repetitions):
    """Choose the natural note corresponding to the collision's arc-length segment."""
    theta = math.atan2((y - CY) / B, (x - CX) / A) % (2 * math.pi)
    fraction = float(np.interp(theta, PERIMETER_THETA, PERIMETER_FRACTION))
    segment = min(7 * repetitions - 1, int(fraction * 7 * repetitions))
    return segment


def collision_note(x, y, repetitions):
    return collision_segment(x, y, repetitions) % 7


def note_frequency(note_index, octave):
    midi = 12 * (octave + 1) + NOTE_SEMITONES[note_index]
    return 440.0 * 2 ** ((midi - 69) / 12)


def advance(x, y, vx, vy, dt, events=None, elapsed=0, repetitions=1):
    remaining = dt
    for _ in range(100):
        if remaining <= 1e-9:
            break
        hit = next_collision(x, y, vx, vy)
        step = min(remaining, hit)
        x, y = x + vx * step, y + vy * step
        remaining -= step
        if hit > step + 1e-9 or remaining <= 1e-9:
            break
        nx, ny = (x-CX)/(A*A), (y-CY)/(B*B)
        length = math.hypot(nx, ny)
        nx, ny = nx/length, ny/length
        if events is not None:
            events.append(((elapsed + dt - remaining) / 30, collision_note(x, y, repetitions)))
        dot = vx*nx + vy*ny
        vx, vy = vx - 2*dot*nx, vy - 2*dot*ny
        x, y = x - nx*1e-7, y - ny*1e-7
    else:
        raise RuntimeError('Too many collisions in a single frame')
    return x, y, vx, vy


def create_audio(path, events, duration, volume, octave, rate=32000):
    """Stream polyphonic, sustained, softly plucked natural notes into a WAV."""
    n = round(duration * rate)
    length = round(0.65 * rate)
    t = np.arange(length, dtype=np.float64) / rate
    # Soft attack, slow musical decay; harmonics make the notes richer than sine beeps.
    envelope = (1 - np.exp(-t * 65)) * np.exp(-t * 5.5)
    tones = []
    for note in range(7):
        f = note_frequency(note, octave)
        waveform = (np.sin(2*np.pi*f*t)
                    + .28*np.sin(2*np.pi*2*f*t)
                    + .10*np.sin(2*np.pi*3*f*t)) / 1.38
        tones.append((waveform * envelope * volume * 32767).astype(np.float32))
    samples = [(max(0, round(when * rate)), note) for when, note in events]
    samples.sort()
    with wave.open(path, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        chunk = rate * 4
        index = 0
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            data = np.zeros(stop - start, dtype=np.float32)
            while index < len(samples) and samples[index][0] < stop:
                index += 1
            j = index - 1
            while j >= 0 and samples[j][0] + length > start:
                pos, note = samples[j]
                lo, hi = max(start, pos), min(stop, pos + length)
                if hi > lo:
                    data[lo-start:hi-start] += tones[note][lo-pos:hi-pos]
                j -= 1
            # Gentle saturation avoids harsh clipping when many balls strike together.
            data = 32767 * np.tanh(data / 32767)
            wav.writeframes(data.astype('<i2').tobytes())


def new_simulation(rng, args):
    theta = rng.uniform(0, 2*math.pi)
    radial = math.sqrt(rng.random())*.98
    x, y = CX+A*radial*math.cos(theta), CY+B*radial*math.sin(theta)
    angle = rng.uniform(0, 2*math.pi)
    speed = rng.uniform(args.speed_min, args.speed_max)
    line_hsv, ball_hsv = light_color(rng), light_color(rng)
    shift_hue = rng.random() < args.hue_change_probability
    direction = rng.choice((-1, 1))
    increment = direction*rng.uniform(min(.25,args.hue_step), args.hue_step)/360 if args.hue_step else 0
    return x, y, speed*math.cos(angle), speed*math.sin(angle), line_hsv, ball_hsv, shift_hue, increment


def segment_polylines(repetitions):
    """Precalculate equally spaced perimeter arcs using true ellipse arc length."""
    segments = []
    count = 7 * repetitions
    for k in range(count):
        fractions = np.linspace(k/count, (k+1)/count, 90)
        angles = np.interp(fractions, PERIMETER_FRACTION, PERIMETER_THETA)
        xs = CX + (A + BALL_RADIUS) * np.cos(angles)
        ys = CY + (B + BALL_RADIUS) * np.sin(angles)
        points = np.rint(np.column_stack((xs, ys))).astype(np.int32).reshape((-1, 1, 2))
        segments.append(points)
    return segments


def clear_trail(trail, arcs):
    trail.fill(0)
    for index, points in enumerate(arcs):
        cv2.polylines(trail, [points], False, NOTE_BGR[index % 7], 3, cv2.LINE_AA)


def draw_highlights(frame, arcs, flashes, frame_number, flash_frames):
    """Temporary brighter/thicker outline, never baked into the permanent trails."""
    for segment, last_frame in flashes.items():
        age = frame_number - last_frame
        if 0 <= age < flash_frames:
            strength = 1 - age / flash_frames
            color = NOTE_BGR[segment % 7]
            bright = tuple(round(c + (255 - c) * strength) for c in color)
            cv2.polylines(frame, [arcs[segment]], False, bright,
                          max(4, round(4 + 10 * strength)), cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=None)
    p.add_argument('--hours', type=float, default=1.)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--reset-minutes', type=float, default=5., help='Restart simulation every N minutes of video')
    p.add_argument('--balls-min', type=int, default=2, help='Minimum balls per restart')
    p.add_argument('--balls-max', type=int, default=8, help='Maximum balls per restart')
    p.add_argument('--speed-min', type=float, default=3.)
    p.add_argument('--speed-max', type=float, default=20.)
    p.add_argument('--encoder', choices=['auto','nvenc','cpu'], default='auto')
    p.add_argument('--preset', default=None)
    p.add_argument('--crf', type=int, default=20)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--hue-change-probability', type=float, default=.10)
    p.add_argument('--hue-step', type=float, default=2., help='Maximum degrees per bounce')
    p.add_argument('--repetitions-min', type=int, default=1, help='Minimum note cycles around ellipse (1..4)')
    p.add_argument('--repetitions-max', type=int, default=4, help='Maximum note cycles around ellipse (1..4)')
    p.add_argument('--note-octave', type=int, default=4, help='Pitch octave (4 = middle C through B4)')
    p.add_argument('--highlight-seconds', type=float, default=.35, help='How long a struck perimeter segment glows')
    p.add_argument('--sound-volume', type=float, default=.12, help='0 (mute) to 1')
    args = p.parse_args()
    if not shutil.which('ffmpeg'):
        sys.exit('Install FFmpeg: sudo apt install ffmpeg')
    if args.reset_minutes <= 0 or args.fps <= 0 or args.hours <= 0 or args.speed_min <= 0 or args.speed_max < args.speed_min:
        p.error('Invalid duration, fps, or speed')
    if not 0 <= args.hue_change_probability <= 1 or args.hue_step < 0 or not 0 <= args.sound_volume <= 1:
        p.error('Invalid hue probability, hue step, or volume')
    if args.balls_min < 1 or args.balls_max < args.balls_min:
        p.error('Invalid ball count range')
    if not (1 <= args.repetitions_min <= args.repetitions_max <= 4):
        p.error('Note repetitions must be between 1 and 4')
    if not (1 <= args.note_octave <= 7):
        p.error('Note octave must be between 1 and 7')
    if args.highlight_seconds < 0:
        p.error('Highlight duration must be nonnegative')
    rng = random.Random(args.seed)
    reset_frames = max(1, round(args.reset_minutes * 60 * args.fps))
    # Generate every chapter's starting state once, reused in audio and video passes.
    # This guarantees bounce sounds remain synchronized after each reset.
    frames = round(args.hours*3600*args.fps)
    duration = frames/args.fps
    output = args.output or 'ellipse_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.mp4'
    dt = 30/args.fps
    chapters = [(rng.randint(args.repetitions_min, args.repetitions_max),
                 [new_simulation(rng, args) for _ in range(rng.randint(args.balls_min, args.balls_max))])
                for _ in range((frames-1)//reset_frames+1)]
    # Physics-only pass for audio: each chapter starts from its own initial state.
    events = []
    for chapter_idx, (repetitions, initial_balls) in enumerate(chapters):
        start_frame = chapter_idx * reset_frames
        stop_frame = min(frames, start_frame + reset_frames)
        for initial in initial_balls:
            sx, sy, svx, svy = initial[:4]
            for i in range(start_frame, stop_frame):
                sx, sy, svx, svy = advance(sx, sy, svx, svy, dt, events=events, elapsed=i*dt, repetitions=repetitions)
    events.sort()  # Audio mixer expects chronological collisions across all balls.
    repetitions, initial_balls = chapters[0]
    balls = [list(ball) + [to_bgr(ball[5])] for ball in initial_balls]
    use_nvenc = args.encoder != 'cpu' and nvenc_works()
    if args.encoder == 'nvenc' and not use_nvenc:
        sys.exit('NVENC unavailable. Try --encoder cpu')
    codec = (['-c:v','h264_nvenc','-preset',args.preset or 'p1','-cq','21','-b:v','0']
             if use_nvenc else ['-c:v','libx264','-preset',args.preset or 'ultrafast','-crf',str(args.crf)])
    trail = np.zeros((H,W,3),dtype=np.uint8)
    arcs = segment_polylines(repetitions)
    clear_trail(trail, arcs)
    flashes = {}
    flash_frames = max(1, round(args.highlight_seconds * args.fps))
    print(f'Output: {output}\nFrames: {frames:,} | Bounce sounds: {len(events):,} | Chapters: {len(chapters)} (reset every {args.reset_minutes:g} min)')
    print(f'Encoder: {"NVENC" if use_nvenc else "x264"} | Balls per chapter: {[len(c[1]) for c in chapters]}', flush=True)
    print(f'Note cycles per chapter: {[c[0] for c in chapters]} | Notes: C D E F G A B (octave {args.note_octave})', flush=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='ellipse_') as tmp:
        wav = os.path.join(tmp,'bounces.wav')
        create_audio(wav, events, duration, args.sound_volume, args.note_octave)
        cmd = ['ffmpeg','-hide_banner','-loglevel','error','-y',
               '-f','rawvideo','-pixel_format','bgr24','-video_size',f'{W}x{H}',
               '-framerate',str(args.fps),'-i','pipe:0', '-i',wav,
               '-map','0:v:0','-map','1:a:0',*codec,'-pix_fmt','yuv420p',
               '-c:a','aac','-b:a','128k','-shortest','-movflags','+faststart',output]
        process = subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=8*1024*1024)
        try:
            for i in range(frames):
                if i and i % reset_frames == 0:
                    chapter_idx = i // reset_frames
                    repetitions, initial_balls = chapters[chapter_idx]
                    balls = [list(ball) + [to_bgr(ball[5])] for ball in initial_balls]
                    arcs = segment_polylines(repetitions)
                    clear_trail(trail, arcs)
                    flashes.clear()
                    print(f'\nReset at video {i/args.fps/60:.2f} min | '
                          f'chapter {chapter_idx+1}/{len(chapters)} | balls: {len(balls)} | note cycles: {repetitions}', flush=True)

                # Every ball has independent position, velocity, colors and hue animation.
                for ball in balls:
                    x,y,vx,vy,line_hsv,ball_hsv,shift_hue,hue_increment = ball[:8]
                    active_color = ball[8]
                    remaining = dt
                    for _ in range(100):
                        if remaining <= 1e-9:
                            break
                        hit = next_collision(x,y,vx,vy)
                        step = min(remaining,hit)
                        xx,yy = x+vx*step,y+vy*step
                        cv2.line(trail,(round(x),round(y)),(round(xx),round(yy)),
                                 active_color,2,cv2.LINE_AA)
                        x,y = xx,yy
                        remaining -= step
                        if hit > step + 1e-9 or remaining <= 1e-9:
                            break
                        segment = collision_segment(x, y, repetitions)
                        active_color = NOTE_BGR[segment % 7]
                        flashes[segment] = i
                        nx,ny = (x-CX)/(A*A),(y-CY)/(B*B)
                        normal = math.hypot(nx,ny)
                        nx /= normal
                        ny /= normal
                        dot = vx*nx+vy*ny
                        vx,vy = vx-2*dot*nx,vy-2*dot*ny
                        x,y = x-nx*1e-7,y-ny*1e-7
                        if shift_hue:
                            line_hsv = ((line_hsv[0]+hue_increment)%1,*line_hsv[1:])
                            ball_hsv = ((ball_hsv[0]+hue_increment)%1,*ball_hsv[1:])
                    else:
                        raise RuntimeError('Too many collisions in one frame')
                    ball[:] = [x,y,vx,vy,line_hsv,ball_hsv,shift_hue,hue_increment,active_color]

                # Overlay all balls, write frame, restore the permanent trail.
                # Render flashes on a disposable frame, preserving the permanent drawing.
                frame = trail.copy()
                if args.highlight_seconds > 0:
                    draw_highlights(frame, arcs, flashes, i, flash_frames)
                flashes = {k: v for k, v in flashes.items() if i-v < flash_frames}
                for ball in balls:
                    bx,by = round(ball[0]),round(ball[1])
                    m = BALL_RADIUS+3
                    left,top = max(0,bx-m),max(0,by-m)
                    right,bottom = min(W,bx+m+1),min(H,by+m+1)
                    cv2.circle(frame,(bx,by),BALL_RADIUS,ball[8],-1,cv2.LINE_AA)
                process.stdin.write(memoryview(frame).cast('B'))
                if (i+1)%(args.fps*10)==0:
                    elapsed=time.monotonic()-start
                    rate=(i+1)/max(elapsed,1e-9)
                    print(f'\r{i+1:,}/{frames:,} frames | {rate:.1f} fps | ETA {(frames-i-1)/max(rate,1e-9)/60:.1f} min',end='',flush=True)
        except (KeyboardInterrupt,BrokenPipeError) as exc:
            process.stdin.close();process.wait()
            sys.exit(f'\nInterrupted: {exc}')
        process.stdin.close()
        error=process.stderr.read().decode(errors='replace')
        if process.wait():
            sys.exit(f'FFmpeg failed: {error}')
    print(f'\nCompleted in {(time.monotonic()-start)/60:.1f} minutes: {output}')

if __name__=='__main__':
    main()
