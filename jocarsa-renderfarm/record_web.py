#!/usr/bin/env python3
"""Render a local HTML file or HTTP(S) URL into a progressively written MP4."""
import argparse
import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse


def resolve_source(source):
    parsed = urlparse(source)
    if parsed.scheme in ('http', 'https'):
        if not parsed.hostname:
            raise ValueError('URL has no hostname')
        return source, parsed.hostname + parsed.path
    if parsed.scheme == 'file':
        if parsed.netloc not in ('', 'localhost'):
            raise ValueError('Only local file URIs are supported')
        path = Path(unquote(parsed.path)).expanduser().resolve()
    else:
        path = Path(source).expanduser().resolve()
    if path.is_file():
        return path.as_uri(), path.stem
    if parsed.scheme == 'file' or source.lower().endswith(('.html', '.htm')) or source.startswith(('/', './', '../', '~')):
        raise ValueError(f'Local file not found: {source}')
    url = 'https://' + source
    parsed = urlparse(url)
    if not parsed.hostname or '://' in source:
        raise ValueError('Expected an HTTP(S) URL or a local HTML file')
    return url, parsed.hostname + parsed.path


def add_render_args(parser):
    parser.add_argument('source', help='HTTP(S) URL or local HTML file')
    parser.add_argument('width', type=int)
    parser.add_argument('height', type=int)
    parser.add_argument('duration', type=float, help='Video duration in seconds')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--mode', choices=['fast', 'realtime'], default='fast')
    parser.add_argument('--encoder', choices=['auto', 'gpu', 'cpu'], default='auto')
    parser.add_argument('--quality', type=int, default=18, help='CRF/CQ (lower = higher quality)')
    parser.add_argument('--jpeg-quality', type=int, default=92)
    parser.add_argument('--threads', type=int, default=0, help='CPU encoder threads (0 = automatic)')
    parser.add_argument('--buffer', type=int, default=8, help='Maximum queued JPEG frames')
    parser.add_argument('--settle', type=float, default=0, help='Seconds to advance/wait after navigation')
    parser.add_argument('--chromium', help='Optional path to a system Chromium executable')
    parser.add_argument('--no-sandbox', action='store_true', help='Disable Chromium sandbox (trusted content only)')


def validate(args):
    if not 1 <= args.width <= 8192 or not 1 <= args.height <= 8192:
        raise ValueError('Width and height must be between 1 and 8192')
    if not math.isfinite(args.duration) or not 0 < args.duration <= 86400:
        raise ValueError('Duration must be between 0 and 86400 seconds (exclusive of 0)')
    if not 1 <= args.fps <= 120:
        raise ValueError('FPS must be between 1 and 120')
    if not 0 <= args.quality <= 51 or not 1 <= args.jpeg_quality <= 100:
        raise ValueError('Invalid quality (video 0–51; JPEG 1–100)')
    if not 0 <= args.threads <= 256 or not 1 <= args.buffer <= 32:
        raise ValueError('Invalid threads or frame buffer')
    if not math.isfinite(args.settle) or not 0 <= args.settle <= 120:
        raise ValueError('Settle must be between 0 and 120 seconds')
    return resolve_source(args.source)


def cpu_threads():
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 4)


def encoder_options(name, args):
    if name == 'h264_nvenc':
        return ['-c:v', name, '-preset', 'p1', '-rc', 'vbr', '-cq', str(args.quality),
                '-b:v', '0', '-rc-lookahead', '0', '-bf', '0']
    return ['-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'zerolatency',
            '-crf', str(args.quality), '-threads', str(args.threads or cpu_threads())]


def choose_encoder(args):
    if args.encoder == 'cpu':
        return 'libx264'
    # Test the actual resolution and requested options, not just encoder listing.
    width = (args.width + 1) // 2 * 2
    height = (args.height + 1) // 2 * 2
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i',
               f'color=s={width}x{height}:r={args.fps}', '-frames:v', '1',
               *encoder_options('h264_nvenc', args), '-pix_fmt', 'yuv420p', '-f', 'null', '-']
    try:
        check = subprocess.run(command, capture_output=True, timeout=20)
        if check.returncode == 0:
            return 'h264_nvenc'
        reason = check.stderr.decode(errors='replace').strip()[-500:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        reason = str(exc)
    if args.encoder == 'gpu':
        raise RuntimeError(f'NVENC unavailable: {reason}')
    print(f'NVENC unavailable; using CPU. {reason}', flush=True)
    return 'libx264'


def write_json(path, data):
    if path is None:
        return
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data), encoding='utf-8')
    temp.replace(path)


def render(args):
    from playwright.sync_api import sync_playwright
    url, source_name = validate(args)
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('FFmpeg is not installed')
    name = re.sub(r'[^a-zA-Z0-9_-]+', '_', source_name).strip('_')[:120] or 'recording'
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    epoch = int(time.time())
    final = output_dir / f'{name}_{epoch}.mp4'
    partial = output_dir / f'{name}_{epoch}.partial.mp4'
    while final.exists() or partial.exists():
        epoch += 1
        final = output_dir / f'{name}_{epoch}.mp4'
        partial = output_dir / f'{name}_{epoch}.partial.mp4'
    progress_file = Path(args.progress_file).resolve() if args.progress_file else None
    total = max(1, round(args.duration * args.fps))
    count = 0
    start = None
    encoder = None
    frames = queue.Queue(maxsize=args.buffer)
    errors = []
    stop = threading.Event()
    sent = 0
    last_update = 0.0

    def report(stage, force=False, error=None):
        nonlocal last_update
        now = time.monotonic()
        if not force and now - last_update < 0.5:
            return
        last_update = now
        elapsed = max(now - start, 0.001) if start is not None else 0
        rate = count / elapsed if elapsed else 0
        file = final if final.exists() else partial
        data = dict(stage=stage, frames=count, total_frames=total,
                    progress=round(100 * count / total, 2), capture_fps=round(rate, 2),
                    speed=round(rate / args.fps, 2), eta=round((total-count)/rate, 1) if rate else None,
                    bytes=file.stat().st_size if file.exists() else 0,
                    elapsed=round(elapsed, 2), encoder=encoder, sent_frames=sent,
                    output_file=str(final) if stage == 'completed' else None, error=error)
        write_json(progress_file, data)
        if force or stage == 'rendering':
            print(f"{stage.upper():12} {count}/{total} | {data['progress']:6.2f}% | "
                  f"{rate:5.1f} fps | {data['speed']:.2f}x | {data['bytes']/1048576:.1f} MB", flush=True)

    report('initializing', True)
    encoder = choose_encoder(args)
    print(f'Encoder: {encoder} | {args.width}x{args.height} | {args.fps} FPS | {args.mode}', flush=True)
    print(f'Source: {url}\nOutput: {final}', flush=True)
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n',
               '-f', 'image2pipe', '-framerate', str(args.fps), '-vcodec', 'mjpeg',
               '-probesize', '32', '-analyzeduration', '0', '-i', 'pipe:0',
               '-an', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p',
               *encoder_options(encoder, args), '-g', str(args.fps),
               '-movflags', '+frag_keyframe+empty_moov+default_base_moof', '-flush_packets', '1', str(partial)]
    process = None
    writer = None

    def write_frames():
        nonlocal sent
        try:
            while not stop.is_set():
                try:
                    frame = frames.get(timeout=0.2)
                except queue.Empty:
                    if process.poll() is not None:
                        raise RuntimeError(f'FFmpeg exited early ({process.returncode})')
                    continue
                if frame is None:
                    break
                process.stdin.write(frame)
                sent += 1
            process.stdin.close()
            code = process.wait()
            if code != 0:
                raise RuntimeError(f'FFmpeg exited with code {code}')
        except Exception as exc:
            errors.append(str(exc))
            stop.set()

    def enqueue(frame):
        while not stop.is_set():
            try:
                frames.put(frame, timeout=0.2)
                return
            except queue.Full:
                if process.poll() is not None:
                    raise RuntimeError(f'FFmpeg exited early ({process.returncode})')
        raise RuntimeError('; '.join(errors) or 'Encoder stopped')

    try:
        with sync_playwright() as pw:
            launch = dict(headless=True, args=['--autoplay-policy=no-user-gesture-required',
                          '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
                          '--disable-backgrounding-occluded-windows', '--enable-gpu-rasterization'],
                          chromium_sandbox=not args.no_sandbox)
            if args.chromium:
                launch['executable_path'] = str(Path(args.chromium).expanduser().resolve())
            browser = pw.chromium.launch(**launch)
            try:
                context = browser.new_context(viewport={'width': args.width, 'height': args.height}, device_scale_factor=1)
                page = context.new_page()
                if args.mode == 'fast':
                    now = datetime.now(timezone.utc)
                    page.clock.install(time=now)
                    # Pause while on the blank page; use a future instant, not an already elapsed timestamp.
                    page.clock.pause_at(now + timedelta(seconds=2))
                report('loading', True)
                page.goto(url, wait_until='domcontentloaded', timeout=60000)
                if args.settle:
                    if args.mode == 'fast':
                        page.clock.run_for(round(args.settle * 1000))
                    else:
                        page.wait_for_timeout(args.settle * 1000)
                process = subprocess.Popen(command, stdin=subprocess.PIPE, start_new_session=False)
                writer = threading.Thread(target=write_frames, name='ffmpeg-writer', daemon=True)
                writer.start()
                start = time.monotonic()
                previous_ms = 0
                last_frame = None
                for index in range(total):
                    if stop.is_set():
                        raise RuntimeError('; '.join(errors))
                    if args.mode == 'fast':
                        ms = round(index * 1000 / args.fps)
                        if ms > previous_ms:
                            page.clock.run_for(ms - previous_ms)
                        previous_ms = ms
                        frame = page.screenshot(type='jpeg', quality=args.jpeg_quality, timeout=30000)
                    else:
                        target = start + index / args.fps
                        delay = target - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                        # Fill already missed output slots with the last captured frame.
                        if last_frame is not None and time.monotonic() >= target + 1 / args.fps:
                            frame = last_frame
                        else:
                            frame = page.screenshot(type='jpeg', quality=args.jpeg_quality, timeout=30000)
                            last_frame = frame
                    enqueue(frame)
                    count += 1
                    report('rendering')
                report('finalizing', True)
                enqueue(None)
                # Chromium no longer needs to stay open while FFmpeg finishes.
            finally:
                browser.close()
        if writer is not None:
            writer.join(timeout=120)
            if writer.is_alive():
                raise RuntimeError('FFmpeg timed out while finalizing')
        if errors:
            raise RuntimeError('; '.join(errors))
        if sent != total or not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError('Incomplete encoding')
        partial.rename(final)
        report('completed', True)
        print(f'Completed: {final}', flush=True)
        return final
    except BaseException as exc:
        stop.set()
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if writer is not None:
            writer.join(timeout=5)
        report('failed', True, str(exc) or type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    parser.add_argument('--output-dir', default='.')
    parser.add_argument('--progress-file', help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        render(args)
    except KeyboardInterrupt:
        print('Interrupted; any partial MP4 has been retained.', flush=True)
        return 130
    except Exception as exc:
        print(f'ERROR: {exc}', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
