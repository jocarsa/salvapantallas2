#!/usr/bin/env python3
"""Render a local HTML file or HTTP(S) URL into a progressively written MP4."""
import argparse
import io
import json
import math
import os
import signal
import queue
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

from canvas_capture import FrameCapture
from checkpoints import atomic_bytes, durable_rename, fsync_dir, join_segments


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
    parser.add_argument('fps_positional', metavar='FPS', type=int, nargs='?', help='Output frames per second (default: 30)')
    parser.add_argument('--fps', type=int, default=None, help='Output FPS (alternative to positional FPS)')
    parser.add_argument('--mode', choices=['fast', 'realtime'], default='fast')
    parser.add_argument('--encoder', choices=['auto', 'gpu', 'cpu'], default='auto')
    parser.add_argument('--quality', type=int, default=18, help='CRF/CQ (lower = higher quality)')
    parser.add_argument('--jpeg-quality', type=int, default=85)
    parser.add_argument('--capture', choices=['auto','canvas','screenshot'], default='auto', help='Auto: safe direct 2D canvas capture, with screenshot fallback')
    parser.add_argument('--threads', type=int, default=0, help='CPU encoder threads (0 = automatic)')
    parser.add_argument('--buffer', type=int, default=16, help='Maximum queued JPEG frames')
    parser.add_argument('--settle', type=float, default=0, help='Seconds to advance/wait after navigation')
    parser.add_argument('--chromium', help='Optional path to a system Chromium executable')
    parser.add_argument('--checkpoint-seconds', type=float, default=30, help='Close and fsync a video segment after this many seconds of video')
    parser.add_argument('--preview-interval', type=float, default=5, help='Live JPEG refresh interval in wall seconds (0 disables)')
    parser.add_argument('--no-sandbox', action='store_true', help='Disable Chromium sandbox (trusted content only)')


def validate(args):
    positional = getattr(args, 'fps_positional', None)
    if positional is not None and args.fps is not None and positional != args.fps:
        raise ValueError('Conflicting positional FPS and --fps values')
    args.fps = args.fps if args.fps is not None else (positional if positional is not None else 30)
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
    if not math.isfinite(args.checkpoint_seconds) or not 1 <= args.checkpoint_seconds <= 600:
        raise ValueError("Checkpoint interval must be 1–600 seconds")
    if not math.isfinite(args.preview_interval) or not 0 <= args.preview_interval <= 60:
        raise ValueError("Preview interval must be 0–60 seconds")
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


def write_json(path, data, durable=False):
    if path is not None:
        atomic_bytes(path, json.dumps(data).encode(), durable)


def render(args):
    from playwright.sync_api import sync_playwright
    from PIL import Image
    url, source_name = validate(args)
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise RuntimeError('FFmpeg and FFprobe are required')
    name = re.sub(r'[^a-zA-Z0-9_-]+', '_', source_name).strip('_')[:120] or 'recording'
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    epoch = int(time.time())
    while True:
        final = output_dir / f'{name}_{epoch}.mp4'
        chunks = output_dir / f'{name}_{epoch}.checkpoints'
        if not final.exists():
            try:
                chunks.mkdir()
                fsync_dir(output_dir)
                break
            except FileExistsError:
                pass
        epoch += 1
    progress_file = Path(args.progress_file).resolve() if args.progress_file else None
    preview_file = Path(args.preview_file).resolve() if getattr(args, 'preview_file', None) else None
    pause_file = Path(args.pause_file).resolve() if getattr(args,'pause_file',None) else None
    supervisor_pid = getattr(args,'supervisor_pid',None)
    if supervisor_pid is not None:
        def watch_parent():
            while True:
                if os.getppid()!=supervisor_pid:
                    os.killpg(os.getpgrp(), signal.SIGKILL)
                time.sleep(1)
        threading.Thread(target=watch_parent,daemon=True).start()
    pause_marker = object()
    pause_drained = threading.Event()
    paused_at = None
    total = max(1, round(args.duration * args.fps))
    chunk_frames = max(1, round(args.checkpoint_seconds * args.fps))
    count = sent = committed = committed_bytes = 0
    start = None
    encoder = None
    frames = queue.Queue(maxsize=args.buffer)
    errors = []
    stop = threading.Event()
    last_update = 0.0
    last_preview = -float('inf')
    process = None
    writer = None
    active_part = None
    capture = None
    profile = dict(clock=0.0, capture=0.0, preview=0.0, enqueue=0.0)

    def report(stage, force=False, error=None):
        nonlocal last_update
        now = time.monotonic()
        if not force and now-last_update < .5:
            return
        last_update = now
        elapsed = max((paused_at if paused_at is not None else now)-start,.001) if start is not None else 0
        rate = count/elapsed if elapsed and stage not in ('pausing','paused') else 0
        # The writer may rename a part file between stat calls.
        try:
            draft_bytes = active_part.stat().st_size if active_part else 0
        except FileNotFoundError:
            draft_bytes = 0
        size = final.stat().st_size if final.exists() else committed_bytes + draft_bytes
        data = dict(stage=stage,frames=count,total_frames=total,
                    progress=round(100*count/total,2),capture_fps=round(rate,2),
                    speed=round(rate/args.fps,2),eta=round((total-count)/rate,1) if rate else None,
                    bytes=size,elapsed=round(elapsed,2),encoder=encoder,sent_frames=sent,
                    checkpoint_frames=committed,capture_method=capture.actual if capture else None,
                    profile_ms_per_frame={k:round(v*1000/max(1,count),2) for k,v in profile.items()},output_file=str(final) if stage=='completed' else None,error=error)
        write_json(progress_file,data,durable=stage=='completed')
        if force or stage=='rendering':
            print(f"{stage.upper():12} {count}/{total} | {data['progress']:6.2f}% | "
                  f"{rate:5.1f} fps | {data['speed']:.2f}x | {committed} safe frames",flush=True)

    def update_preview(frame):
        nonlocal last_preview
        now = time.monotonic()
        if not preview_file or not args.preview_interval or now-last_preview < args.preview_interval:
            return
        last_preview = now
        try:
            with Image.open(io.BytesIO(frame)) as image:
                image.thumbnail((640,360))
                buffer = io.BytesIO()
                image.convert('RGB').save(buffer,format='JPEG',quality=78)
            atomic_bytes(preview_file.with_name('full-'+preview_file.name),frame)
            atomic_bytes(preview_file,buffer.getvalue())
        except Exception as exc:
            # Preview failure must not lose the rendering job.
            print(f'Preview unavailable: {exc}',flush=True)

    def write_frames():
        nonlocal process,active_part,sent,committed,committed_bytes
        segment_no = 0
        pending = 0

        def open_chunk():
            nonlocal process,active_part,segment_no
            segment_no += 1
            active_part = chunks/f'segment_{segment_no:08d}.part.mp4'
            command = ['ffmpeg','-hide_banner','-loglevel','error','-n',
                       '-threads','2','-f','image2pipe','-framerate',str(args.fps),'-vcodec','mjpeg',
                       '-probesize','32','-analyzeduration','0','-i','pipe:0',
                       '-an','-filter_threads','1','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p',
                       *encoder_options(encoder,args),'-g',str(args.fps),
                       str(active_part)]
            process = subprocess.Popen(command,stdin=subprocess.PIPE)

        def close_chunk():
            nonlocal process,active_part,pending,committed,committed_bytes
            process.stdin.close()
            code=process.wait(timeout=120)
            if code != 0:
                raise RuntimeError(f'FFmpeg segment exited with code {code}')
            target=chunks/f'segment_{segment_no:08d}.mp4'
            durable_rename(active_part,target)
            committed += pending
            committed_bytes += target.stat().st_size
            process = None
            active_part = None
            pending = 0
            print(f'CHECKPOINT {segment_no}: {committed} frames durable',flush=True)

        try:
            while not stop.is_set():
                try:
                    frame=frames.get(timeout=.2)
                except queue.Empty:
                    if process is not None and process.poll() is not None:
                        raise RuntimeError(f'FFmpeg exited early ({process.returncode})')
                    continue
                if frame is None:
                    if pending:
                        close_chunk()
                    return
                if frame is pause_marker:
                    if pending:
                        close_chunk()
                    pause_drained.set()
                    continue
                if process is None:
                    open_chunk()
                process.stdin.write(frame)
                sent+=1
                pending+=1
                if pending>=chunk_frames:
                    close_chunk()
        except BaseException as exc:
            errors.append(str(exc))
            stop.set()

    def enqueue(frame):
        while not stop.is_set():
            try:
                frames.put(frame,timeout=.2)
                return
            except queue.Full:
                continue
        raise RuntimeError('; '.join(errors) or 'Encoder stopped')

    def wait_if_paused(last_captured):
        nonlocal start,paused_at,last_preview
        if not pause_file or not pause_file.exists():
            return
        paused_at=time.monotonic()
        report('pausing',True)
        if last_captured is not None:
            last_preview=-float('inf')
            update_preview(last_captured)
        pause_drained.clear()
        enqueue(pause_marker)
        while not pause_drained.wait(.2):
            if stop.is_set():
                raise RuntimeError('; '.join(errors) or 'Encoder stopped')
        report('paused',True)
        while pause_file.exists():
            if supervisor_pid is not None and os.getppid()!=supervisor_pid:
                raise RuntimeError('Scheduler exited during pause; durable checkpoints retained')
            if stop.wait(.15):
                raise RuntimeError('; '.join(errors) or 'Encoder stopped')
        start+=time.monotonic()-paused_at
        paused_at=None
        last_preview=-float('inf')
        report('rendering',True)

    try:
        report('initializing',True)
        encoder=choose_encoder(args)
        print(f'Encoder: {encoder} | {args.width}x{args.height} | {args.fps} FPS | {args.mode}',flush=True)
        print(f'Source: {url}\nOutput: {final}',flush=True)
        with sync_playwright() as pw:
            launch=dict(headless=True,args=['--autoplay-policy=no-user-gesture-required',
                          '--disable-background-timer-throttling','--disable-renderer-backgrounding',
                          '--disable-backgrounding-occluded-windows','--enable-gpu-rasterization'],
                          chromium_sandbox=not args.no_sandbox)
            if args.chromium:
                launch['executable_path']=str(Path(args.chromium).expanduser().resolve())
            browser=pw.chromium.launch(**launch)
            try:
                context=browser.new_context(viewport={'width':args.width,'height':args.height},device_scale_factor=1)
                page=context.new_page()
                capture=FrameCapture(page,args)
                capture.install()
                if args.mode=='fast':
                    now=datetime.now(timezone.utc)
                    page.clock.install(time=now)
                    page.clock.pause_at(now+timedelta(seconds=2))
                report('loading',True)
                page.goto(url,wait_until='domcontentloaded',timeout=60000)
                if args.settle:
                    if args.mode=='fast':
                        page.clock.run_for(round(args.settle*1000))
                    else:
                        page.wait_for_timeout(args.settle*1000)
                writer=threading.Thread(target=write_frames,name='ffmpeg-writer',daemon=True)
                writer.start()
                start=time.monotonic()
                previous_ms=0
                last_frame=None
                last_captured=None
                for index in range(total):
                    if stop.is_set():
                        raise RuntimeError('; '.join(errors))
                    wait_if_paused(last_captured)
                    tick=time.perf_counter()
                    if args.mode=='fast':
                        ms=round(index*1000/args.fps)
                        if ms>previous_ms:
                            page.clock.run_for(ms-previous_ms)
                        previous_ms=ms
                        profile['clock']+=time.perf_counter()-tick
                        tick=time.perf_counter()
                        frame=capture.capture()
                        profile['capture']+=time.perf_counter()-tick
                    else:
                        delay=start+index/args.fps-time.monotonic()
                        if delay>0:
                            time.sleep(delay)
                        if last_frame is not None and time.monotonic()>=start+(index+1)/args.fps:
                            frame=last_frame
                        else:
                            tick=time.perf_counter()
                            frame=capture.capture()
                            profile['capture']+=time.perf_counter()-tick
                            last_frame=frame
                    last_captured=frame
                    tick=time.perf_counter()
                    update_preview(frame)
                    profile['preview']+=time.perf_counter()-tick
                    tick=time.perf_counter()
                    enqueue(frame)
                    profile['enqueue']+=time.perf_counter()-tick
                    count+=1
                    report('rendering')
                report('finalizing',True)
                enqueue(None)
            finally:
                browser.close()
        if writer:
            writer.join(timeout=120)
            if writer.is_alive():
                raise RuntimeError('FFmpeg timed out while finalizing')
        if errors:
            raise RuntimeError('; '.join(errors))
        if committed!=total or sent!=total:
            raise RuntimeError('Incomplete encoding')
        report('assembling',True)
        join_segments(chunks,final,expected_frames=total)
        report('completed',True)
        print('Performance (ms/frame): '+', '.join(f'{k}={v*1000/max(1,count):.2f}' for k,v in profile.items()),flush=True)
        # Keep the chunks until the final MP4 AND completion report are durable.
        try:
            shutil.rmtree(chunks)
            fsync_dir(output_dir)
        except OSError as exc:
            print(f'Final MP4 is complete; checkpoint cleanup failed: {exc}',flush=True)
        print(f'Completed: {final}',flush=True)
        return final
    except BaseException as exc:
        stop.set()
        child=process
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if writer:
            writer.join(timeout=5)
        report('failed',True,str(exc) or type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    parser.add_argument('--output-dir', default='.')
    parser.add_argument('--progress-file', help=argparse.SUPPRESS)
    parser.add_argument('--preview-file', help=argparse.SUPPRESS)
    parser.add_argument('--pause-file', help=argparse.SUPPRESS)
    parser.add_argument('--supervisor-pid',type=int,help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        render(args)
    except KeyboardInterrupt:
        print('Interrupted; finalized checkpoints have been retained.', flush=True)
        return 130
    except Exception as exc:
        print(f'ERROR: {exc}', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
