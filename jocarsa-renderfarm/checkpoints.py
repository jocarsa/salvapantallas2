"""Crash-tolerant media checkpoints; only finalized, fsynced chunks are recoverable."""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_rename(source, target):
    source, target = Path(source), Path(target)
    with source.open('rb') as f:
        os.fsync(f.fileno())
    os.replace(source, target)
    fsync_dir(target.parent)


def atomic_bytes(path, content, durable=False):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as f:
        f.write(content)
        if durable:
            f.flush()
            os.fsync(f.fileno())
    os.replace(temp, path)
    if durable:
        fsync_dir(path.parent)


def closed_segments(folder):
    """Stop at a missing index. Never use an in-progress .part.mp4."""
    paths = sorted(Path(folder).glob('segment_*.mp4'))
    valid = []
    for path in paths:
        match = re.fullmatch(r'segment_(\d{8})\.mp4', path.name)
        if not match:
            continue
        if int(match.group(1)) != len(valid) + 1 or not path.is_file() or path.stat().st_size == 0:
            break
        valid.append(path)
    return valid


def probe(path):
    result = subprocess.run(
        ['ffprobe','-v','error','-select_streams','v:0','-show_entries',
         'stream=codec_name,nb_frames,duration:format=duration','-of','json',str(path)],
        capture_output=True, text=True, timeout=30, check=True)
    data = json.loads(result.stdout)
    stream = data['streams'][0]
    return int(stream['nb_frames']) if stream.get('nb_frames','').isdigit() else None, float(data['format']['duration'])


def join_segments(folder, target, expected_frames=None):
    """Stream-copy finalized segments into a new MP4, then atomically commit it."""
    folder, target = Path(folder).resolve(), Path(target).resolve()
    segments = closed_segments(folder)
    if not segments:
        raise ValueError('No finalized video checkpoints')
    # The names are generated internally and relative to the list file.
    fd, list_name = tempfile.mkstemp(prefix='concat_',suffix='.txt',dir=folder)
    temp = target.with_name(target.stem + '.joining.mp4')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            f.writelines(f"file '{p.name}'\n" for p in segments)
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','1',
                        '-i',list_name,'-c','copy','-movflags','+faststart',str(temp)],check=True,timeout=1800)
        frames, duration = probe(temp)
        if duration <= 0 or (expected_frames is not None and frames != expected_frames):
            raise RuntimeError(f'MP4 validation failed: {frames} frames, {duration}s (expected {expected_frames})')
        durable_rename(temp,target)
        return frames, duration
    finally:
        Path(list_name).unlink(missing_ok=True)
        temp.unlink(missing_ok=True)
