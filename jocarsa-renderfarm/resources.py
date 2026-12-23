"""Global hardware sampling and adaptive launch policy."""
import csv
import shutil
import subprocess
import time
from collections import deque

import psutil


def percent(value):
    try:
        v=float(value.strip())
        return min(100,max(0,v))
    except (ValueError,AttributeError):
        return None


def nvidia_sample():
    if not shutil.which('nvidia-smi'):
        return []
    try:
        try:
            raw=subprocess.check_output(
                ['nvidia-smi','--query-gpu=index,name,utilization.gpu,utilization.encoder,memory.used,memory.total',
                 '--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=2)
            encoder_reported=True
        except subprocess.CalledProcessError:
            # Older drivers may not support the encoder query. Keep other GPU readings.
            raw=subprocess.check_output(
                ['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total',
                 '--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=2)
            encoder_reported=False
        result=[]
        for row in csv.reader(raw.splitlines(),skipinitialspace=True):
            if not encoder_reported and len(row)==5:
                row.insert(3,'N/A')
            if len(row)!=6:
                continue
            index,name,gpu,nvenc,used,total=row
            try:
                used,total=float(used),float(total)
            except ValueError:
                used=total=None
            result.append(dict(index=index,name=name,gpu=percent(gpu),nvenc=percent(nvenc),
                               vram=100*used/total if used is not None and total else None,
                               vram_used_mb=used,vram_total_mb=total))
        return result
    except (OSError,subprocess.SubprocessError):
        return []


def max_known(values):
    return max((v for v in values if v is not None),default=None)


class Sampler:
    def __init__(self):
        self.cpu=deque(maxlen=3)
        psutil.cpu_percent(interval=None)

    def sample(self):
        raw=psutil.cpu_percent(interval=None)
        self.cpu.append(raw)
        mem=psutil.virtual_memory()
        gpu=nvidia_sample()
        return dict(timestamp=time.time(),cpu=round(raw,1),cpu_avg=round(sum(self.cpu)/len(self.cpu),1),
                    ram=round(mem.percent,1),ram_available_mb=round(mem.available/1048576),
                    ram_total_mb=round(mem.total/1048576),
                    gpu=max_known(g['gpu'] for g in gpu),nvenc=max_known(g['nvenc'] for g in gpu),
                    vram=max_known(g['vram'] for g in gpu),gpus=gpu)


def launch_reason(sample, active, config, paused=False, cooldown_left=0):
    """Return a human-readable gate; None means admission is allowed."""
    if paused:
        return 'Scheduling paused'
    if active>=config['max_parallel']:
        return 'Parallel job limit reached'
    if sample['ram_available_mb']<config['min_ram_mb'] or sample['ram']>=config['ram_target']:
        return 'Waiting for RAM headroom'
    if active and sample['cpu_avg']>=config['cpu_target']:
        return 'CPU near target'
    # GPU utilization and NVENC may not be reported; unknown is not a zero.
    if active:
        if sample.get('gpu') is not None and sample['gpu']>=config['gpu_target']:
            return 'GPU near target'
        if sample.get('nvenc') is not None and sample['nvenc']>=config['nvenc_target']:
            return 'NVENC near target'
        if sample.get('vram') is not None and sample['vram']>=config['vram_target']:
            return 'GPU memory near target'
        if cooldown_left>0:
            return f'Stabilizing new job ({cooldown_left:.0f}s)'
    return None
