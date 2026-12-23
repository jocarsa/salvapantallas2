"""Conservative admission-only throughput controller, using actual frame deltas."""
from collections import deque


class ThroughputController:
    def __init__(self, min_window=6, hold_seconds=90):
        self.min_window=min_window
        self.hold_seconds=hold_seconds
        self.previous=None
        self.samples=deque(maxlen=12)
        self.trial=None
        self.hold_until=0
        self.ceiling=None
        self.configured=None

    def observe(self, now, rows, active_count, configured, ready):
        if self.configured != configured or not ready or not active_count:
            self.samples.clear()
            self.previous=None
            self.trial=None
            self.ceiling=None
            self.hold_until=0
        self.configured=configured
        if self.trial and now-self.trial[2]>max(30,self.min_window*5):
            self.trial=None
        if self.ceiling is not None and now>=self.hold_until:
            self.ceiling=None
            self.trial=None
            self.samples.clear()
        # A pause, initialization, completion or changed cohort invalidates comparison.
        valid=[r for r in rows if r['stage']=='rendering' and not r['pause_requested'] and not r['delete_requested']]
        ids=frozenset(r['id'] for r in valid)
        if not ready or not ids or len(ids)!=active_count:
            self.previous=None
            self.samples.clear()
            if self.trial and (not self.trial[0].issubset({r['id'] for r in rows}) or any(r['pause_requested'] or r['delete_requested'] or r['stage'] in ('finalizing','assembling','paused','pausing') for r in rows)):
                self.trial=None
            return None
        values={r['id']:r['frames']*r['width']*r['height']/(1920*1080) for r in valid}
        if self.previous is not None:
            t, old=self.previous
            if old.keys()==values.keys() and now>t and all(values[k]>=old[k] for k in values):
                dt=now-t
                rate=sum(values[k]-old[k] for k in values)/dt
                self.samples.append((dt,rate))
            else:
                self.samples.clear()
        self.previous=(now,values)
        duration=sum(dt for dt,_ in self.samples)
        avg=sum(dt*rate for dt,rate in self.samples)/duration if duration else None
        if self.trial:
            base_ids,baseline,launched_at=self.trial
            if not base_ids.issubset(ids) or len(ids)!=len(base_ids)+1:
                self.trial=None
            elif duration>=self.min_window and avg is not None:
                # Meaningful sustained regression only. Never kill running jobs.
                if avg<baseline*.88:
                    self.ceiling=max(1,len(base_ids))
                    self.hold_until=now+self.hold_seconds
                self.trial=None
        return avg

    def admission_limit(self, configured):
        return min(configured,self.ceiling) if self.ceiling is not None else configured

    def waiting_for_trial(self):
        return self.trial is not None

    def launched(self, now):
        # Record a stable baseline before adding a single job.
        duration=sum(dt for dt,_ in self.samples)
        if not self.trial and self.previous and duration>=self.min_window:
            avg=sum(dt*rate for dt,rate in self.samples)/duration
            if avg>0:
                self.trial=(frozenset(self.previous[1]),avg,now)
        self.samples.clear()
        self.previous=None
