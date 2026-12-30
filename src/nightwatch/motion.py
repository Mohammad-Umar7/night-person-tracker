"""Describe how each tracked person moves.

Speeds are in body heights per second. A person far away covers fewer pixels but
is also fewer pixels tall, so this needs no camera calibration. A camera looking
down makes ground movement look shorter, so the walking threshold is well below a
real walking speed. It was set on the labelled tracks of MOT17-04.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

STILL, WALKING, RUNNING = "still", "walking", "running"


@dataclass
class Track:
    id: int
    times: deque = field(default_factory=lambda: deque(maxlen=150))
    feet: deque = field(default_factory=lambda: deque(maxlen=150))
    heights: deque = field(default_factory=lambda: deque(maxlen=150))
    state: str = STILL
    speed: float = 0.0
    pending: str = STILL
    pending_since: float = 0.0


class MotionAnalyzer:
    def __init__(self, window=0.8, walk=0.12, run=1.6, hold=0.4, forget=5.0):
        self.window, self.walk, self.run = window, walk, run
        self.hold, self.forget = hold, forget
        self.tracks: dict[int, Track] = {}

    def update(self, t: float, ids, boxes) -> dict[int, Track]:
        """Add one frame of (x1, y1, x2, y2) boxes and return the visible tracks."""
        seen = {}
        for i, (x1, y1, x2, y2) in zip(ids, boxes):
            tr = self.tracks.setdefault(int(i), Track(int(i), pending_since=t))
            tr.times.append(t)
            tr.feet.append(((x1 + x2) / 2, y2))
            tr.heights.append(max(y2 - y1, 1.0))
            tr.speed = self._speed(tr)
            self._set_state(tr, t)
            seen[tr.id] = tr
        for i in [i for i, tr in self.tracks.items() if t - tr.times[-1] > self.forget]:
            del self.tracks[i]
        return seen

    def _speed(self, tr: Track) -> float:
        times = np.array(tr.times)
        pick = times >= times[-1] - self.window
        if pick.sum() < 3 or np.ptp(times[pick]) < self.window / 3:
            return tr.speed
        feet, sec = np.array(tr.feet)[pick], times[pick] - times[-1]
        # a straight-line fit is far less sensitive to box jitter than end minus start
        vx, vy = (np.polyfit(sec, feet[:, k], 1)[0] for k in (0, 1))
        return float(np.hypot(vx, vy) / np.median(np.array(tr.heights)[pick]))

    def _set_state(self, tr: Track, t: float) -> None:
        now = RUNNING if tr.speed >= self.run else WALKING if tr.speed >= self.walk else STILL
        if now != tr.pending:
            tr.pending, tr.pending_since = now, t
        if now != tr.state and t - tr.pending_since >= self.hold:
            tr.state = now  # only switch once the new state has lasted a moment
