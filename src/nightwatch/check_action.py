"""Check the live action labels on a real street where the true path of every person is known.

The labelled paths say who really stands and who really walks. People in between, such as
somebody turning around, are left out. True boxes are used, so this tests only the labels.
"""
from collections import Counter

import cv2
import numpy as np

from .live_action import ActionReader
from .mot import read_sequence
from .motion import MotionAnalyzer

# Body heights per second. The labelled paths of MOT17-04 fall into two groups, one near 0 and one
# from 0.11 to 0.4, because the camera looks down from high up. The gap between them is left out.
STILL_BELOW, WALKING_ABOVE = 0.05, 0.15


def true_speeds(truth, fps, span=1.0):
    """{(frame, id): speed}, from a straight line through the second that ends at that frame."""
    paths, out = {}, {}
    for f in sorted(truth):
        for i, _, (x1, y1, x2, y2) in truth[f]:
            paths.setdefault(i, []).append((f, (x1 + x2) / 2, y2, y2 - y1))
    for i, rows in paths.items():
        p = np.array(rows, float)
        for k in range(len(p)):
            part = p[max(k - round(span * fps), 0):k + 1]
            if part[-1, 0] - part[0, 0] < 0.9 * span * fps:
                continue
            t = (part[:, 0] - part[-1, 0]) / fps
            v = [np.polyfit(t, part[:, c], 1)[0] for c in (1, 2)]
            out[int(p[k, 0]), i] = float(np.hypot(*v) / np.median(part[:, 3]))
    return out


def tally(speeds, labels):
    """Count labels for people who truly stand still and truly walk."""
    table = {"still": Counter(), "walking": Counter()}
    for key, label in labels.items():
        speed = speeds.get(key)
        if speed is not None and (speed < STILL_BELOW or speed > WALKING_ABOVE):
            table["still" if speed < STILL_BELOW else "walking"][label] += 1
    return {k: {"right": round(c[k] / max(sum(c.values()), 1), 4), "labels": dict(c.most_common())}
            for k, c in table.items()}


def check(folder, action, frames=None, min_height=80, device="cuda", every=5):
    """Compare the action network and the older speed rule on one labelled MOT17 sequence."""
    images, truth, fps = read_sequence(folder)
    images = images[:frames]
    truth = {f: v for f, v in truth.items() if f <= len(images)}
    reader, rule, by_net, by_speed = ActionReader(action, device), MotionAnalyzer(), {}, {}
    for n, path in enumerate(images, start=1):
        people = [(i, b) for i, _, b in truth.get(n, []) if b[3] - b[1] >= min_height]
        ids, boxes = [i for i, _ in people], [b for _, b in people]
        named, moved = reader.update(n / fps, cv2.imread(str(path)), ids, boxes), rule.update(n / fps, ids, boxes)
        if n % every == 0:
            by_net |= {(n, i): v for i, v in named.items()}
            by_speed |= {(n, i): moved[i].state for i in ids if i in named}
    speeds = true_speeds(truth, fps)
    return {"sequence": str(folder), "frames": len(images), "action_network": tally(speeds, by_net),
            "speed_rule": tally(speeds, by_speed)}
