"""Draw boxes, trails and labels on a frame."""
import cv2
import numpy as np

from .motion import RUNNING, WALKING

STATE_COLOURS = {WALKING: (120, 220, 90), RUNNING: (60, 130, 255)}
STILL_COLOUR = (235, 190, 80)


def draw(frame, boxes, tracks, order, trail_seconds=3.0):
    """Return a copy of the frame with every tracked person drawn on it."""
    out = frame.copy()
    scale = max(out.shape[0] / 1080, 0.5)
    line = max(1, round(2 * scale))
    for i, box in zip(order, boxes):
        tr = tracks[int(i)]
        colour = STATE_COLOURS.get(tr.state, STILL_COLOUR)
        pts = [p for p, t in zip(tr.feet, tr.times) if t >= tr.times[-1] - trail_seconds]
        if len(pts) > 1:
            cv2.polylines(out, [np.int32(pts)], False, colour, line, cv2.LINE_AA)
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, line, cv2.LINE_AA)
        text = f"{tr.id} {tr.state}"
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, line)
        top = max(y1 - h - base - 4, 0)
        cv2.rectangle(out, (x1, top), (x1 + w + 8, top + h + base + 4), colour, -1)
        cv2.putText(out, text, (x1 + 4, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale,
                    (20, 20, 20), line, cv2.LINE_AA)
    return out
