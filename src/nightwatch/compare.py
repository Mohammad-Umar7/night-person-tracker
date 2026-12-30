"""Show two detectors side by side on the same dark footage."""
import pathlib

import cv2
import numpy as np

from .detector import Detector
from .lowlight import brightness
from .pipeline import Writer

GREEN, WHITE, PANEL = (90, 220, 120), (240, 240, 240), (960, 768)


def frames_of(source, limit, match):
    path = pathlib.Path(source)
    if path.is_dir():
        for f in sorted(path.glob(match))[:limit]:
            yield cv2.imread(str(f))
        return
    cap, n = cv2.VideoCapture(str(path)), 0
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    while n < limit:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        yield frame
    cap.release()


def fit(frame, size):
    """Resize with black borders so that people are not stretched."""
    k = min(size[0] / frame.shape[1], size[1] / frame.shape[0])
    small = cv2.resize(frame, (round(frame.shape[1] * k), round(frame.shape[0] * k)),
                       interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size[1], size[0], 3), np.uint8)
    y, x = (size[1] - small.shape[0]) // 2, (size[0] - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def panel(model, frame, title, conf, time):
    boxes, scores = model.predict(frame, time, conf)
    out = frame.copy()
    for box, c in zip(boxes, scores):
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), GREEN, 2, cv2.LINE_AA)
        cv2.putText(out, f"{c:.2f}", (x1 + 2, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 1,
                    cv2.LINE_AA)
    head = np.zeros((56, out.shape[1], 3), np.uint8)
    text = f"{title}: {len(boxes)} found"
    cv2.putText(head, text, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, WHITE, 2, cv2.LINE_AA)
    return np.vstack([head, out]), len(boxes)


def compare(sources, before, after, out, conf=0.4, imgsz=640, fps=4.0, limit=150, match="*.jpg"):
    a, b = Detector(before, imgsz), Detector(after, imgsz)
    out, writer, n, light, found = pathlib.Path(out), None, 0, [], [0, 0]
    out.parent.mkdir(parents=True, exist_ok=True)
    if not pathlib.Path(sources[0]).is_dir():
        fps = cv2.VideoCapture(str(sources[0])).get(cv2.CAP_PROP_FPS) or fps
    for source in sources:
        a.reset(), b.reset()
        step = 1.0 if pathlib.Path(source).is_dir() else 1 / fps  # LLVIP photos are a second apart
        for frame in frames_of(source, limit, match):
            light.append(brightness(frame))
            frame = fit(frame, PANEL)
            left, i = panel(a, frame, "Before training", conf, n * step)
            right, j = panel(b, frame, "After training", conf, n * step)
            found[0], found[1], n = found[0] + i, found[1] + j, n + 1
            row = np.hstack([left, np.zeros((left.shape[0], 8, 3), np.uint8), right])
            writer = writer or Writer(out, (row.shape[1], row.shape[0]), fps)
            writer.write(row)
    if not writer:
        raise ValueError("no frames were read")
    writer.close()
    return {"video": str(out), "frames": n, "mean_brightness": round(float(np.mean(light)), 1),
            "boxes_before": found[0], "boxes_after": found[1]}
