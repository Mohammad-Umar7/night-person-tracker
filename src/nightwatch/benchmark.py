"""Track a labelled MOT17 sequence at a chosen light level and score the result."""
import time

import cv2
import numpy as np

from .lowlight import TemporalDenoiser, brighten, simulate_dark
from .mot import read_sequence, score
from .pipeline import TRACKER, person_class


def benchmark(folder, weights, light=None, enhance=False, imgsz=960, frames=None, device=0):
    from ultralytics import YOLO

    images, truth, fps = read_sequence(folder)
    images = images[:frames]
    model, denoise, rng = YOLO(weights), TemporalDenoiser(), np.random.default_rng(0)
    cls, pred, spent = person_class(model.names), {}, 0.0
    for n, path in enumerate(images, start=1):
        frame = cv2.imread(str(path))
        if light:
            frame = simulate_dark(frame, light, rng)
        t = time.perf_counter()
        if enhance:
            frame = brighten(denoise(frame))
        r = model.track(frame, persist=True, tracker=str(TRACKER), classes=[cls], conf=0.08,
                        imgsz=imgsz, device=device, verbose=False)[0]
        spent += time.perf_counter() - t
        if r.boxes.id is not None:
            pred[n] = list(zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist()))
    truth = {f: v for f, v in truth.items() if f <= len(images)}
    return {"weights": str(weights), "light": light or "original", "enhance": enhance,
            "frames": len(images), "seconds_of_video": round(len(images) / fps, 1),
            "fps": round(len(images) / spent, 1), **score(truth, pred)}
