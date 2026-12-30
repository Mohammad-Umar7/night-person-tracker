"""Run detection, tracking and motion analysis over a video."""
import json
import pathlib
import shutil
import subprocess
import time

import cv2

from .lowlight import TemporalDenoiser, brighten
from .motion import MotionAnalyzer
from .render import draw

TRACKER = pathlib.Path(__file__).resolve().parents[2] / "configs" / "tracker.yaml"


def person_class(names: dict[int, str]) -> int:
    """Class index of "person" in both COCO models and our one-class model."""
    for k, v in names.items():
        if v == "person":
            return k
    raise ValueError("this model cannot detect people")


class Writer:
    """Write H.264 through ffmpeg when available so browsers can play the file."""

    def __init__(self, path, size, fps):
        self.proc = self.cv = None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes()) if self.proc else self.cv.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait():
                raise RuntimeError("ffmpeg could not write the video")
        else:
            self.cv.release()


def run(source, weights, out, start=0.0, seconds=None, imgsz=960, enhance=False, device=0):
    """Track people in `source`; save an annotated video and a JSON log of every box."""
    from ultralytics import YOLO

    model, out = YOLO(weights), pathlib.Path(out)
    cls = person_class(model.names)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    out.parent.mkdir(parents=True, exist_ok=True)
    motion, denoise, writer, log, n, t0 = MotionAnalyzer(), TemporalDenoiser(), None, [], 0, time.time()
    while seconds is None or n < seconds * fps:
        ok, frame = cap.read()
        if not ok:
            break
        if enhance:
            frame = brighten(denoise(frame))
        r = model.track(frame, persist=True, tracker=str(TRACKER), classes=[cls], conf=0.08,
                        imgsz=imgsz, device=device, verbose=False)[0]
        ids = [] if r.boxes.id is None else r.boxes.id.int().tolist()
        boxes = r.boxes.xyxy.tolist() if ids else []
        tracks = motion.update(n / fps, ids, boxes)
        for i, b, c in zip(ids, boxes, r.boxes.conf.tolist() if ids else []):
            log.append({"frame": n, "id": i, "box": [round(v, 1) for v in b], "conf": round(c, 3),
                        "state": tracks[i].state, "speed": round(tracks[i].speed, 2)})
        writer = writer or Writer(out, (frame.shape[1], frame.shape[0]), fps)
        writer.write(draw(frame, boxes, tracks, ids))
        n += 1
    cap.release()
    if not writer:
        raise ValueError("no frames were read")
    writer.close()
    summary = {"frames": n, "video_fps": round(fps, 2), "processing_fps": round(n / (time.time() - t0), 1),
               "ids": len({d["id"] for d in log}), "boxes": len(log)}
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "detections": log}))
    return summary
