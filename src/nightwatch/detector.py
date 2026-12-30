"""One interface for photo-only and movement-aware models."""
import pathlib

import cv2

from .motion_input import MotionMap, stack

TRACKER = pathlib.Path(__file__).resolve().parents[2] / "configs" / "tracker.yaml"


def trained_size(model) -> int:
    """Picture size a model was trained on. Other sizes make people look too big or too small to it."""
    size = model.overrides.get("imgsz", 640)
    return int(max(size) if isinstance(size, (list, tuple)) else size)


def person_class(names: dict[int, str]) -> int:
    """Class index of "person" in both COCO models and our one-class model."""
    for k, v in names.items():
        if v == "person":
            return k
    raise ValueError("this model cannot detect people")


class Detector:
    """Find people in frames that arrive one at a time.

    A movement-aware model learned from photos one second apart. Video runs at 25-30
    frames per second, so the background keeps one frame per second of `time`.
    """

    def __init__(self, weights, imgsz=None, device=0):
        from ultralytics import YOLO

        self.model, self.device = YOLO(weights), device
        self.imgsz = imgsz or trained_size(self.model)
        self.cls = person_class(self.model.names)
        self.uses_motion = self.model.model.model[0].conv.in_channels == 4
        self.style = getattr(self.model.model, "motion", "plain")
        self.reset()

    def reset(self):
        """Forget the scene and all IDs. Call this between videos."""
        self.motion = MotionMap(every=1.0, style=self.style) if self.uses_motion else None
        for t in getattr(self.model.predictor, "trackers", None) or []:
            t.reset()

    def _input(self, frame, time):
        if not self.uses_motion:
            return frame
        k = min(self.imgsz / max(frame.shape[:2]), 1.0)
        if k < 1:
            size = round(frame.shape[1] * k), round(frame.shape[0] * k)
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        return stack(frame, self.motion(frame, time))

    def _run(self, call, frame, time, **kw):
        x = self._input(frame, time)
        r = call(x, classes=[self.cls], imgsz=self.imgsz, device=self.device, verbose=False, **kw)[0]
        k = frame.shape[1] / x.shape[1]
        ids = [] if r.boxes.id is None else r.boxes.id.int().tolist()
        return ids, (r.boxes.xyxy * k).tolist(), r.boxes.conf.tolist()

    def predict(self, frame, time=0.0, conf=0.25):
        """Return (boxes, confidences)."""
        return self._run(self.model.predict, frame, time, conf=conf)[1:]

    def track(self, frame, time=0.0, conf=0.08):
        """Return (ids, boxes, confidences) of followed people, plus the best confidence seen."""
        ids, boxes, scores = self._run(self.model.track, frame, time, conf=conf, persist=True,
                                       tracker=str(TRACKER))
        best = max(scores, default=0.0)
        return (ids, boxes, scores, best) if ids else ([], [], [], best)
