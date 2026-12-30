"""Give the detector a fourth channel that shows what moved.

A person in deep shadow can be nearly invisible in one photo, but a fixed camera
also knows what the empty scene looks like. The extra channel is the difference
between this frame and the median of the last few. Only past frames are used, so
the same code works on a live camera.
"""
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics.data.augment import Compose, RandomHSV
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer

# value of the fourth channel where nothing moved
EMPTY = {"plain": 0, "signed": 128}


def median_of(frames: list[np.ndarray]) -> np.ndarray:
    """Pixel-wise (upper) median. Swapping whole images is far faster than np.median."""
    a = list(frames)
    for lo in range(len(a) // 2 + 1):  # after each pass, a[lo] is the next smallest
        for j in range(lo + 1, len(a)):
            a[lo], a[j] = cv2.min(a[lo], a[j]), cv2.max(a[lo], a[j])
    return a[len(a) // 2]


def _without_glow(diff: np.ndarray, spread: float) -> np.ndarray:
    """Remove wide, smooth changes. Headlights light up a whole road; people have edges."""
    small = cv2.resize(diff, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    return diff - cv2.resize(cv2.GaussianBlur(small, (0, 0), spread), diff.shape[::-1])


def _typical(diff: np.ndarray) -> float:
    return float(np.median(np.abs(diff[::4, ::4])))


def camera_shift(before: np.ndarray, now: np.ndarray) -> tuple[float, float, float]:
    """How far the picture moved (x, y in pixels) and how sure we are (0 to 1)."""
    edges = []
    for im in (before, now):
        im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        edges.append(np.clip(im - cv2.GaussianBlur(im, (0, 0), 6), -1, 1))
    window = cv2.createHanningWindow(edges[0].shape[::-1], cv2.CV_32F)
    (x, y), sure = cv2.phaseCorrelate(edges[0] * window, edges[1] * window)
    return 2 * x, 2 * y, sure


class MotionMap:
    """Turn a sequence of frames from a fixed camera into motion maps.

    "plain" is the absolute change. "signed" keeps lighter and darker apart, ignores
    headlight glow, and lines up the past frames when the camera shakes a little.
    """

    def __init__(self, history=7, every=0.0, style="plain"):
        self.past, self.every, self.kept_at = deque(maxlen=history), every, None
        self.style, self.empty = style, EMPTY[style]

    def _line_up(self, log, spread):
        x, y, sure = camera_shift(self.past[-1], log)
        if sure < 0.05 or not 0.7 < np.hypot(x, y) < 80:
            return
        move = np.float32([[1, 0, x], [0, 1, y]])
        moved = [cv2.warpAffine(p, move, log.shape[::-1], borderMode=cv2.BORDER_REPLICATE) for p in self.past]
        if _typical(_without_glow(log - moved[-1], spread)) < _typical(_without_glow(log - self.past[-1], spread)):
            self.past = deque(moved, maxlen=self.past.maxlen)

    def __call__(self, frame: np.ndarray, time: float = 0.0) -> np.ndarray:
        """Compare with the past. `every` is the least number of seconds between kept frames."""
        size = max(1.0, max(frame.shape[:2]) / 640)  # filters were tuned at 640 px, so grow them with the image
        grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), size)
        # in log space a change counts the same in shadow as under a street light
        log = np.log2(grey + 8)
        out = np.full(grey.shape, self.empty, np.uint8)
        if self.past and self.past[-1].shape != log.shape:
            self.past.clear()
        if self.past:
            if self.style == "signed":
                self._line_up(log, 2 * size)
                diff, limit = _without_glow(log - median_of(self.past), 2 * size), 0.3
            else:
                diff, limit = np.abs(log - median_of(self.past)), 0.35
            if _typical(diff) > limit:  # the whole picture changed: the camera moved
                self.past.clear()
            elif self.style == "signed":
                out = np.clip(np.rint(128 + diff * 120), 0, 255).astype(np.uint8)
            else:
                out = np.clip(diff * 160, 0, 255).astype(np.uint8)
        if not self.past or time - self.kept_at >= self.every:
            self.past.append(log)
            self.kept_at = time
        return out


def stack(frame: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Red, green, blue, motion: the order the pretrained filters expect."""
    return np.dstack([frame[..., ::-1], motion])


class PhotoHSV(RandomHSV):
    """Brightness and colour changes for the photo channels only.

    The standard version skips images that do not have exactly three channels.
    """

    def apply_image(self, labels, params=None):
        img = labels["img"]
        if img.shape[-1] < 4:
            return super().apply_image(labels, params)
        photo = super().apply_image({"img": np.ascontiguousarray(img[..., 2::-1])}, params)["img"]
        labels["img"] = np.dstack([photo[..., ::-1], img[..., 3:]])
        return labels


def _swap(transforms):
    for i, t in enumerate(transforms.transforms):
        if type(t) is RandomHSV:
            transforms.transforms[i] = PhotoHSV(t.hgain, t.sgain, t.vgain)
        elif isinstance(t, Compose):
            _swap(t)
    return transforms


class MotionDataset(YOLODataset):
    def build_transforms(self, hyp=None):
        return _swap(super().build_transforms(hyp))


class MotionTrainer(DetectionTrainer):
    def set_model_attributes(self):
        super().set_model_attributes()
        self.model.motion = self.data.get("motion", "plain")  # saved with the weights

    def build_dataset(self, img_path, mode="train", batch=None):
        data = super().build_dataset(img_path, mode, batch)
        data.__class__ = MotionDataset
        if data.augment:
            data.transforms = _swap(data.transforms)
        return data

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        first = model.model[0].conv
        source = getattr(weights, "model", [None])[0]
        if first.in_channels == 4 and source is not None and source.conv.in_channels == 3:
            with torch.no_grad():
                first.weight[:, 3] = 0  # start as the plain photo model and learn motion from there
        return model
