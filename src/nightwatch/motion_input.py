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


def median_of(frames: list[np.ndarray]) -> np.ndarray:
    """Pixel-wise (upper) median. Swapping whole images is far faster than np.median."""
    a = list(frames)
    for lo in range(len(a) // 2 + 1):  # after each pass, a[lo] is the next smallest
        for j in range(lo + 1, len(a)):
            a[lo], a[j] = cv2.min(a[lo], a[j]), cv2.max(a[lo], a[j])
    return a[len(a) // 2]


class MotionMap:
    """Turn a sequence of frames from a fixed camera into motion maps."""

    def __init__(self, history=7, gain=160.0, cut=0.35, every=0.0):
        self.past, self.gain, self.cut = deque(maxlen=history), gain, cut
        self.every, self.kept_at = every, None

    def __call__(self, frame: np.ndarray, time: float = 0.0) -> np.ndarray:
        """Compare with the past. `every` is the least number of seconds between kept frames."""
        grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
        # in log space a change counts the same in shadow as under a street light
        log = np.log2(grey + 8)
        out = np.zeros(grey.shape, np.uint8)
        if self.past and self.past[-1].shape == log.shape:
            diff = cv2.absdiff(log, median_of(self.past))
            if np.median(diff[::4, ::4]) > self.cut:  # the whole picture changed: the camera moved
                self.past.clear()
            else:
                out = np.clip(diff * self.gain, 0, 255).astype(np.uint8)
        else:
            self.past.clear()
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
        if img.shape[-1] != 4:
            return super().apply_image(labels, params)
        photo = super().apply_image({"img": np.ascontiguousarray(img[..., 2::-1])}, params)["img"]
        labels["img"] = np.dstack([photo[..., ::-1], img[..., 3]])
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
