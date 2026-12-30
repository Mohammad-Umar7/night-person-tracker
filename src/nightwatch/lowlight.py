"""Clean up dark frames. Works best when the camera does not move."""
import cv2
import numpy as np


def brightness(frame: np.ndarray) -> float:
    """Mean luma from 0 (black) to 255 (white)."""
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def brighten(frame: np.ndarray, target: float = 90.0, max_gamma: float = 2.5) -> np.ndarray:
    """Lift dark frames with a gamma curve. Bright frames are returned unchanged."""
    mean = brightness(frame)
    if mean >= target or mean <= 0:
        return frame
    gamma = min(np.log(mean / 255) / np.log(target / 255), max_gamma)
    lut = (np.linspace(0, 1, 256) ** (1 / gamma) * 255).round().astype(np.uint8)
    return cv2.LUT(frame, lut)


class TemporalDenoiser:
    """Average the still parts of the scene over time and leave moving parts sharp.

    Sensor noise changes every frame while a fixed scene does not, so averaging
    removes noise. Pixels that changed clearly are taken from the new frame, which
    stops moving people from leaving ghosts behind.
    """

    def __init__(self, strength: float = 0.8, motion_threshold: float = 14.0):
        self.strength, self.threshold, self.mean = strength, motion_threshold, None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        f = frame.astype(np.float32)
        if self.mean is None or self.mean.shape != f.shape:
            self.mean = f
            return frame
        # blur the signed difference first: noise cancels out, real movement does not
        diff = np.abs(cv2.GaussianBlur(f - self.mean, (0, 0), 3)).max(axis=2)
        keep = self.strength * np.clip(1 - diff / self.threshold, 0, 1)[..., None]
        self.mean = keep * self.mean + (1 - keep) * f
        return self.mean.round().astype(np.uint8)
