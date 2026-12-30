"""Recognise what a person is doing from about a second of video.

Box speed cannot separate running towards the camera from standing still, so this looks
at the person. A fixed square around them is cut out of each frame (fixed, so that their
movement inside it stays visible) and a small video network, pretrained on Kinetics,
names the action.
"""
import json
import pathlib

import cv2
import numpy as np
import torch

from .lowlight import brighten

ACTIONS = ("Walk", "Run", "Sit", "Stand")
# in ARID, Sit and Stand are the act of sitting down and getting up, not staying that way
SHOWN = {"Walk": "walking", "Run": "running", "Sit": "sitting down", "Stand": "standing up"}
FRAMES, RATE, STORE, SIZE = 16, 15.0, 128, 112
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


def window(boxes, shape, pad=0.15):
    """Square (x, y, side) that holds one person in all the given boxes."""
    b = np.asarray(boxes, float)
    x1, y1 = np.percentile(b[:, :2], 10, axis=0)
    x2, y2 = np.percentile(b[:, 2:], 90, axis=0)
    side = max(x2 - x1, y2 - y1, 16) * (1 + 2 * pad)
    return (x1 + x2 - side) / 2, (y1 + y2 - side) / 2, side


def cut(frame, where, size=STORE):
    """Cut the square out of a frame. Parts outside the picture become black."""
    x, y, side = where
    move = np.float32([[size / side, 0, -x * size / side], [0, size / side, -y * size / side]])
    flags = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.warpAffine(frame, move, (size, size), flags=flags)


def pick_frames(count, fps, start=0.0, frames=FRAMES, rate=RATE):
    """Indexes of `frames` pictures at `rate` per second, holding the last one if a clip is short."""
    return np.minimum(np.rint(start + np.arange(frames) * fps / rate).astype(int), count - 1)


def to_tensor(crops):
    """(frames, height, width, BGR) bytes to the layout and scaling the network expects."""
    x = torch.from_numpy(np.ascontiguousarray(crops[..., ::-1])).permute(3, 0, 1, 2).float() / 255
    return (x - MEAN) / STD


def network(pretrained=True):
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    net = r2plus1d_18(weights=R2Plus1D_18_Weights.DEFAULT if pretrained else None)
    net.fc = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(net.fc.in_features, len(ACTIONS)))
    return net


def hold_out(names, every=4):
    """Split clips by recording group, so near-identical clips never sit on both sides."""
    groups = {}
    for n in names:
        action, group, _ = pathlib.Path(n).stem.split("_")
        groups.setdefault(action, set()).add(int(group))
    held = {(a, g) for a, s in groups.items() for g in sorted(s)[1::every]}
    val = [n for n in names if (pathlib.Path(n).stem.split("_")[0], int(pathlib.Path(n).stem.split("_")[1])) in held]
    return [n for n in names if n not in set(val)], val


def store_crops(clips, detector, out, step=5):
    """Find the person in every few frames of each clip and save the cut-out frames."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for path, action in clips:
        cap, frames = cv2.VideoCapture(str(path)), []
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        while (got := cap.read())[0]:
            frames.append(got[1])
        cap.release()
        detector.reset()
        boxes = []
        for n in range(0, len(frames), step):
            found, scores = detector.predict(frames[n], n / fps, conf=0.2)
            if scores:
                boxes.append(found[int(np.argmax(scores))])
        h, w = frames[0].shape[:2]
        where = window(boxes, (h, w)) if boxes else ((w - h) / 2, 0, h)
        np.save(out / f"{path.stem}.npy", np.stack([cut(brighten(f), where) for f in frames]))
        index[path.stem] = {"action": action, "fps": fps, "found": len(boxes)}
    (out / "index.json").write_text(json.dumps(index))
    return index
