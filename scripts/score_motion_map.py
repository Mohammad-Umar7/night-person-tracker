"""Score motion map styles without training: do people stand out from the background?

Prints the chance that a random pixel inside a person box is stronger than a random
pixel outside (0.5 = useless, 1.0 = perfect). Uses training scenes only, so the test
streets play no part in design choices.

    python scripts/score_motion_map.py --data data/night640
"""
import argparse
import pathlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from nightwatch.dataset import scene_of
from nightwatch.motion_input import MotionMap


def separation(strength, inside):
    """Area under the ROC curve for person pixels against background pixels."""
    a = np.bincount(strength[inside], minlength=256) / inside.sum()
    b = np.bincount(strength[~inside], minlength=256) / (~inside).sum()
    return float((a * (np.cumsum(b) - b / 2)).sum())


def score(job):
    style, files = job
    cv2.setNumThreads(1)
    motion, scores, blank = MotionMap(style=style), [], 0
    for n, f in enumerate(files):
        im = cv2.imread(str(f))
        out = np.abs(motion(im).astype(int) - motion.empty)
        inside = np.zeros(out.shape, bool)
        label = f.parents[2] / "labels" / f.parent.name / f"{f.stem}.txt"
        for line in label.read_text().splitlines():
            x, y, w, h = (float(v) for v in line.split()[1:])
            inside[round((y - h / 2) * out.shape[0]):round((y + h / 2) * out.shape[0]),
                   round((x - w / 2) * out.shape[1]):round((x + w / 2) * out.shape[1])] = True
        if n and inside.any():
            scores.append(separation(out, inside))
            blank += out.max() == 0
    return np.mean(scores), blank / len(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data/night640"))
    p.add_argument("--frames", type=int, default=50, help="photos per scene")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    scenes = {}
    for f in sorted((a.data / "images/train").glob("*.jpg")):
        scenes.setdefault(scene_of(f.stem), []).append(f)
    parts = [v[len(v) // 3:][:a.frames] for v in scenes.values()]
    with ProcessPoolExecutor(a.workers) as pool:
        for style in ("plain", "signed"):
            r = np.array(list(pool.map(score, [(style, v) for v in parts])))
            print(f"{style:7s} separation {r[:, 0].mean():.3f}   blank maps {r[:, 1].mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
