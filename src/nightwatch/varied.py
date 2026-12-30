"""Mix varied photos of people into the night training set.

LLVIP shows people from street cameras only. A model trained on nothing else gets
better there but forgets what people look like up close or indoors. COCO photos
cover those views; most of them are darkened so they still teach night vision.
"""
import json
import pathlib
import random
import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .lowlight import simulate_dark
from .motion_input import EMPTY, stack


def pick(annotations, order, count):
    """First `count` photos in `order` with clearly labelled people.

    Returns {file name: [(cx, cy, w, h), ...]} with relative boxes. Photos with a
    "crowd" label are skipped, because people in them have no box of their own.
    """
    data = json.loads(pathlib.Path(annotations).read_text())
    person = next(c["id"] for c in data["categories"] if c["name"] == "person")
    size = {i["id"]: (i["file_name"], i["width"], i["height"]) for i in data["images"]}
    boxes, crowd = {}, set()
    for a in data["annotations"]:
        if a["category_id"] != person:
            continue
        name, w, h = size[a["image_id"]]
        if a["iscrowd"]:
            crowd.add(name)
            continue
        x, y, bw, bh = a["bbox"]
        if bw >= 2 and bh >= 2:
            boxes.setdefault(name, []).append(((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
    chosen = {}
    for name in order:
        b = boxes.get(name)
        if b and name not in crowd and max(v[3] for v in b) >= 0.1:
            chosen[name] = b
            if len(chosen) == count:
                break
    return chosen


def light_for(name):
    """Pick a light level per photo, always the same one for the same file."""
    rng = random.Random(zlib.crc32(name.encode()))
    kind = rng.random()
    if kind < 0.65:
        return rng.uniform(8, 45)  # as dark as the darkest LLVIP streets
    return rng.uniform(45, 90) if kind < 0.85 else None


def _convert(job):
    src, out, boxes, motion, max_side = job
    cv2.setNumThreads(1)
    im = cv2.imread(str(src))
    k = min(max_side / max(im.shape[:2]), 1.0)
    im = cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)), interpolation=cv2.INTER_AREA)
    light = light_for(src.name)
    if light is not None:
        im = simulate_dark(im, light, np.random.default_rng(zlib.crc32(src.name.encode())))
    if motion:  # a single photo has no past, so its motion map is empty
        empty = np.full(im.shape[:2], EMPTY[motion], np.uint8)
        cv2.imwrite(str(out / "images" / f"{src.stem}.png"), stack(im, empty), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    else:
        cv2.imwrite(str(out / "images" / f"{src.stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (out / "labels" / f"{src.stem}.txt").write_text(
        "".join(f"0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for a, b, c, d in boxes))


def build_mix(photos, chosen, night, out, holdout=800, max_side=640, workers=6):
    """Write darkened photos and a dataset file that trains on them plus the night set."""
    photos, night, out = pathlib.Path(photos), pathlib.Path(night).resolve(), pathlib.Path(out).resolve()
    settings = (night / "data.yaml").read_text()
    motion = None
    if "channels: 4" in settings:
        motion = "signed" if "motion: signed" in settings else "plain"
    names = sorted(n for n in chosen if (photos / n).exists())
    if len(names) <= holdout:
        raise ValueError("not enough photos")
    parts = {"val": names[:holdout], "train": names[holdout:]}
    for part, files in parts.items():
        for sub in ("images", "labels"):
            (out / part / sub).mkdir(parents=True, exist_ok=True)
        jobs = [(photos / n, out / part, chosen[n], motion, max_side) for n in files]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_convert, jobs, chunksize=32))
    tail = "names:\n  0: person\n" + (f"channels: 4\nmotion: {motion}\n" if motion else "")
    n, o = night.as_posix(), out.as_posix()
    (out / "data.yaml").write_text(
        f"train:\n  - {n}/images/train\n  - {o}/train/images\nval: {n}/images/val\ntest: {n}/images/test\n{tail}")
    (out / "varied_val.yaml").write_text(
        f"train: {o}/train/images\nval: {o}/val/images\ntest: {o}/val/images\n{tail}")
    return {k: len(v) for k, v in parts.items()} | {"channels": 4 if motion else 3}
