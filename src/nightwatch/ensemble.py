"""Score several looks at the same photo together: mirrored copies, or more than one model.

This costs one full run of a model per look, so results made with it are always reported
apart from the normal score of a single model that sees each photo once.
"""
import pathlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

LEVELS = np.linspace(0.5, 0.95, 10)
BORDER = 16  # the normal scoring puts about this many grey pixels around a photo; it helps at the edges


def ious(a, b):
    """Overlap of every box in `a` with every box in `b`, both (x1, y1, x2, y2)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    top, low = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    both = np.clip(low - top, 0, None).prod(2)
    area = [(x[:, 2:] - x[:, :2]).prod(1) for x in (a, b)]
    return both / (area[0][:, None] + area[1][None] - both + 1e-9)


def mirror_boxes(boxes, width):
    """Boxes found in a mirrored photo, moved back to where they are in the real one."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.stack([width - b[:, 2], b[:, 1], width - b[:, 0], b[:, 3]], 1)


def fuse(looks, overlap=0.6, floor=0.005):
    """Merge the (boxes, scores) of several looks at one photo.

    Boxes that overlap are taken as the same person, at most one per look. Their corners are
    averaged, surer boxes counting more. A person missed by some looks keeps a lower score.
    """
    boxes = np.concatenate([np.asarray(b, float).reshape(-1, 4) for b, _ in looks])
    scores = np.concatenate([np.asarray(c, float) for _, c in looks])
    look = np.repeat(np.arange(len(looks)), [len(c) for _, c in looks])
    keep = scores > floor
    boxes, scores, look = boxes[keep], scores[keep], look[keep]
    if not len(boxes):
        return boxes, scores
    near, free, out, sure = ious(boxes, boxes), np.ones(len(boxes), bool), [], []
    for i in np.argsort(-scores, kind="stable"):
        if not free[i]:
            continue
        group = [i]
        for k in range(len(looks)):
            same = np.flatnonzero(free & (look == k) & (near[i] > overlap)) if k != look[i] else []
            if len(same):
                group.append(same[np.argmax(near[i][same])])
        free[group] = False
        out.append(np.average(boxes[group], axis=0, weights=scores[group]))
        sure.append(scores[group].sum() / len(looks))
    return np.array(out), np.array(sure)


def matches(boxes, truth):
    """For each box and overlap level: does it get the credit for a labelled person?

    `boxes` go from surest to least sure. As in the normal scoring, each box may only claim the
    person it overlaps most, and the surest box that claims a person gets the credit.
    """
    ok = np.zeros((len(boxes), len(LEVELS)), bool)
    if not len(boxes) or not len(truth):
        return ok
    m = ious(truth, boxes)
    best, overlap = m.argmax(0), m.max(0)
    for k, level in enumerate(LEVELS):
        claims = np.flatnonzero(overlap >= level)
        ok[claims[np.unique(best[claims], return_index=True)[1]], k] = True
    return ok


def score(found, truth):
    """AP50 and AP50-95, with the same curve and averaging as the normal scoring."""
    from ultralytics.utils.metrics import ap_per_class

    order = [np.argsort(-c, kind="stable") for _, c in found]
    hits = np.concatenate([matches(b[o], t) for (b, _), o, t in zip(found, order, truth, strict=True)])
    sure = np.concatenate([c[o] for (_, c), o in zip(found, order)])
    ap = ap_per_class(hits, sure, np.zeros(len(sure)), np.zeros(sum(map(len, truth))))[5]
    return float(ap[0, 0]), float(ap[0].mean())


def read_labels(image, size):
    """Labelled people of one prepared photo as (x1, y1, x2, y2), scaled to `size`."""
    path = pathlib.Path(image)
    path = path.parents[2] / "labels" / path.parent.name / f"{path.stem}.txt"
    rows = np.array([r.split() for r in path.read_text().splitlines()], float).reshape(-1, 5)[:, 1:]
    return np.concatenate([rows[:, :2] - rows[:, 2:] / 2, rows[:, :2] + rows[:, 2:] / 2], 1) * np.tile(size, 2)


def add_border(photo, width=BORDER):
    """The photo with a plain grey edge, whatever its number of channels."""
    h, w = photo.shape[:2]
    out = np.full((h + 2 * width, w + 2 * width, *photo.shape[2:]), 114, photo.dtype)
    out[width:width + h, width:width + w] = photo
    return out


def look(model, images, size, imgsz, mirror=False, nms=0.7, batch=8, device=0):
    """(boxes, scores) of one model for every photo, in pixels of `size` (width, height)."""
    out = []
    with ThreadPoolExecutor(3) as pool:
        for i in range(0, len(images), batch):
            photos = list(pool.map(lambda f: cv2.imread(str(f), cv2.IMREAD_UNCHANGED), images[i:i + batch]))
            # one photo pixel in units of `size`; larger photos are shrunk by the model itself
            k, edge = size[0] / photos[0].shape[1], round(BORDER * max(photos[0].shape[:2]) / imgsz)
            limit = np.tile(photos[0].shape[1::-1], 2)
            photos = [add_border(p[:, ::-1] if mirror else p, edge) for p in photos]
            for r in model.predict(photos, imgsz=imgsz + 2 * BORDER, conf=0.001, iou=nms, max_det=300,
                                   classes=[0], device=device, verbose=False):
                b = np.clip(r.boxes.xyxy.cpu().numpy() - edge, 0, limit) * k
                out.append((mirror_boxes(b, size[0]) if mirror else b, r.boxes.conf.cpu().numpy()))
    return out


def ensemble(weights, folders, split="test", mirror=False, nms=0.7, overlap=0.6, device=0):
    """Score every model alone, then with its mirrored look, then all models together.

    `folders` holds one prepared dataset per model: the same photos, at the size that model uses.
    """
    from ultralytics import YOLO

    from .detector import trained_size

    if len(weights) != len(folders):
        raise ValueError("give one dataset folder per model")
    images = [sorted((pathlib.Path(f) / "images" / split).iterdir()) for f in folders]
    if any([p.stem for p in i] != [p.stem for p in images[0]] for i in images):
        raise ValueError("the datasets hold different photos")
    size = np.array(cv2.imread(str(images[0][0])).shape[1::-1])
    truth = [read_labels(p, size) for p in images[0]]
    plain, mirrored = [], []
    for w, files in zip(weights, images):
        model = YOLO(w)
        for flip, found in ((False, plain), (True, mirrored))[:1 + mirror]:
            found.append(look(model, files, size, trained_size(model), flip, nms, device=device))

    def together(*looks):
        ap50, ap = score([fuse(x, overlap) for x in zip(*looks)] if len(looks) > 1 else looks[0], truth)
        return {"looks": len(looks), "AP50": round(ap50, 4), "AP50-95": round(ap, 4)}

    result = {"split": split, "photos": len(truth), "nms": nms, "overlap": overlap,
              "alone": {str(w): together(p) for w, p in zip(weights, plain)}}
    if mirror:
        result["mirrored"] = {str(w): together(p, m) for w, p, m in zip(weights, plain, mirrored)}
    if len(weights) > 1:
        result["combined"] = together(*plain)
        if mirror:
            result["combined_mirrored"] = together(*plain, *mirrored)
    return result
