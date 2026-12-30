"""Turn LLVIP (Pascal VOC XML) into the folder layout YOLO trains on."""
import os
import pathlib
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2

# Whole scenes are held out, never single frames: neighbouring frames look almost
# the same, so mixing one scene across splits would inflate the scores.
VAL_SCENES = {"05", "12", "18"}


def scene_of(stem: str) -> str:
    """LLVIP names files SSFFFF: two digits of scene, four of frame."""
    return stem[:2]


def voc_to_yolo(xml_text: str) -> list[tuple[float, float, float, float]]:
    """Return person boxes as (cx, cy, w, h), all relative to the image size."""
    root = ET.fromstring(xml_text)
    w, h = float(root.findtext("size/width")), float(root.findtext("size/height"))
    if w <= 0 or h <= 0:
        raise ValueError("annotation has no image size")
    boxes = []
    for obj in root.iter("object"):
        if obj.findtext("name", "").strip().lower() != "person":
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append(((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return boxes


def _motion_scene(job) -> None:
    """Save one scene, in order, as four-channel images: photo plus motion."""
    from .motion_input import MotionMap, stack

    images, max_side, style = job
    cv2.setNumThreads(1)
    motion = MotionMap(style=style)
    for src, dst in images:
        im = cv2.imread(str(src))
        k = min(max_side / max(im.shape[:2]), 1.0)
        im = cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst.with_suffix(".png")), stack(im, motion(im)), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def split_of(source: str, stem: str) -> str:
    if source == "test":
        return "test"
    return "val" if scene_of(stem) in VAL_SCENES else "train"


def _place(src: pathlib.Path, dst: pathlib.Path, max_side: int | None) -> None:
    """Hard-link the image, or save a copy no larger than `max_side`."""
    if max_side:
        im = cv2.imread(str(src))
        if im is None:
            raise ValueError(f"cannot read {src}")
        k = max_side / max(im.shape[:2])
        if k < 1:
            size = round(im.shape[1] * k), round(im.shape[0] * k)
            cv2.imwrite(str(dst), cv2.resize(im, size, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            return
    if dst.exists():
        return
    try:
        os.link(src, dst)  # no extra disk space
    except OSError:
        dst.write_bytes(src.read_bytes())


def build(llvip: pathlib.Path, out: pathlib.Path, max_side: int | None = None,
          motion: str | None = None) -> dict[str, dict[str, int]]:
    """Create images/ and labels/ for train, val and test, plus data.yaml.

    `max_side` shrinks train and val images once, up front, which makes loading much
    faster when training at that size anyway. Test images always stay original.
    `motion` adds a fourth channel made from earlier frames of the same scene.
    """
    jobs = []
    stats = {s: {"images": 0, "people": 0, "empty": 0} for s in ("train", "val", "test")}
    for s in stats:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    for source in ("train", "test"):
        for img in sorted((llvip / "visible" / source).glob("*.jpg")):
            xml = llvip / "Annotations" / f"{img.stem}.xml"
            if not xml.exists():
                raise FileNotFoundError(f"no label for {img.name}")
            boxes, s = voc_to_yolo(xml.read_text(encoding="utf-8")), split_of(source, img.stem)
            jobs.append((img, out / "images" / s / img.name, None if s == "test" else max_side))
            text = "".join(f"0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for a, b, c, d in boxes)
            (out / "labels" / s / f"{img.stem}.txt").write_text(text)
            stats[s]["images"] += 1
            stats[s]["people"] += len(boxes)
            stats[s]["empty"] += not boxes
    if motion:
        scenes = {}
        for src, dst, _ in jobs:
            scenes.setdefault((src.parent.name, scene_of(src.stem)), []).append((src, dst))
        work = sorted(((s, max_side or 640, motion) for s in scenes.values()), key=lambda j: -len(j[0]))
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(_motion_scene, work))
    else:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda j: _place(*j), jobs))
    root = out.resolve().as_posix()
    (out / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n"
        + (f"channels: 4\nmotion: {motion}\n" if motion else "")
    )
    return stats


def make_fold(data, scenes, name) -> pathlib.Path:
    """Hold out other scenes instead, without copying images. No scenes means train on all.

    Three validation scenes can miss a problem that only some streets have. This writes
    a dataset file that trains on every other non-test scene and validates on `scenes`.
    """
    data = pathlib.Path(data).resolve()
    images = [f for part in ("train", "val") for f in sorted((data / "images" / part).iterdir())]
    lists = {"train": [f for f in images if scene_of(f.stem) not in scenes],
             # with nothing held out, validation only shows that training runs, not how good it is
             "val": [f for f in images if scene_of(f.stem) in (scenes or VAL_SCENES)]}
    if not lists["train"] or not lists["val"]:
        raise ValueError(f"scenes {scenes} leave a part empty")
    for part, files in lists.items():
        (data / f"{name}_{part}.txt").write_text("".join(f"{f.as_posix()}\n" for f in files))
    rest = [k for k in (data / "data.yaml").read_text().splitlines()
            if not k.startswith(("path:", "train:", "val:", "test:"))]
    out = data / f"{name}.yaml"
    out.write_text("\n".join([f"train: {(data / f'{name}_train.txt').as_posix()}",
                              f"val: {(data / f'{name}_val.txt').as_posix()}", *rest]) + "\n")
    return out
