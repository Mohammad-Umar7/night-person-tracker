"""Turn LLVIP (Pascal VOC XML) into the folder layout YOLO trains on."""
import os
import pathlib
import xml.etree.ElementTree as ET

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


def split_of(source: str, stem: str) -> str:
    if source == "test":
        return "test"
    return "val" if scene_of(stem) in VAL_SCENES else "train"


def _link(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)  # no extra disk space
    except OSError:
        dst.write_bytes(src.read_bytes())


def build(llvip: pathlib.Path, out: pathlib.Path) -> dict[str, dict[str, int]]:
    """Create images/ and labels/ for train, val and test, plus data.yaml."""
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
            _link(img, out / "images" / s / img.name)
            text = "".join(f"0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for a, b, c, d in boxes)
            (out / "labels" / s / f"{img.stem}.txt").write_text(text)
            stats[s]["images"] += 1
            stats[s]["people"] += len(boxes)
            stats[s]["empty"] += not boxes
    root = out.resolve().as_posix()
    (out / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n"
    )
    return stats
