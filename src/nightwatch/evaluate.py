"""Score a detector on the held-out night images."""
import pathlib

# Mean brightness of these test scenes is 17-25 out of 255; the other four are 40-68.
DARKEST = ("20", "23", "24")


def scene_subset(data, split, scenes):
    """Write a dataset file that covers only the given scenes and return its path."""
    root = pathlib.Path(data).resolve().parent
    images = sorted(p for p in (root / "images" / split).iterdir() if p.stem[:2] in scenes)
    if not images:
        raise ValueError(f"no {split} images for scenes {scenes}")
    name = "-".join(scenes)
    (root / f"{split}_{name}.txt").write_text("".join(f"{p.as_posix()}\n" for p in images))
    # keep the other lines: they say how many channels the images have and what the fourth one is
    rest = [k for k in pathlib.Path(data).read_text().splitlines()
            if not k.startswith(("path:", "train:", "val:", "test:"))]
    out = root / f"data_{split}_{name}.yaml"
    out.write_text("\n".join([f"path: {root.as_posix()}", "train: images/train", "val: images/val",
                              f"test: {split}_{name}.txt", *rest]) + "\n")
    return out


def evaluate(weights, data, split="test", imgsz=None, batch=16, device=0, workers=4, scenes=None):
    """COCO-style scores for the person class only.

    A pretrained COCO model also predicts cars, dogs and so on. Those are filtered
    out so that it is compared with our one-class model on equal terms.
    """
    from ultralytics import YOLO

    from .detector import person_class, trained_size

    model, source = YOLO(weights), split
    imgsz = imgsz or trained_size(model)
    if scenes:
        data, source = scene_subset(data, split, scenes), "test"
    if person_class(model.names) != 0:
        raise ValueError("person must be class 0 to match the labels")
    m = model.val(data=str(pathlib.Path(data).resolve()), split=source, imgsz=imgsz, batch=batch,
                  device=device, workers=workers, classes=[0], plots=False, verbose=False, save_json=False)
    p, r, ap50, ap = (float(v) for v in m.box.class_result(0))
    return {"weights": str(weights), "split": split, "scenes": ",".join(scenes or ["all"]), "imgsz": imgsz, "precision": round(p, 4),
            "recall": round(r, 4), "AP50": round(ap50, 4), "AP50-95": round(ap, 4),
            "ms_per_image": round(m.speed["inference"], 2)}
