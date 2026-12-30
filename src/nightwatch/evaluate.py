"""Score a detector on the held-out night images."""
import pathlib


def evaluate(weights, data, split="test", imgsz=640, batch=16, device=0, workers=4):
    """COCO-style scores for the person class only.

    A pretrained COCO model also predicts cars, dogs and so on. Those are filtered
    out so that it is compared with our one-class model on equal terms.
    """
    from ultralytics import YOLO

    from .pipeline import person_class

    model = YOLO(weights)
    if person_class(model.names) != 0:
        raise ValueError("person must be class 0 to match the labels")
    m = model.val(data=str(pathlib.Path(data).resolve()), split=split, imgsz=imgsz, batch=batch,
                  device=device, workers=workers, classes=[0], plots=False, verbose=False, save_json=False)
    p, r, ap50, ap = (float(v) for v in m.box.class_result(0))
    return {"weights": str(weights), "split": split, "imgsz": imgsz, "precision": round(p, 4),
            "recall": round(r, 4), "AP50": round(ap50, 4), "AP50-95": round(ap, 4),
            "ms_per_image": round(m.speed["inference"], 2)}
