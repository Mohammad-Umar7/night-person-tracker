import json

import cv2
import numpy as np

from nightwatch.varied import build_mix, light_for, pick


def coco(tmp_path):
    images = [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 50} for i in range(5)]
    ann = [
        {"image_id": 0, "category_id": 1, "iscrowd": 0, "bbox": [10, 10, 20, 30]},
        {"image_id": 1, "category_id": 2, "iscrowd": 0, "bbox": [10, 10, 20, 30]},  # not a person
        {"image_id": 2, "category_id": 1, "iscrowd": 0, "bbox": [10, 10, 20, 30]},
        {"image_id": 2, "category_id": 1, "iscrowd": 1, "bbox": [0, 0, 90, 40]},  # crowd
        {"image_id": 3, "category_id": 1, "iscrowd": 0, "bbox": [10, 10, 3, 3]},  # tiny
        {"image_id": 4, "category_id": 1, "iscrowd": 0, "bbox": [0, 0, 100, 50]},
    ]
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"images": images, "annotations": ann,
                                "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}]}))
    return path


def test_pick_keeps_only_clear_people(tmp_path):
    got = pick(coco(tmp_path), [f"{i}.jpg" for i in range(5)], 10)
    assert set(got) == {"0.jpg", "4.jpg"}
    assert got["0.jpg"] == [(0.2, 0.5, 0.2, 0.6)]


def test_light_is_repeatable_and_mostly_dark():
    levels = [light_for(f"{i}.jpg") for i in range(400)]
    assert levels == [light_for(f"{i}.jpg") for i in range(400)]
    assert 0.55 < sum(v is not None and v < 45 for v in levels) / 400 < 0.75


def test_mix_adds_photos_with_an_empty_motion_channel(tmp_path):
    photos, night = tmp_path / "p", tmp_path / "night"
    photos.mkdir()
    night.mkdir()
    (night / "data.yaml").write_text("channels: 4\n")
    chosen = {f"{i}.jpg": [(0.5, 0.5, 0.2, 0.6)] for i in range(3)}
    for n in chosen:
        cv2.imwrite(str(photos / n), np.full((50, 100, 3), 120, np.uint8))
    out = build_mix(photos, chosen, night, tmp_path / "mix", holdout=1, workers=1)
    assert out == {"val": 1, "train": 2, "channels": 4}
    im = cv2.imread(str(next((tmp_path / "mix/train/images").glob("*.png"))), cv2.IMREAD_UNCHANGED)
    assert im.shape == (50, 100, 4) and im[..., 3].max() == 0
