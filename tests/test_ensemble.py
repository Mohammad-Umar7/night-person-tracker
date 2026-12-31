from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from nightwatch.ensemble import (
    add_border,
    ensemble,
    fuse,
    ious,
    look,
    matches,
    mirror_boxes,
    read_labels,
    score,
)

A, B = [10, 10, 30, 50], [100, 10, 120, 50]


def test_overlap():
    m = ious([A, B], [A, [10, 10, 30, 30]])
    assert m == pytest.approx(np.array([[1, 0.5], [0, 0]]))


def test_mirroring_twice_gives_the_same_box():
    once = mirror_boxes([A], 200)
    assert once.tolist() == [[170, 10, 190, 50]]
    assert mirror_boxes(once, 200).tolist() == [A]


def test_agreeing_looks_are_averaged_and_stay_sure():
    boxes, scores = fuse([([A], [0.9]), ([[12, 10, 32, 50]], [0.9])])
    assert boxes == pytest.approx(np.array([[11, 10, 31, 50]]))
    assert scores == pytest.approx([0.9])


def test_a_surer_look_counts_more():
    boxes, _ = fuse([([A], [0.9]), ([[14, 10, 34, 50]], [0.3])])
    assert boxes[0, 0] == pytest.approx(11)


def test_a_person_seen_by_one_look_of_two_loses_half_the_score():
    boxes, scores = fuse([([A, B], [0.8, 0.6]), ([A], [0.8])])
    assert boxes.tolist() == [A, B]
    assert scores == pytest.approx([0.8, 0.3])


def test_one_look_never_merges_its_own_boxes():
    boxes, _ = fuse([([A, [11, 10, 31, 50]], [0.9, 0.8]), ([], [])])
    assert len(boxes) == 2


def test_nothing_found():
    boxes, scores = fuse([([], []), ([], [])])
    assert boxes.shape == (0, 4) and len(scores) == 0


def test_the_surest_box_gets_the_credit_even_if_another_fits_better():
    ok = matches([[14, 10, 34, 50], A], [A])
    assert ok[:, 0].tolist() == [True, False]
    # too loose for the strictest level, so there the second box counts
    assert ok[:, -1].tolist() == [False, True]
    assert not matches([], [A]).size


def test_order_of_the_boxes_does_not_change_the_score():
    truth, boxes = [np.array([A, B], float)], np.array([A, [14, 10, 34, 50], B], float)
    sure = np.array([0.5, 0.9, 0.7])
    turned = [(boxes[::-1], sure[::-1])]
    assert score([(boxes, sure)], truth) == pytest.approx(score(turned, truth))


def test_perfect_and_half_right_scores():
    truth = [np.array([A, B], float), np.zeros((0, 4))]
    none = (np.zeros((0, 4)), np.zeros(0))
    assert score([(np.array([A, B], float), np.array([0.9, 0.8])), none], truth) == pytest.approx((0.995, 0.995), abs=1e-2)
    half, _ = score([(np.array([A], float), np.array([0.9])), none], truth)
    assert 0.45 < half < 0.55


def test_labels_become_pixels(tmp_path):
    (tmp_path / "labels" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val" / "050001.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    assert read_labels(tmp_path / "images" / "val" / "050001.png", (100, 50)) == pytest.approx(
        np.array([[40, 15, 60, 35]]))


def test_different_photos_are_refused(tmp_path):
    for name, photo in (("a", "050001"), ("b", "050002")):
        folder = tmp_path / name / "images" / "val"
        folder.mkdir(parents=True)
        (folder / f"{photo}.png").touch()
    with pytest.raises(ValueError, match="different photos"):
        ensemble(["x.pt", "y.pt"], [tmp_path / "a", tmp_path / "b"], "val")
    with pytest.raises(ValueError, match="one dataset"):
        ensemble(["x.pt"], [tmp_path / "a", tmp_path / "b"], "val")


def test_border_goes_around_all_channels():
    out = add_border(np.zeros((10, 20, 4), np.uint8), 3)
    assert out.shape == (16, 26, 4)
    assert (out[0] == 114).all() and (out[3:13, 3:23] == 0).all()


class Bright:
    """A stand-in for a model: puts one box around the white square."""

    def predict(self, photos, **_):
        for p in photos:
            y, x = np.where(p[..., 0] == 255)
            box = torch.tensor([[x.min(), y.min(), x.max() + 1, y.max() + 1]], dtype=torch.float32)
            yield SimpleNamespace(boxes=SimpleNamespace(xyxy=box, conf=torch.tensor([0.9])))


@pytest.mark.parametrize("mirror", [False, True])
def test_a_look_gives_boxes_in_the_original_photo(tmp_path, mirror):
    photo = np.zeros((80, 100, 4), np.uint8)
    photo[20:40, 10:30] = 255
    cv2.imwrite(str(tmp_path / "a.png"), photo)
    (boxes, scores), = look(Bright(), [tmp_path / "a.png"], np.array([200, 160]), 100, mirror)
    assert boxes.tolist() == [[20, 40, 60, 80]] and scores.tolist() == pytest.approx([0.9])
