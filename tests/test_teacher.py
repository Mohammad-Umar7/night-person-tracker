import copy

import cv2
import numpy as np
import torch

from nightwatch.motion_input import MotionTrainer
from nightwatch.teacher import TeacherTrainer, _SwapInput, build_teacher_set


def test_teacher_photos_hold_thermal_instead_of_motion(tmp_path):
    for part in ("train", "val"):
        for sub in ("images", "labels"):
            (tmp_path / "night" / sub / part).mkdir(parents=True)
        im = np.dstack([np.full((8, 10, 3), 40, np.uint8), np.full((8, 10), 128, np.uint8)])
        cv2.imwrite(str(tmp_path / f"night/images/{part}/{part}1.png"), im)
        (tmp_path / f"night/labels/{part}/{part}1.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        cv2.imwrite(str(tmp_path / f"{part}1.jpg"), np.full((16, 20), 200, np.uint8))
    assert build_teacher_set(tmp_path / "night", tmp_path, tmp_path / "out", workers=1) == {"photos": 2}
    out = cv2.imread(str(tmp_path / "out/images/train/train1.png"), cv2.IMREAD_UNCHANGED)
    assert out[0, 0, :3].tolist() == [40, 40, 40] and abs(int(out[0, 0, 3]) - 200) <= 2


def test_student_never_receives_thermal(monkeypatch):
    monkeypatch.setattr(MotionTrainer, "preprocess_batch", lambda self, b: b)
    x = torch.arange(5.0).view(1, 5, 1, 1)
    b = TeacherTrainer.preprocess_batch(object.__new__(TeacherTrainer), {"img": x})
    assert b["img"].flatten().tolist() == [0, 1, 2, 3]
    assert b["teacher_img"].flatten().tolist() == [0, 1, 2, 4]


def test_swap_only_acts_when_a_teacher_picture_is_set():
    s = _SwapInput()
    assert s(None, ("student",)) == ("student",)
    s.picture = "teacher"
    assert s(None, ("student", 1)) == ("teacher", 1)
    assert copy.deepcopy(s).picture is None
