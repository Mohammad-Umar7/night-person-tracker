"""Learn from a teacher that can see heat, without needing heat afterwards.

LLVIP has a thermal copy of every photo, and people are easy to see in it. A teacher
trained on photo plus thermal guides the camera-only model: besides finding people, the
student has to produce similar internal features. Thermal is used in training only. The
saved model takes the same photo and motion input as before.
"""
import pathlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import ultralytics.engine.trainer as engine
from ultralytics.nn.distill_model import DistillationModel

from .motion_input import MotionDataset, MotionTrainer, _swap


def _pair(job):
    photo, thermal, out = job
    cv2.setNumThreads(1)
    im, heat = cv2.imread(str(photo), cv2.IMREAD_UNCHANGED), cv2.imread(str(thermal), cv2.IMREAD_GRAYSCALE)
    im[..., 3] = cv2.resize(heat, im.shape[1::-1], interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), im, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def build_teacher_set(night, thermal, out, workers=3):
    """Copy the train and validation photos with thermal in place of the motion channel."""
    night, thermal, out = pathlib.Path(night), pathlib.Path(thermal), pathlib.Path(out).resolve()
    jobs = []
    for part in ("train", "val"):
        for sub in ("images", "labels"):
            (out / sub / part).mkdir(parents=True, exist_ok=True)
        for f in sorted((night / "images" / part).glob("*.png")):
            label = f"{f.stem}.txt"
            (out / "labels" / part / label).write_bytes((night / "labels" / part / label).read_bytes())
            jobs.append((f, thermal / f"{f.stem}.jpg", out / "images" / part / f.name))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_pair, jobs, chunksize=64))
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\nchannels: 4\n")
    return {"photos": len(jobs)}


class PairedDataset(MotionDataset):
    """Motion photos with the thermal copy as a fifth channel, so both get the same crop and flip."""

    def load_image(self, i, *args, **kwargs):
        im, before, after = super().load_image(i, *args, **kwargs)
        if im.shape[2] == 4:
            f = pathlib.Path(self.im_files[i])
            heat = cv2.imread(str(pathlib.Path(self.teacher_set) / "images" / f.parent.name / f.name),
                              cv2.IMREAD_UNCHANGED)[..., 3]
            if heat.shape != im.shape[:2]:
                heat = cv2.resize(heat, im.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            im = np.dstack([im, heat])
        return im, before, after


class _SwapInput:
    """Give the teacher its own picture when the shared code hands it the student's."""

    def __init__(self):
        self.picture = None

    def __call__(self, module, args):
        return args if self.picture is None else (self.picture, *args[1:])

    def __deepcopy__(self, memo):
        return _SwapInput()

    def __getstate__(self):
        return {"picture": None}


class HeatTeacher(DistillationModel):
    def __init__(self, teacher_model, student_model):
        super().__init__(teacher_model, student_model)
        self.swap = _SwapInput()
        self.teacher_model.register_forward_pre_hook(self.swap)

    def loss(self, batch, preds=None):
        self.swap.picture = batch.get("teacher_img")
        try:
            return super().loss(batch, preds)
        finally:
            self.swap.picture = None


class TeacherTrainer(MotionTrainer):
    """Set `teacher_set` to the folder made by `build_teacher_set` before training."""

    teacher_set = None

    def build_dataset(self, img_path, mode="train", batch=None):
        data = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            data.__class__, data.teacher_set = PairedDataset, str(self.teacher_set)
            data.transforms = _swap(data.transforms)
        return data

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if batch["img"].shape[1] == 5:  # red, green, blue, motion, thermal
            batch["teacher_img"] = batch["img"][:, [0, 1, 2, 4]]
            batch["img"] = batch["img"][:, :4]
        return batch

    def _setup_train(self):
        original, engine.DistillationModel = engine.DistillationModel, HeatTeacher
        try:
            super()._setup_train()
        finally:
            engine.DistillationModel = original
