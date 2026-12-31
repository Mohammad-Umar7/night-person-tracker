"""Fine-tune a pretrained detector on the night images."""
import pathlib

# A low learning rate keeps what the model already knows about people. Strong
# brightness changes teach it to cope with scenes darker or lighter than LLVIP.
SETTINGS = {
    "optimizer": "AdamW", "lr0": 5e-4, "lrf": 0.05, "cos_lr": True, "warmup_epochs": 1.0,
    "close_mosaic": 3, "hsv_v": 0.6, "hsv_s": 0.5, "scale": 0.5, "seed": 0, "patience": 5,
    "val": True,
}


def trainer_for(channels, teacher_set=None):
    """Motion models need their own trainer, also when an interrupted run continues."""
    if teacher_set:
        from .teacher import TeacherTrainer

        TeacherTrainer.teacher_set = pathlib.Path(teacher_set).resolve()
        return {"trainer": TeacherTrainer}
    if channels != 4:
        return {}
    from .motion_input import MotionTrainer

    return {"trainer": MotionTrainer}


def read_overrides(pairs):
    """Turn ["close_mosaic=0", "lr0=1e-4"] into settings. Unknown names are refused."""
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in SETTINGS:
            raise ValueError(f"unknown setting {key!r}, choose from {sorted(SETTINGS)}")
        old = SETTINGS[key]
        if isinstance(old, bool):
            out[key] = {"true": True, "false": False}[value.lower()]
        else:
            out[key] = type(old)(value)
    return out


def train(weights, data, epochs=15, imgsz=640, batch=16, workers=4, name="night", device=0, resume=False,
          fraction=1.0, patience=None, teacher=None, teacher_set=None,
          overrides=None, keep_passes=False):
    from ultralytics import YOLO

    project = pathlib.Path("runs").resolve()
    if resume:
        model = YOLO(project / name / "weights" / "last.pt")
        model.train(resume=True, **trainer_for(model.model.model[0].conv.in_channels, teacher_set))
    else:
        model = YOLO(weights)
        settings = SETTINGS | ({"patience": patience} if patience else {}) | (overrides or {})
        if teacher:
            settings["distill_model"] = str(pathlib.Path(teacher).resolve())
        channels = 4 if "channels: 4" in pathlib.Path(data).read_text() else 3
        model.train(data=str(pathlib.Path(data).resolve()), epochs=epochs, imgsz=imgsz, batch=batch,
                    workers=workers, device=device, project=str(project), name=name, exist_ok=False,
                    plots=True, fraction=fraction, save_period=1 if keep_passes else -1, **trainer_for(channels, teacher_set), **settings)
    return {"best": str(pathlib.Path(model.trainer.best)), "epochs_run": model.trainer.epoch + 1}
