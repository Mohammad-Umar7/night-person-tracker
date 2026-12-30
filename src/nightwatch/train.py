"""Fine-tune a pretrained detector on the night images."""
import pathlib

# A low learning rate keeps what the model already knows about people. Strong
# brightness changes teach it to cope with scenes darker or lighter than LLVIP.
SETTINGS = {
    "optimizer": "AdamW", "lr0": 5e-4, "lrf": 0.05, "cos_lr": True, "warmup_epochs": 1.0,
    "close_mosaic": 3, "hsv_v": 0.6, "hsv_s": 0.5, "scale": 0.5, "seed": 0, "patience": 5,
}


def trainer_for(channels):
    """Motion models need their own trainer, also when an interrupted run continues."""
    if channels != 4:
        return {}
    from .motion_input import MotionTrainer

    return {"trainer": MotionTrainer}


def train(weights, data, epochs=15, imgsz=640, batch=16, workers=4, name="night", device=0, resume=False,
          fraction=1.0, patience=None):
    from ultralytics import YOLO

    project = pathlib.Path("runs").resolve()
    if resume:
        model = YOLO(project / name / "weights" / "last.pt")
        model.train(resume=True, **trainer_for(model.model.model[0].conv.in_channels))
    else:
        model = YOLO(weights)
        settings = SETTINGS | ({"patience": patience} if patience else {})
        channels = 4 if "channels: 4" in pathlib.Path(data).read_text() else 3
        model.train(data=str(pathlib.Path(data).resolve()), epochs=epochs, imgsz=imgsz, batch=batch,
                    workers=workers, device=device, project=str(project), name=name, exist_ok=False,
                    plots=True, fraction=fraction, **trainer_for(channels), **settings)
    return {"best": str(pathlib.Path(model.trainer.best)), "epochs_run": model.trainer.epoch + 1}
