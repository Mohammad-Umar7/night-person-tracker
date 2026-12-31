"""Average the weights of several passes of one training run.

Scores on unseen streets jump by up to a point from pass to pass. The mean of a few passes is
steadier, and it needs no validation streets to choose a pass, so the final model can learn from
every training street. Ultralytics keeps a running average too, but with our small batches there
are too few updates for it to smooth anything.
"""
import copy
import pathlib

import torch


def average_states(states):
    """Mean of state dicts. Counters (whole numbers) are taken from the last one."""
    first = states[0]
    for s in states[1:]:
        if s.keys() != first.keys() or any(s[k].shape != first[k].shape for k in first):
            raise ValueError("only passes of the same model can be averaged")
    return {k: torch.stack([s[k].double() for s in states]).mean(0).float() if v.is_floating_point()
            else states[-1][k].clone() for k, v in first.items()}


def last_passes(folder, count):
    """The newest saved passes (epoch7.pt, epoch8.pt, ...) in order."""
    saved = sorted(pathlib.Path(folder).glob("epoch*.pt"), key=lambda p: int(p.stem[5:]))
    if len(saved) < count:
        raise ValueError(f"{folder} has {len(saved)} saved passes, {count} needed")
    return saved[-count:]


def average(paths, out):
    """Write a checkpoint that holds the mean of `paths` and nothing needed only for training."""
    saves = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    models = [(s.get("ema") or s["model"]).float() for s in saves]
    model = copy.deepcopy(models[-1])
    model.load_state_dict(average_states([m.state_dict() for m in models]))
    result = saves[-1] | {"model": model.half(), "ema": None, "optimizer": None, "scaler": None, "updates": None,
                          "epoch": -1}
    for p in result["model"].parameters():
        p.requires_grad = False
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, out)
    return {"out": str(out), "averaged": [str(p) for p in paths]}
