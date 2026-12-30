"""Train and score the action network on dark ARID clips."""
import json
import pathlib

import numpy as np
import torch

from .action import ACTIONS, FRAMES, RATE, SIZE, STORE, hold_out, network, pick_frames, to_tensor


BACKWARDS = {"Walk": "Walk", "Run": "Run", "Sit": "Stand", "Stand": "Sit"}


class Crops(torch.utils.data.Dataset):
    """Random second of a clip when training, three evenly spread ones when testing."""

    def __init__(self, folder, names, training, seed=0):
        self.folder, self.names, self.training = pathlib.Path(folder), names, training
        self.index = json.loads((self.folder / "index.json").read_text())
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        clip, info = np.load(self.folder / f"{name}.npy", mmap_mode="r"), self.index[name]
        room = max(len(clip) - FRAMES * info["fps"] / RATE, 0)
        label = ACTIONS.index(info["action"])
        if not self.training:
            m = (STORE - SIZE) // 2
            parts = [clip[pick_frames(len(clip), info["fps"], s)][:, m:m + SIZE, m:m + SIZE]
                     for s in (0, room / 2, room)]
            return torch.stack([to_tensor(p) for p in parts]), label
        r = self.rng
        x, y = r.integers(0, STORE - SIZE + 1, 2)
        part = clip[pick_frames(len(clip), info["fps"], r.uniform(0, room))][:, y:y + SIZE, x:x + SIZE]
        if r.random() < 0.5:
            part = part[:, :, ::-1]
        if r.random() < 0.3:
            # played backwards, sitting down looks like getting up: the order of frames must matter
            part, label = part[::-1], ACTIONS.index(BACKWARDS[info["action"]])
        light = np.clip(part * r.uniform(0.6, 1.4) + r.uniform(-15, 15), 0, 255).astype(np.uint8)
        return to_tensor(light), label


@torch.no_grad()
def score(net, folder, names, device="cuda"):
    """Share of clips named correctly, and a table of true against predicted actions."""
    net.eval()
    table = np.zeros((len(ACTIONS), len(ACTIONS)), int)
    for x, y in torch.utils.data.DataLoader(Crops(folder, names, False), batch_size=4):
        with torch.autocast(device, enabled=device == "cuda"):
            p = net(x.flatten(0, 1).to(device)).float().softmax(1).view(len(x), 3, -1).mean(1)
        for a, b in zip(y.tolist(), p.argmax(1).tolist()):
            table[a, b] += 1
    return table.trace() / table.sum(), table


def train(folder, out, epochs=20, batch=16, lr=3e-4, device="cuda", seed=0):
    """Keep the pass that does best on held-out recording groups."""
    torch.manual_seed(seed)
    names = sorted(json.loads((pathlib.Path(folder) / "index.json").read_text()))
    fit, val = hold_out(names)
    net = network().to(device)
    head = list(map(id, net.fc.parameters()))
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in head], "lr": lr / 5},
                             {"params": net.fc.parameters(), "lr": lr}], weight_decay=0.02)
    loader = torch.utils.data.DataLoader(Crops(folder, fit, True, seed), batch_size=batch, shuffle=True, drop_last=True)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [lr / 5, lr], total_steps=epochs * len(loader))
    scaler, best, history = torch.cuda.amp.GradScaler(enabled=device == "cuda"), -1.0, []
    for epoch in range(epochs):
        net.train()
        for x, y in loader:
            with torch.autocast(device, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(net(x.to(device)), y.to(device), label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            plan.step()
        right, table = score(net, folder, val, device)
        history.append(round(float(right), 4))
        print(f"pass {epoch + 1}/{epochs}  loss {loss.item():.2f}  held-out clips right {right:.1%}", flush=True)
        if right > best:
            best, best_table = right, table
            torch.save({"model": net.state_dict(), "actions": ACTIONS}, out)
    return {"train_clips": len(fit), "val_clips": len(val), "best": round(float(best), 4),
            "table": best_table.tolist(), "history": history}
