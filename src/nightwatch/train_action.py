"""Train and score the action network on dark ARID clips."""
import json
import pathlib

import numpy as np
import torch

from .action import ACTIONS, FILMED, SIZE, STORE, freeze, hold_out, network, to_tensor

BACKWARDS = {"Walk": "Walk", "Run": "Run", "Sit": "Stand", "Stand": "Sit"}


class Crops(torch.utils.data.Dataset):
    """One random second of a clip when training, three evenly spread ones when testing.

    With `frozen`, every item is a made-up second of somebody standing still instead.
    """

    def __init__(self, folder, names, training, seed=0, frozen=False, still=0.2):
        self.folder, self.names, self.training = pathlib.Path(folder), names, training
        self.index = json.loads((self.folder / "index.json").read_text())
        self.rng, self.seed = np.random.default_rng(seed), seed
        self.frozen, self.still = frozen, still

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        pieces, label = np.load(self.folder / f"{name}.npy", mmap_mode="r"), self.index[name]["action"]
        if not self.training:
            spread = [pieces[k] for k in np.rint(np.linspace(0, len(pieces) - 1, 3)).astype(int)]
            if self.frozen:
                fixed = np.random.default_rng((self.seed, i))  # the same test every time
                return torch.stack([to_tensor(freeze(p[0], fixed)) for p in spread]), ACTIONS.index("Still")
            m = (STORE - SIZE) // 2
            return torch.stack([to_tensor(p[:, m:m + SIZE, m:m + SIZE]) for p in spread]), ACTIONS.index(label)
        r = self.rng
        piece = pieces[r.integers(len(pieces))]
        if r.random() < self.still:
            part, label = freeze(piece[r.integers(len(piece))], r), "Still"
        else:
            x, y = r.integers(0, STORE - SIZE + 1, 2)
            part = piece[:, y:y + SIZE, x:x + SIZE]
            if r.random() < 0.3:
                # played backwards, sitting down looks like getting up: the order of frames must matter
                part, label = part[::-1], BACKWARDS[label]
        if r.random() < 0.5:
            part = part[:, :, ::-1]
        light = np.clip(part * r.uniform(0.6, 1.4) + r.uniform(-15, 15), 0, 255).astype(np.uint8)
        return to_tensor(light), ACTIONS.index(label)


@torch.no_grad()
def score(net, folder, names, device="cuda"):
    """Table of true against predicted actions, for the filmed clips and made-up still ones."""
    net.eval()
    table = np.zeros((len(ACTIONS), len(ACTIONS)), int)
    both = torch.utils.data.ConcatDataset([Crops(folder, names, False), Crops(folder, names, False, frozen=True)])
    for x, y in torch.utils.data.DataLoader(both, batch_size=4):
        with torch.autocast(device, enabled=device == "cuda"):
            p = net(x.flatten(0, 1).to(device)).float().softmax(1).view(len(x), 3, -1).mean(1)
        for a, b in zip(y.tolist(), p.argmax(1).tolist()):
            table[a, b] += 1
    return table


def summary(table):
    """`filmed`: share of real clips named correctly. `balanced`: every action counts the same."""
    table, n = np.asarray(table), len(FILMED)
    rows = [table[k, k] / table[k].sum() for k in range(len(table)) if table[k].sum()]
    return {"filmed": round(float(table[:n].trace() / max(table[:n].sum(), 1)), 4),
            "balanced": round(float(np.mean(rows)), 4)}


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
        table = score(net, folder, val, device)
        right = summary(table)
        history.append(right)
        print(f"pass {epoch + 1}/{epochs}  loss {loss.item():.2f}  held-out clips right {right['filmed']:.1%}, "
              f"every action equal {right['balanced']:.1%}", flush=True)
        if right["balanced"] > best:
            best, best_table = right["balanced"], table
            torch.save({"model": net.state_dict(), "actions": ACTIONS}, out)
    return {"train_clips": len(fit), "val_clips": len(val), **summary(best_table), "actions": ACTIONS,
            "table": best_table.tolist(), "history": history}
