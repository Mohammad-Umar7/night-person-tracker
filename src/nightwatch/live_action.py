"""Name what every tracked person is doing while the video runs."""
from collections import deque

import numpy as np
import torch

from .action import FRAMES, RATE, SHOWN, SIZE, STORE, cut, network, to_tensor, window
from .lowlight import brighten

SPAN = (FRAMES - 1) / RATE  # seconds of video the network looks at
EDGE = (STORE - SIZE) // 2  # the network learned from the middle of a slightly larger square


class ActionReader:
    """Keeps the last second of video and asks the action network about each person in it.

    `every` is the time between two answers. Answers are averaged with earlier ones, and a new
    action is only shown once the network is at least `sure` of it, so labels do not flicker.
    """

    def __init__(self, weights=None, device="cuda", every=0.4, sure=0.5, keep=0.5, net=None, actions=None):
        if net is None:
            saved = torch.load(weights, map_location="cpu", weights_only=True)
            net, actions = network(pretrained=False), saved["actions"]
            net.load_state_dict(saved["model"])
        self.net, self.actions, self.device = net.to(device).eval(), tuple(actions), device
        self.every, self.sure, self.keep = every, sure, keep
        self.reset()

    def reset(self):
        self.frames, self.boxes, self.belief, self.shown = deque(), {}, {}, {}
        self.next = None

    def update(self, time, frame, ids, boxes):
        """Add one frame. Returns {id: action} for the people whose action is known."""
        self.next = time + SPAN if self.next is None else self.next
        if not self.frames or time - self.frames[-1][0] >= 0.75 / RATE:
            self.frames.append((time, brighten(frame)))
        while time - self.frames[0][0] > SPAN + 2 / RATE:
            self.frames.popleft()
        for i, b in zip(ids, boxes):
            self.boxes.setdefault(int(i), deque()).append((time, b))
        for i in list(self.boxes):
            while self.boxes[i] and time - self.boxes[i][0][0] > SPAN:
                self.boxes[i].popleft()
            if not self.boxes[i]:
                for kept in (self.boxes, self.belief, self.shown):
                    kept.pop(i, None)
        if time + 1e-6 >= self.next:
            self.next = time + self.every
            self._ask(time, [int(i) for i in ids])
        return {int(i): self.shown[int(i)] for i in ids if int(i) in self.shown}

    def _ask(self, time, ids):
        # somebody who just appeared has not been seen for long enough to judge
        ids = [i for i in ids if time - self.boxes[i][0][0] >= 0.7 * SPAN]
        if not ids:
            return
        times = np.array([t for t, _ in self.frames])
        pick = [int(np.abs(times - t).argmin()) for t in time - SPAN + np.arange(FRAMES) / RATE]
        shape, clips = self.frames[0][1].shape[:2], []
        for i in ids:
            where = window([b for _, b in self.boxes[i]], shape)
            whole = np.stack([cut(self.frames[k][1], where) for k in pick])
            clips.append(to_tensor(whole[:, EDGE:EDGE + SIZE, EDGE:EDGE + SIZE]))
        with torch.no_grad(), torch.autocast(torch.device(self.device).type, enabled=self.device != "cpu"):
            now = torch.cat([self.net(torch.stack(clips[k:k + 16]).to(self.device)).float().softmax(1).cpu()
                             for k in range(0, len(clips), 16)]).numpy()
        for i, p in zip(ids, now):
            self.belief[i] = self.keep * self.belief[i] + (1 - self.keep) * p if i in self.belief else p
            best = int(self.belief[i].argmax())
            if self.belief[i][best] >= self.sure:
                self.shown[i] = SHOWN[self.actions[best]]
