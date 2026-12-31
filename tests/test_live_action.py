import numpy as np
import torch

from nightwatch.action import ACTIONS, SIZE
from nightwatch.live_action import SPAN, ActionReader

BOX = (60, 20, 100, 110)


class Fake(torch.nn.Module):
    """Says whatever `answer` is and remembers what it was shown."""

    def __init__(self, answer):
        super().__init__()
        self.answer, self.seen = answer, []

    def forward(self, x):
        self.seen.append(tuple(x.shape))
        out = torch.zeros(len(x), len(ACTIONS))
        out[:, ACTIONS.index(self.answer)] = 5
        return out


def play(reader, seconds, ids=(7,), start=0.0, fps=30):
    frame, shown = np.full((120, 160, 3), 40, np.uint8), {}
    for n in range(round(seconds * fps)):
        shown = reader.update(start + n / fps, frame, ids, [BOX] * len(ids))
    return shown


def test_nothing_is_claimed_before_a_second_has_passed():
    assert play(ActionReader(net=Fake("Walk"), actions=ACTIONS, device="cpu"), SPAN / 2) == {}


def test_every_person_gets_an_action():
    net = Fake("Run")
    reader = ActionReader(net=net, actions=ACTIONS, device="cpu")
    assert play(reader, 1.5, ids=(7, 9)) == {7: "running", 9: "running"}
    assert net.seen[0] == (2, 3, 16, SIZE, SIZE)


def test_one_different_answer_does_not_change_the_label():
    net = Fake("Walk")
    reader = ActionReader(net=net, actions=ACTIONS, device="cpu", every=0.5)
    play(reader, 2.0)
    net.answer = "Sit"
    assert play(reader, 0.4, start=2.0) == {7: "walking"}
    assert play(reader, 3.0, start=2.4) == {7: "sitting down"}


def test_people_who_left_are_forgotten():
    reader = ActionReader(net=Fake("Walk"), actions=ACTIONS, device="cpu")
    play(reader, 2.0)
    play(reader, 2.0, ids=(), start=2.0)
    assert not reader.boxes and not reader.shown and not reader.belief


def test_only_about_a_second_of_video_is_kept():
    reader = ActionReader(net=Fake("Walk"), actions=ACTIONS, device="cpu")
    play(reader, 5.0)
    assert len(reader.frames) < 40


def test_starting_over_forgets_everyone():
    reader = ActionReader(net=Fake("Walk"), actions=ACTIONS, device="cpu")
    play(reader, 2.0)
    reader.reset()
    assert play(reader, 0.5, start=60.0) == {}
    assert play(reader, 1.0, start=60.5) == {7: "walking"}
