import numpy as np
import torch

from nightwatch.action import (
    ACTIONS,
    FRAMES,
    SHOWN,
    SIZE,
    cut,
    hold_out,
    network,
    pick_frames,
    to_tensor,
    window,
)


def test_every_action_has_a_name_to_show():
    assert set(SHOWN) == set(ACTIONS)


def test_window_is_a_square_around_the_whole_walk():
    x, y, side = window([(10, 20, 30, 80), (50, 20, 70, 80)] * 10, (100, 200))
    assert x < 10 and x + side > 70 and y < 20 and y + side > 80


def test_cut_keeps_the_person_and_fills_outside_with_black():
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[:20, :20] = 200
    out = cut(frame, (-20, -20, 40), size=40)
    assert out[30, 30, 0] == 200 and out[5, 5, 0] == 0


def test_frames_are_evenly_timed_and_short_clips_hold_the_last():
    assert pick_frames(100, 30.0)[:3].tolist() == [0, 2, 4]
    assert pick_frames(10, 30.0)[-1] == 9


def test_groups_never_appear_on_both_sides():
    names = [f"{a}_{g}_{k}.mp4" for a in ("Walk", "Run") for g in range(1, 9) for k in range(3)]
    train, val = hold_out(names)
    key = lambda n: tuple(n.split("_")[:2])
    assert val and not {key(n) for n in train} & {key(n) for n in val}
    assert len(train) + len(val) == len(names)


def test_network_gives_one_score_per_action():
    x = to_tensor(np.zeros((FRAMES, SIZE, SIZE, 3), np.uint8))[None]
    with torch.no_grad():
        assert network(pretrained=False).eval()(x).shape == (1, 4)


def test_training_and_test_items_have_the_right_shape(tmp_path):
    import json

    from nightwatch.train_action import Crops

    np.save(tmp_path / "Run_1_1.npy", np.zeros((40, 128, 128, 3), np.uint8))
    (tmp_path / "index.json").write_text(json.dumps({"Run_1_1": {"action": "Run", "fps": 30.0, "found": 3}}))
    assert Crops(tmp_path, ["Run_1_1"], True)[0][0].shape == (3, 16, 112, 112)
    x, y = Crops(tmp_path, ["Run_1_1"], False)[0]
    assert x.shape == (3, 3, 16, 112, 112) and y == 1


def test_backwards_sitting_down_is_labelled_getting_up(tmp_path):
    import json

    from nightwatch.train_action import Crops

    clip = np.zeros((32, 128, 128, 3), np.uint8)
    clip += np.arange(32, dtype=np.uint8)[:, None, None, None] * 6  # brighter over time
    np.save(tmp_path / "Sit_1_1.npy", clip)
    (tmp_path / "index.json").write_text(json.dumps({"Sit_1_1": {"action": "Sit", "fps": 15.0, "found": 3}}))
    data, seen = Crops(tmp_path, ["Sit_1_1"], True), set()
    for _ in range(40):
        x, y = data[0]
        forwards = bool(x[0, -1].mean() > x[0, 0].mean())
        assert y == (ACTIONS.index("Sit") if forwards else ACTIONS.index("Stand"))
        seen.add(forwards)
    assert seen == {True, False}
