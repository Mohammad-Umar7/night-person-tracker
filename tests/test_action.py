import json

import numpy as np
import torch

from nightwatch.action import (
    ACTIONS,
    FRAMES,
    SHOWN,
    SIZE,
    STORE,
    cut,
    freeze,
    hold_out,
    network,
    pick_frames,
    seconds_of,
    to_tensor,
    window,
)
from nightwatch.train_action import Crops, summary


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
        assert network(pretrained=False).eval()(x).shape == (1, len(ACTIONS))


def save_clip(folder, name, pieces):
    np.save(folder / f"{name}.npy", pieces)
    (folder / "index.json").write_text(json.dumps({name: {"action": name.split("_")[0], "fps": 15.0}}))


def test_a_clip_is_cut_into_overlapping_seconds():
    frames = [np.full((120, 160, 3), n, np.uint8) for n in range(61)]  # two seconds at 30 fps
    pieces = seconds_of(frames, 30.0, {0: (10, 10, 30, 60), 60: (100, 10, 120, 60)}, every=0.5)
    assert pieces.shape == (3, FRAMES, STORE, STORE, 3)
    assert [int(p[0].max()) for p in pieces] == [0, 15, 30]


def test_short_clips_and_clips_without_a_person_still_work():
    assert len(seconds_of([np.zeros((120, 160, 3), np.uint8)] * 5, 30.0, {})) == 1


def test_a_frozen_second_has_noise_but_no_action():
    frame = np.full((STORE, STORE, 3), 90, np.uint8)
    out = freeze(frame, np.random.default_rng(0))
    assert out.shape == (FRAMES, SIZE, SIZE, 3) and out.std() > 0.5
    assert abs(float(out[0].mean()) - float(out[-1].mean())) < 1


def test_training_and_test_items_have_the_right_shape(tmp_path):
    save_clip(tmp_path, "Run_1_1", np.zeros((3, FRAMES, STORE, STORE, 3), np.uint8))
    assert Crops(tmp_path, ["Run_1_1"], True)[0][0].shape == (3, 16, 112, 112)
    x, y = Crops(tmp_path, ["Run_1_1"], False)[0]
    assert x.shape == (3, 3, 16, 112, 112) and y == 1
    x, y = Crops(tmp_path, ["Run_1_1"], False, frozen=True)[0]
    assert x.shape == (3, 3, 16, 112, 112) and ACTIONS[y] == "Still"
    assert (x == Crops(tmp_path, ["Run_1_1"], False, frozen=True)[0][0]).all()


def test_backwards_sitting_down_is_labelled_getting_up(tmp_path):
    piece = np.zeros((1, FRAMES, STORE, STORE, 3), np.uint8)
    piece += (np.arange(FRAMES, dtype=np.uint8) * 6)[None, :, None, None, None]  # brighter over time
    save_clip(tmp_path, "Sit_1_1", piece)
    data, seen = Crops(tmp_path, ["Sit_1_1"], True), set()
    for _ in range(60):
        x, y = data[0]
        change = float(x[0, -1].mean() - x[0, 0].mean())
        name = "Still" if abs(change) < 0.2 else "Sit" if change > 0 else "Stand"
        assert ACTIONS[y] == name
        seen.add(name)
    assert seen == {"Sit", "Stand", "Still"}


def test_summary_counts_real_clips_apart_from_made_up_ones():
    table = np.diag([8, 6, 2, 2, 20])
    table[1, 0], table[2, 3] = 2, 2
    assert summary(table) == {"filmed": 0.8182, "balanced": 0.85}
