import pytest

from nightwatch.check_action import tally, true_speeds


def street(seconds=3, fps=10):
    """Person 1 stands, person 2 walks one body height per second."""
    return {f: [(1, True, (0, 0, 20, 50)), (2, True, (f * 5.0, 0, f * 5.0 + 20, 50))]
            for f in range(1, seconds * fps + 1)}


def test_speeds_come_from_the_labelled_path():
    v = true_speeds(street(), 10)
    assert v[30, 1] == pytest.approx(0, abs=1e-6)
    assert v[30, 2] == pytest.approx(1.0)


def test_people_seen_too_briefly_have_no_speed():
    assert (5, 1) not in true_speeds(street(), 10)


def test_tally_leaves_out_unclear_people():
    speeds = {(1, 1): 0.0, (1, 2): 1.0, (1, 3): 0.2, (2, 1): 0.0}
    out = tally(speeds, {(1, 1): "still", (1, 2): "walking", (1, 3): "running", (2, 1): "walking", (9, 9): "still"})
    assert out["still"] == {"right": 0.5, "labels": {"still": 1, "walking": 1}}
    assert out["walking"] == {"right": 1.0, "labels": {"walking": 1}}
