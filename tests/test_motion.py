import numpy as np
import pytest

from nightwatch.motion import RUNNING, STILL, WALKING, MotionAnalyzer


def walk(speed, height=100, seconds=3, fps=25, jitter=0.0):
    """Move one person sideways at `speed` body heights per second."""
    rng, m = np.random.default_rng(1), MotionAnalyzer()
    for k in range(int(seconds * fps)):
        t = k / fps
        x, n = 50 + speed * height * t, rng.normal(0, jitter * height, 4)
        tr = m.update(t, [7], [(x + n[0], 200 + n[1], x + height * 0.4 + n[2], 200 + height + n[3])])[7]
    return tr


@pytest.mark.parametrize("speed,state", [(0.0, STILL), (0.2, WALKING), (0.8, WALKING), (2.5, RUNNING)])
@pytest.mark.parametrize("height", [30, 100, 400])
def test_state_does_not_depend_on_distance(speed, state, height):
    tr = walk(speed, height)
    assert tr.state == state
    assert tr.speed == pytest.approx(speed, abs=0.05)


def test_box_jitter_does_not_look_like_walking():
    assert walk(0.0, jitter=0.02).state == STILL


def test_old_tracks_are_forgotten():
    m = MotionAnalyzer(forget=1.0)
    m.update(0.0, [1], [(0, 0, 10, 20)])
    m.update(2.0, [2], [(0, 0, 10, 20)])
    assert set(m.tracks) == {2}
