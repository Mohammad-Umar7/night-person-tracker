import numpy as np
import pytest

from nightwatch.mot import iou_matrix, score

A, B, FAR = (0, 0, 10, 20), (30, 0, 40, 20), (200, 200, 210, 220)


def test_iou():
    m = iou_matrix([A], [A, (5, 0, 15, 20), B])
    assert np.allclose(m, [[1, 1 / 3, 0]])


def test_perfect_tracking():
    truth = {f: [(1, True, A), (2, True, B)] for f in range(10)}
    s = score(truth, {f: [(8, A), (9, B)] for f in range(10)})
    assert (s["MOTA"], s["IDF1"], s["id_switches"]) == (1, 1, 0)


def test_id_change_halfway_costs_one_switch_and_half_the_identity():
    truth = {f: [(1, True, A)] for f in range(10)}
    s = score(truth, {f: [(5 if f < 5 else 6, A)] for f in range(10)})
    assert s["id_switches"] == 1
    assert s["MOTA"] == pytest.approx(0.9)
    assert s["IDF1"] == pytest.approx(0.5)


def test_missed_and_false_boxes():
    truth = {f: [(1, True, A)] for f in range(4)}
    s = score(truth, {0: [(1, A)], 1: [(1, A), (2, FAR)]})
    assert s["recall"] == 0.5 and s["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["MOTA"] == pytest.approx(1 - 3 / 4)


def test_detection_on_an_ignored_object_is_not_counted():
    truth = {0: [(1, True, A), (2, False, B)]}
    s = score(truth, {0: [(1, A), (2, B)]})
    assert s["MOTA"] == 1 and s["precision"] == 1


def test_no_detections_at_all():
    s = score({0: [(1, True, A)]}, {})
    assert (s["MOTA"], s["IDF1"], s["recall"]) == (0, 0, 0)
