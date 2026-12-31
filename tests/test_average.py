import pytest
import torch

from nightwatch.average import average, average_states, last_passes


def test_mean_of_weights_and_last_counter():
    a = {"w": torch.tensor([0.0, 2.0]), "seen": torch.tensor(5)}
    b = {"w": torch.tensor([4.0, 2.0]), "seen": torch.tensor(9)}
    got = average_states([a, b])
    assert got["w"].tolist() == [2.0, 2.0] and got["seen"].item() == 9


def test_different_models_are_refused():
    with pytest.raises(ValueError, match="same model"):
        average_states([{"w": torch.zeros(2)}, {"w": torch.zeros(3)}])


def test_passes_are_ordered_by_number_not_by_name(tmp_path):
    for n in (2, 9, 10, 11):
        (tmp_path / f"epoch{n}.pt").touch()
    (tmp_path / "best.pt").touch()
    assert [p.stem for p in last_passes(tmp_path, 3)] == ["epoch9", "epoch10", "epoch11"]
    with pytest.raises(ValueError, match="4 saved"):
        last_passes(tmp_path, 5)


def test_saved_average_has_no_training_leftovers(tmp_path):
    for n, v in enumerate((1.0, 3.0)):
        m = torch.nn.Linear(2, 1)
        torch.nn.init.constant_(m.weight, v)
        m.motion = "signed"
        torch.save({"model": None, "ema": m, "optimizer": {"big": 1}, "epoch": n}, tmp_path / f"epoch{n}.pt")
    average(last_passes(tmp_path, 2), tmp_path / "mean.pt")
    got = torch.load(tmp_path / "mean.pt", weights_only=False)
    assert got["model"].weight.float().tolist() == [[2.0, 2.0]] and got["model"].motion == "signed"
    assert got["optimizer"] is None and got["ema"] is None
