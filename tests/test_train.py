import pytest

from nightwatch.motion_input import MotionTrainer
from nightwatch.train import read_overrides, trainer_for


def test_only_four_channel_models_get_the_motion_trainer():
    assert trainer_for(3) == {}
    assert trainer_for(4)["trainer"] is MotionTrainer


def test_settings_keep_their_types():
    got = read_overrides(["close_mosaic=0", "lr0=1.4e-4", "cos_lr=false", "val=false"])
    assert got == {"close_mosaic": 0, "lr0": 1.4e-4, "cos_lr": False, "val": False}
    assert isinstance(got["close_mosaic"], int)


def test_misspelled_setting_is_refused():
    with pytest.raises(ValueError, match="close_mosiac"):
        read_overrides(["close_mosiac=0"])
