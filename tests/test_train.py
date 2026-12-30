from nightwatch.motion_input import MotionTrainer
from nightwatch.train import trainer_for


def test_only_four_channel_models_get_the_motion_trainer():
    assert trainer_for(3) == {}
    assert trainer_for(4)["trainer"] is MotionTrainer
