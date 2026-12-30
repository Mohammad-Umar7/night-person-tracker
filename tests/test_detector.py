from types import SimpleNamespace

import pytest

from nightwatch.detector import person_class, trained_size


@pytest.mark.parametrize("saved, size", [({"imgsz": 960}, 960), ({"imgsz": [768, 960]}, 960), ({}, 640)])
def test_model_runs_at_the_size_it_was_trained_on(saved, size):
    assert trained_size(SimpleNamespace(overrides=saved)) == size


def test_person_class_is_found_by_name():
    assert person_class({0: "car", 3: "person"}) == 3
    with pytest.raises(ValueError):
        person_class({0: "car"})
