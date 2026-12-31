import pytest

from nightwatch.evaluate import scene_subset


def make(tmp_path, suffix=".jpg", extra=""):
    folder = tmp_path / "images" / "test"
    folder.mkdir(parents=True)
    for name in ("190001", "200001", "200002", "240001"):
        (folder / f"{name}{suffix}").touch()
    data = tmp_path / "data.yaml"
    data.write_text(f"path: {tmp_path.as_posix()}\ntrain: images/train\nval: images/val\n"
                    f"test: images/test\nnames:\n  0: person\n{extra}")
    return data


def test_subset_lists_only_the_requested_scenes(tmp_path):
    out = scene_subset(make(tmp_path), "test", ("20", "24"))
    listed = (tmp_path / "test_20-24.txt").read_text().splitlines()
    assert [line[-10:-4] for line in listed] == ["200001", "200002", "240001"]
    assert "test: test_20-24.txt" in out.read_text()


def test_subset_keeps_the_movement_channel(tmp_path):
    out = scene_subset(make(tmp_path, ".png", "channels: 4\nmotion: signed\n"), "test", ("20",))
    lines = out.read_text().splitlines()
    assert len((tmp_path / "test_20.txt").read_text().splitlines()) == 2
    assert "channels: 4" in lines and "motion: signed" in lines and "  0: person" in lines
    assert sum(k.startswith("test:") for k in lines) == 1


def test_unknown_scene_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        scene_subset(make(tmp_path), "test", ("99",))
