import pytest

from nightwatch.evaluate import scene_subset


def test_subset_lists_only_the_requested_scenes(tmp_path):
    folder = tmp_path / "images" / "test"
    folder.mkdir(parents=True)
    for name in ("190001", "200001", "200002", "240001"):
        (folder / f"{name}.jpg").touch()
    out = scene_subset(tmp_path / "data.yaml", "test", ("20", "24"))
    listed = (tmp_path / "test_20-24.txt").read_text().splitlines()
    assert [line[-10:-4] for line in listed] == ["200001", "200002", "240001"]
    assert "test: test_20-24.txt" in out.read_text()


def test_unknown_scene_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        scene_subset(tmp_path / "data.yaml", "test", ("99",))
