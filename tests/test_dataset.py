import pytest

from nightwatch.dataset import VAL_SCENES, split_of, voc_to_yolo

XML = """<annotation><size><width>200</width><height>100</height></size>{}</annotation>"""
OBJ = "<object><name>{}</name><bndbox><xmin>{}</xmin><ymin>{}</ymin><xmax>{}</xmax><ymax>{}</ymax></bndbox></object>"


def test_box_is_centred_and_relative():
    assert voc_to_yolo(XML.format(OBJ.format("person", 50, 20, 150, 80))) == [(0.5, 0.5, 0.5, 0.6)]


def test_box_outside_the_image_is_clipped():
    (cx, cy, w, h), = voc_to_yolo(XML.format(OBJ.format("person", -20, 0, 100, 120)))
    assert (cx, cy, w, h) == (0.25, 0.5, 0.5, 1.0)


def test_other_classes_and_empty_boxes_are_dropped():
    xml = XML.format(OBJ.format("car", 0, 0, 50, 50) + OBJ.format("person", 10, 10, 10, 40))
    assert voc_to_yolo(xml) == []


def test_missing_size_is_an_error():
    with pytest.raises(ValueError):
        voc_to_yolo(XML.replace("200", "0").format(""))


def test_validation_uses_whole_scenes():
    scene = min(VAL_SCENES)
    assert split_of("train", scene + "0001") == split_of("train", scene + "0400") == "val"
    assert split_of("train", "010001") == "train"
    assert split_of("test", "190001") == "test"


def test_fold_holds_out_whole_scenes_and_never_touches_test(tmp_path):
    from nightwatch.dataset import make_fold

    for part, stems in {"train": ["030001", "030002", "040001"], "val": ["050001"], "test": ["190001"]}.items():
        (tmp_path / "images" / part).mkdir(parents=True)
        for s in stems:
            (tmp_path / "images" / part / f"{s}.png").touch()
    (tmp_path / "data.yaml").write_text("path: x\ntrain: a\nval: b\ntest: c\nnames:\n  0: person\nchannels: 4\n")
    text = make_fold(tmp_path, ("03",), "fold_b").read_text()
    val = (tmp_path / "fold_b_val.txt").read_text()
    train = (tmp_path / "fold_b_train.txt").read_text()
    assert val.count("/03") == 2 and "/03" not in train
    assert "050001" in train and "190001" not in train + val
    assert "channels: 4" in text and "test:" not in text

    make_fold(tmp_path, (), "everything")
    train = (tmp_path / "everything_train.txt").read_text()
    assert train.count("\n") == 4 and "190001" not in train
