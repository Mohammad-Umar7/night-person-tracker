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
    scene = sorted(VAL_SCENES)[0]
    assert split_of("train", scene + "0001") == split_of("train", scene + "0400") == "val"
    assert split_of("train", "010001") == "train"
    assert split_of("test", "190001") == "test"
