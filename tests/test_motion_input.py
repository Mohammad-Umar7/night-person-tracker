import cv2
import numpy as np

from nightwatch.motion_input import MotionMap, PhotoHSV, camera_shift, median_of, stack


def scene(x=None, base=12, person=7, size=(120, 160)):
    """A very dark, slightly noisy scene, with somebody even darker at column x."""
    rng = np.random.default_rng(0 if x is None else x)
    im = np.full((*size, 3), base, np.float32) + rng.normal(0, 0.7, (*size, 3))
    if x is not None:
        im[30:90, x:x + 20] -= base - person
    return np.clip(im, 0, 255).astype(np.uint8)


def test_fast_median_matches_numpy():
    frames = np.random.default_rng(0).normal(size=(7, 20, 30)).astype(np.float32)
    assert np.allclose(median_of(frames), np.median(frames, axis=0))
    assert np.allclose(median_of(frames[:1]), frames[0])


def test_a_dark_person_stands_out_after_moving():
    m = MotionMap()
    for _ in range(5):
        m(scene())
    out = m(scene(x=60))
    assert out[40:80, 64:76].mean() > 4 * max(out[:, :40].mean(), 1)


def test_first_frame_and_moved_camera_give_an_empty_map():
    m = MotionMap()
    assert m(scene()).max() == 0
    assert m(scene(base=60)).max() == 0


def test_channels_are_rgb_then_motion():
    bgr = np.zeros((4, 4, 3), np.uint8)
    bgr[..., 2] = 200
    out = stack(bgr, np.full((4, 4), 9, np.uint8))
    assert out[0, 0].tolist() == [200, 0, 0, 9]


def test_brightness_changes_leave_motion_alone():
    np.random.seed(0)
    im = np.dstack([np.full((16, 16, 3), 80, np.uint8), np.full((16, 16), 50, np.uint8)])
    out = PhotoHSV(0, 0, 0.9).apply_image({"img": im.copy()})["img"]
    assert (out[..., 3] == 50).all() and out[..., 0].mean() != 80


def test_video_keeps_one_background_frame_per_second():
    m = MotionMap(every=1.0)
    for k in range(75):  # three seconds at 25 frames per second
        m(scene(), k / 25)
    assert len(m.past) == 3


def street(shift=0):
    """A textured dark street, optionally seen by a camera that moved sideways."""
    big = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (240, 400)), (0, 0), 3)
    return 15 + 25 * big[:, 40 + shift:360 + shift]


def grey3(im):
    return np.clip(np.dstack([im] * 3), 0, 255).astype(np.uint8)


def test_signed_map_survives_headlights_and_still_shows_people():
    dark = street()
    yy, xx = np.mgrid[0:240, 0:320]
    lit = dark * (1 + 5 * np.exp(-((xx - 230) ** 2 + (yy - 120) ** 2) / (2 * 90**2)))
    lit[90:150, 60:80] = 4  # a dark figure walks in, away from the light
    strength = {}
    for style in ("plain", "signed"):
        m = MotionMap(style=style)
        for _ in range(4):
            m(grey3(dark))
        strength[style] = np.abs(m(grey3(lit)).astype(int) - m.empty)
    road, person = np.s_[90:150, 200:260], np.s_[90:150, 60:80]
    assert strength["plain"].max() == 0  # wiped: the light is mistaken for a moving camera
    assert strength["signed"][person].mean() > 2.5 * strength["signed"][road].mean()


def test_small_camera_shake_is_lined_up():
    x, y, _ = camera_shift(np.float32(street()), np.float32(street(shift=6)))
    assert abs(x + 6) < 0.5 and abs(y) < 0.5
    m = MotionMap(style="signed")
    for _ in range(4):
        m(grey3(street()))
    shaken = np.abs(m(grey3(street(shift=6))).astype(int) - 128)[:, 20:-20]
    assert len(m.past) == 5 and shaken.mean() < 12


def test_bigger_pictures_give_a_similar_map():
    rng = np.random.default_rng(2)
    base = 20 + 30 * cv2.GaussianBlur(rng.normal(0, 1, (512, 640)), (0, 0), 4)
    walked = base.copy()
    walked[200:320, 300:345] = 6
    maps = []
    for width in (640, 960):
        m = MotionMap(style="signed")
        for im in (base, base, base, walked):
            out = m(cv2.resize(grey3(im), (width, width * 4 // 5)))
        maps.append(cv2.resize(out, (640, 512)).astype(int))
    assert np.abs(maps[0] - maps[1])[190:330, 290:355].mean() < 8
