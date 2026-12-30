import numpy as np

from nightwatch.motion_input import MotionMap, PhotoHSV, median_of, stack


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
