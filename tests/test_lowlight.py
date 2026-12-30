import numpy as np

from nightwatch.lowlight import TemporalDenoiser, brighten, brightness, simulate_dark


def test_dark_frame_gets_brighter_and_bright_frame_is_untouched():
    dark, bright = np.full((40, 40, 3), 20, np.uint8), np.full((40, 40, 3), 150, np.uint8)
    assert brightness(brighten(dark)) > 50
    assert brighten(bright) is bright


def test_black_frame_does_not_crash():
    assert brighten(np.zeros((8, 8, 3), np.uint8)).max() == 0


def test_denoiser_reduces_noise_in_a_still_scene():
    rng, clean = np.random.default_rng(0), np.full((80, 80, 3), 40.0)
    noisy = [np.clip(clean + rng.normal(0, 6, clean.shape), 0, 255).astype(np.uint8) for _ in range(30)]
    d = TemporalDenoiser()
    out = [d(f) for f in noisy][-1]
    assert out.std() < noisy[-1].std() * 0.6


def test_denoiser_leaves_no_ghost_of_a_moving_person():
    d = TemporalDenoiser()
    a, b = np.full((80, 80, 3), 30, np.uint8), np.full((80, 80, 3), 30, np.uint8)
    a[20:60, 5:25] = 120
    b[20:60, 50:70] = 120
    for _ in range(10):
        d(a)
    out = d(b)
    assert abs(int(out[40, 15, 0]) - 30) <= 3
    assert abs(int(out[40, 60, 0]) - 120) <= 3


def test_simulated_darkness_is_darker_and_noisier():
    rng = np.random.default_rng(0)
    frame = np.full((60, 60, 3), 130, np.uint8)
    dark = simulate_dark(frame, 25, rng)
    assert abs(brightness(dark) - 25) < 6
    assert dark.std() > 1


def test_simulated_darkness_never_brightens():
    frame = np.full((60, 60, 3), 20, np.uint8)
    assert brightness(simulate_dark(frame, 90, np.random.default_rng(0))) < 25
