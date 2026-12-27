import numpy as np
import pytest

from sivi_stt.effects import add_noise, phone_quality

RATE = 16000
TONE = (0.1 * np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE)).astype("float32")


@pytest.mark.parametrize("snr", [0, 10, 20])
def test_noise_has_requested_level(snr):
    noise = add_noise(TONE, snr, seed=1) - TONE
    assert 10 * np.log10(np.mean(TONE**2) / np.mean(noise**2)) == pytest.approx(snr, abs=0.1)


def test_noise_is_repeatable_and_seeded():
    assert np.array_equal(add_noise(TONE, 10, seed=1), add_noise(TONE, 10, seed=1))
    assert not np.array_equal(add_noise(TONE, 10, seed=1), add_noise(TONE, 10, seed=2))


def test_noise_on_silence_does_not_crash():
    assert np.isfinite(add_noise(np.zeros(RATE, "float32"), 10, seed=1)).all()


def test_noise_never_exceeds_audio_range():
    assert np.abs(add_noise(TONE * 9.9, 0, seed=1)).max() <= 1.0


def test_phone_quality_removes_high_frequencies_and_keeps_length():
    high = (0.1 * np.sin(2 * np.pi * 6000 * np.arange(RATE) / RATE)).astype("float32")
    assert len(phone_quality(TONE)) == RATE
    assert np.std(phone_quality(high)) < 0.05 * np.std(high)
    assert np.std(phone_quality(TONE)) == pytest.approx(np.std(TONE), rel=0.05)
