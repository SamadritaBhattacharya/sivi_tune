"""Simulated bad audio for testing."""
import numpy as np

SAMPLE_RATE = 16000


def add_noise(audio, snr_db, seed):
    """Add pink noise, a rough stand-in for fan or traffic noise, at a fixed signal-to-noise ratio."""
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(len(audio)))
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    spectrum[0] = 0
    noise = np.fft.irfft(spectrum, n=len(audio))
    noise *= np.sqrt(np.mean(audio**2) / (np.mean(noise**2) + 1e-12) / 10 ** (snr_db / 10))
    mixed = audio + noise
    return (mixed / max(1.0, np.abs(mixed).max())).astype(np.float32)


def phone_quality(audio):
    """Drop to 8 kHz and back, which removes everything above 4 kHz."""
    import librosa

    low = librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=8000)
    return librosa.util.fix_length(librosa.resample(low, orig_sr=8000, target_sr=SAMPLE_RATE), size=len(audio))
