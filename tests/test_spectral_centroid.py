import unittest

import numpy as np

from profiling_mvp.metrics import spectral_centroid
from profiling_mvp.stress import fft_lowpass


class SpectralCentroidTest(unittest.TestCase):
    def test_nyquist_fft_round_trip_is_stable(self) -> None:
        sample_rate = 16_000
        time = np.arange(sample_rate * 2, dtype=np.float64) / sample_rate
        active = np.sin(2 * np.pi * 900 * time[:sample_rate])
        waveform = np.concatenate([active, np.zeros(sample_rate)]).astype(np.float32)
        round_trip = fft_lowpass(waveform, sample_rate, sample_rate / 2)

        before = spectral_centroid(waveform, sample_rate)
        after = spectral_centroid(round_trip, sample_rate)

        self.assertAlmostEqual(before, after, places=3)

    def test_lowpass_reduces_centroid(self) -> None:
        sample_rate = 16_000
        time = np.arange(sample_rate * 2, dtype=np.float64) / sample_rate
        waveform = (
            np.sin(2 * np.pi * 900 * time)
            + 0.8 * np.sin(2 * np.pi * 6200 * time)
        ).astype(np.float32)
        filtered = fft_lowpass(waveform, sample_rate, 5500)

        before = spectral_centroid(waveform, sample_rate)
        after = spectral_centroid(filtered, sample_rate)

        self.assertLess(after, before - 1000.0)


if __name__ == "__main__":
    unittest.main()
