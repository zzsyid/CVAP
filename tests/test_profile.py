import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image

from profiling_mvp.runner_v2 import run_profile_v2
from scripts.pair_scores import pair_scores
from cvap.__main__ import read_scores


class ProfileTest(unittest.TestCase):
    def test_generated_media(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for label in (0, 1):
                clip = root / f"clip-{label}"
                clip.mkdir()
                for i in range(3):
                    pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(clip / f"{i}.png")
                sf.write(clip / "audio.wav", rng.normal(0, 0.1, 16000), 16000)
                rows.append(dict(clip_id=clip.name, label=label, path=str(clip)))
            manifest = root / "manifest.csv"
            pd.DataFrame(rows).to_csv(manifest, index=False)
            for family, name in [("audio", "audio.yaml"),
                                 ("visual", "cvap_threshold_sensitivity_fp32.yaml")]:
                run_profile_v2(str(manifest), str(configs / name), str(root / family))
                results = pd.read_csv(root / family / "results.csv")
                paired = pair_scores(results, family, "medium")
                paired.to_csv(root / "scores.csv", index=False)
                self.assertEqual(len(read_scores(root / "scores.csv", True)), 2)
                with self.assertRaises(ValueError):
                    pair_scores(results.drop(results.index[results.tier.eq("medium")][0]),
                                family, "medium")


if __name__ == "__main__":
    unittest.main()
