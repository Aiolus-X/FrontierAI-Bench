import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TASK_DIR / "baseline"), str(TASK_DIR / "evaluator")]
from model import build_model
from score import MANIFEST, TASK, compare_baselines, decoder_paths, image_ids, summarize


class ImageFittingTests(unittest.TestCase):
    def test_decoder_parameter_counts_and_export(self):
        coords = torch.tensor([[-0.8, 0.3], [0.2, 0.7]])
        for method in ("finer", "siren", "pe"):
            with self.subTest(method=method):
                model = build_model(method).eval()
                count = sum(p.numel() for p in model.parameters())
                self.assertEqual(
                    count, TASK["baselines"][method]["parameters_per_image"]
                )
                torch.testing.assert_close(
                    torch.jit.script(model)(coords), model(coords)
                )

    def test_pe_feature_order(self):
        model = build_model("pe").eval()
        coords = torch.tensor([[-0.8, 0.3], [0.2, 0.7]])
        features = [coords]
        for k in range(10):
            features.extend([(2**k * coords).sin(), (2**k * coords).cos()])
        torch.testing.assert_close(
            model(coords), model.layers(torch.cat(features, dim=1))
        )

    def test_official_population_and_equal_image_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("dev", "test"):
                (root / split).mkdir()
                for i in image_ids(split):
                    (root / split / f"{i}.pt").touch()
            self.assertEqual(set(decoder_paths(root, "all")), set(MANIFEST["sha256"]))
            (root / "dev/00.pt").unlink()
            with self.assertRaises(ValueError):
                decoder_paths(root, "all")
        base = {"ssim": 1, "fit_seconds": 1, "parameters": 1, "peak_memory_mib": 1}
        rows = [dict(base, psnr_db=v) for v in [8] * 4 + [24] * 12]
        self.assertEqual(summarize(rows, "all")["mean"]["psnr_db"], 20)
        with self.assertRaises(ValueError):
            summarize([rows[0], {**rows[1], "method": "pe"}], "all")

    def test_compare_to_best_measured_baseline(self):
        entries = {
            "first": {"score": 31},
            "best": {"score": 38},
            "pending": {"score": None},
        }
        with patch.dict(TASK, {"baselines": entries}):
            self.assertEqual(compare_baselines(32)["reference_method"], "best")
            self.assertFalse(compare_baselines(38)["beats_reference"])
            self.assertTrue(compare_baselines(38.01)["beats_reference"])


if __name__ == "__main__":
    unittest.main()
