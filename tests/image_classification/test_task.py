import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

TASK = Path(__file__).resolve().parents[2] / "image-classification"
sys.path[:0] = [str(TASK / "baseline"), str(TASK / "evaluator")]
import data_prepare
import score
import train
from model import eval_transform, predict


class ImageClassificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_prepare_disjoint_and_order_independent(self):
        counts = {"n00000001": 54}
        for reverse in (False, True):
            for split, size in [("train", 54), ("val", 50)]:
                for part in range(1, 6):
                    path = self.root / f"imagenet100_cmc_{split}_part{part:02}.zip"
                    with ZipFile(path, "w") as archive:
                        if part == 1:
                            order = list(range(size))
                            for i in reversed(order) if reverse else order:
                                name = f"{split}/n00000001/{i:06}.jpg"
                                archive.writestr(name, name.encode())
            output = self.root / str(reverse)
            data_prepare.prepare(self.root, output, counts)
            train_images = {p.name for p in (output / "train").rglob("*.jpg")}
            val_images = {p.name for p in (output / "val").rglob("*.jpg")}
            self.assertEqual((len(train_images), len(val_images)), (4, 50))
            self.assertTrue(train_images.isdisjoint(val_images))
            self.assertEqual(
                sorted(p.read_bytes() for p in (output / "test").rglob("*.jpg")),
                [f"val/n00000001/{i:06}.jpg".encode() for i in range(50)],
            )
        for split in ("train", "val"):
            self.assertEqual(
                sorted(p.name for p in (self.root / "True" / split).rglob("*.jpg")),
                sorted(p.name for p in (self.root / "False" / split).rglob("*.jpg")),
            )
        with self.assertRaises(FileExistsError):
            data_prepare.prepare(self.root, output, counts)
        (self.root / "imagenet100_cmc_val_part05.zip").unlink()
        failed = self.root / "incomplete"
        with self.assertRaises(FileNotFoundError):
            data_prepare.prepare(self.root, failed, counts)
        self.assertFalse(failed.exists())

    def test_top1_across_uneven_batches(self):
        logits = torch.tensor([[2.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        dataset = TensorDataset(logits, torch.tensor([0, 0, 0]))
        self.assertEqual(
            score.evaluate(nn.Identity(), DataLoader(dataset, batch_size=2), "cpu"),
            {"accuracy": 2 / 3, "correct": 2, "total": 3},
        )
        logits[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            score.evaluate(nn.Identity(), DataLoader(dataset), "cpu")

    def test_training_bundle_and_independent_inference(self):
        classes = sorted(json.loads((TASK / "data/train_counts.json").read_text()))
        inputs = torch.zeros(3, 3, 96, 96)
        dataset = TensorDataset(inputs, torch.tensor([0, 1, 2]))
        dataset.classes = classes
        args = Namespace(
            epochs=1,
            seed=42,
            workers=0,
            device="cpu",
            batch_size=2,
            result_dir=self.root,
        )
        train.fit(args, {"timeout_seconds": 600, "cpu": 2}, dataset, dataset)
        checkpoint = self.root / "model.pt"
        self.assertEqual(
            (self.root / "infer.py").read_bytes(),
            (TASK / "baseline/model.py").read_bytes(),
        )
        model = score.load_submission(checkpoint, classes)
        image = self.root / "sample.png"
        Image.new("L", (102, 87), 135).save(image)
        with Image.open(image) as source, torch.inference_mode():
            index = (
                model(eval_transform()(source.convert("RGB")).unsqueeze(0))
                .argmax(1)
                .item()
            )
        self.assertEqual(
            predict(checkpoint, image), {"class_index": index, "wnid": classes[index]}
        )
        with self.assertRaisesRegex(ValueError, "ordered"):
            score.load_submission(checkpoint, classes[::-1])
        with self.assertRaises(FileExistsError):
            train.fit(args, {"timeout_seconds": 600, "cpu": 2}, dataset, dataset)

    def test_budget_cutoff_keeps_trained_weights_without_partial_val_score(self):
        dataset = TensorDataset(torch.zeros(2, 3, 96, 96), torch.tensor([0, 1]))
        dataset.classes = sorted(
            json.loads((TASK / "data/train_counts.json").read_text())
        )
        args = Namespace(
            epochs=2,
            seed=1,
            workers=0,
            device="cpu",
            batch_size=2,
            result_dir=self.root,
        )
        with patch.object(train, "accuracy", return_value=None):
            train.fit(args, {"timeout_seconds": 600, "cpu": 2}, dataset, dataset)
        bundle = torch.load(self.root / "model.pt", weights_only=True)
        self.assertEqual(bundle["updates"], 1)
        self.assertIsNone(bundle["val_accuracy"])
        self.assertEqual(bundle["state_dict"]["bn1.num_batches_tracked"].item(), 1)

    def test_incomplete_test_set_and_epoch_limit(self):
        directory = self.root / "n01558993"
        directory.mkdir()
        Image.new("RGB", (16, 16)).save(directory / "one.jpg")
        classes = sorted(json.loads((TASK / "data/train_counts.json").read_text()))
        with self.assertRaisesRegex(ValueError, "50 images"):
            score.test_images(self.root, classes)
        command = subprocess.run(
            [TASK / "baseline/run.sh", "--epochs", "11"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(command.returncode, 2)
        self.assertIn("--epochs must be in", command.stderr)


if __name__ == "__main__":
    unittest.main()
