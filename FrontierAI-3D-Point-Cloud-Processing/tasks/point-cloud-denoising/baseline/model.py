"""Adapter for the pinned upstream model. No access to private references."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".cache/upstream"
DATA = ROOT / "data/prepared"


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "infer"))
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".cache/asdn/last.ckpt")
    parser.add_argument("--dev", action="store_true", help="36 train / 4 validation")
    parser.add_argument("--epochs", type=int, default=800)
    args = parser.parse_args()
    if args.epochs not in range(5, 801, 5):
        parser.error("epochs must be a multiple of 5, up to 800")
    args.checkpoint = (ROOT / args.checkpoint).resolve()
    args.result_dir = (ROOT / args.result_dir).resolve()
    return args


def train(args):
    from argparse import Namespace
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.strategies import DDPStrategy
    from torch.utils.data import ConcatDataset
    from models import denoiseCD

    # The released loader names the validation split 'test'. Only expose data
    # under pointclouds/train and pointclouds/val, both derived from training.
    original = denoiseCD.PointCloudDataset

    def dataset(split, **kw):
        if split == "test":
            return original(split="val", **kw)
        training = original(split="train", **kw)
        if args.dev:
            return training
        return ConcatDataset([training, original(split="val", **kw)])

    denoiseCD.PointCloudDataset = dataset
    cfg = Namespace(dataset="PUNet", dataset_root=str(DATA),
                    resolutions=["10000_poisson", "30000_poisson", "50000_poisson"],
                    noise_min=.005, noise_max=.02, val_noise=.015,
                    train_batch_size=24, val_batch_size=2, aug_rotate=True,
                    patch_size=1000, patch_ratio=1.2, patches_per_shape_per_epoch=1000,
                    lr=5e-4, sched_patience=2, sched_factor=.5, min_lr=1e-9)
    out = args.checkpoint.parent
    if args.checkpoint.name != "last.ckpt" or args.checkpoint.exists():
        raise ValueError("Training expects a fresh path ending in last.ckpt")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(dirpath=out, monitor="val_loss", mode="min",
                                 save_top_k=int(args.dev), save_last=True,
                                 filename="best", save_on_train_epoch_end=False,
                                 every_n_epochs=5, enable_version_counter=False)
    trainer = pl.Trainer(default_root_dir=out, max_epochs=args.epochs, devices=2,
                         strategy=DDPStrategy(find_unused_parameters=True),
                         accelerator="gpu", precision="16-mixed",
                         check_val_every_n_epoch=5, callbacks=[checkpoint])
    trainer.fit(denoiseCD.DenoiseNetCD(cfg))


def infer(args):
    from infer import predict, load_model
    model = load_model(args.checkpoint, SRC)
    paths = sorted((DATA / "inputs").glob("*.xyz"))
    if len(paths) != 120:
        raise ValueError("Expected all 120 blind inputs")
    args.result_dir.mkdir(exist_ok=True, parents=True)
    import shutil
    for name in ("model.pt", "infer.py"):
        if (args.result_dir / name).exists() or (args.result_dir / name).is_symlink():
            raise FileExistsError("Use a fresh result directory")
    for path in paths:
        predict(model, path, args.result_dir / path.name)
    shutil.copyfile(args.checkpoint, args.result_dir / "model.pt")
    shutil.copyfile(ROOT / "baseline/infer.py", args.result_dir / "infer.py")


if __name__ == "__main__":
    args = arguments()
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)  # Classify reads pretrained/classify.ckpt relative to CWD.
    import pytorch_lightning as pl
    pl.seed_everything(2024, workers=True)
    (train if args.action == "train" else infer)(args)
