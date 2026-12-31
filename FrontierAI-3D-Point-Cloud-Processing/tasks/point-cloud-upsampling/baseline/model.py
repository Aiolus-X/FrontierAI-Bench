"""Adapter for the pinned upstream model. No access to private references."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".cache/upstream"
DATA = ROOT / "data/prepared"


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "infer"))
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".cache/pdans/model.pkl")
    parser.add_argument("--epochs", type=int, default=350)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 350:
        parser.error("--epochs must be between 1 and 350")
    return args


def train(args, model, config, diffusion):
    import torch
    from dataset import get_dataloader
    from util import training_loss
    if args.checkpoint.exists():
        raise FileExistsError("Use a fresh checkpoint path")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    cfg = config["pu1k_dataset_config"]
    cfg.update(data_dir=str(DATA), batch_size=12, R=4, num_workers=4)
    loader = get_dataloader(cfg, phase="train")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["train_config"]["learning_rate"])
    criterion = torch.nn.MSELoss()
    model.train()
    for epoch in range(1, args.epochs + 1):
        for item in loader:
            x = item["complete"].cuda().float()
            condition = item["partial"].cuda().float()
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, criterion, x, diffusion,
                                 label=item["label"].cuda(), condition=condition)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
        print(f"epoch {epoch}: final batch loss {loss.item():.7f}", flush=True)
        if epoch % 10 == 0 or epoch == args.epochs:
            tmp = args.checkpoint.with_suffix(".tmp")
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict()}, tmp)
            os.replace(tmp, args.checkpoint)


def infer(args):
    from infer import predict, load_model
    model = load_model(args.checkpoint, SRC)
    paths = sorted((DATA / "inputs").glob("*.xyz"))
    if len(paths) != 127:
        raise ValueError("Expected 127 official PU1K inputs")
    args.result_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    for name in ("model.pt", "infer.py"):
        if (args.result_dir / name).exists() or (args.result_dir / name).is_symlink():
            raise FileExistsError("Use a fresh result directory")
    for path in paths:
        predict(model, path, args.result_dir / path.name)
    shutil.copyfile(args.checkpoint, args.result_dir / "model.pt")
    shutil.copyfile(ROOT / "baseline/infer.py", args.result_dir / "infer.py")


if __name__ == "__main__":
    from infer import construct
    args = arguments()
    if args.action == "train":
        train(args, *construct(SRC))
    else:
        infer(args)
