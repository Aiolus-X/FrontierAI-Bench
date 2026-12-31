"""One pair at a time, using the installed R² package and a task checkpoint."""
import argparse
from pathlib import Path

import numpy as np

from r2_adapter import Predictor
from predict import points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("model.pt"))
    parser.add_argument("--r2-dir", type=Path, default=Path("env/R2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictor = Predictor(args.r2_dir, args.checkpoint)
    predictor.reset()
    transform = predictor(points(args.source), points(args.target))
    np.save(args.output, transform, allow_pickle=False)


if __name__ == "__main__":
    main()
