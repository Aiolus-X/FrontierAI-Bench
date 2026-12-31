"""Create private training configs without changing tracked upstream files."""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.pcn import RAW, REPO, categories


def configure(repo, raw):
    categories(repo / "data/PCN/PCN.json")
    if "%" in str(raw):
        raise ValueError("Use a PCN_ROOT without '%' in its path")
    cfg = repo / "cfgs"
    out = cfg / "FrontierPCN"
    out.mkdir(exist_ok=True)
    data = yaml.safe_load((cfg / "dataset_configs/PCN.yaml").read_text())
    data["PARTIAL_POINTS_PATH"] = str(raw / "%s/partial/%s/%s/%02d.pcd")
    data["COMPLETE_POINTS_PATH"] = str(raw / "%s/complete/%s/%s.pcd")
    (out / "PCN.yaml").write_text(yaml.safe_dump(data))
    train = yaml.safe_load((cfg / "PCN_models/Hyper_PCN.yaml").read_text())
    if train["max_epoch"] != 420 or train["total_bs"] != 32:
        raise ValueError("Unexpected upstream PCN recipe")
    # Training is allowed to see only train/val. Test inference is a separate process.
    for name in ("train", "val", "test"):
        split = train["dataset"][name]
        split["_base_"] = "cfgs/FrontierPCN/PCN.yaml"
        split["others"]["subset"] = "train" if name == "train" else "val"
    (out / "Hyper_PCN.yaml").write_text(yaml.safe_dump(train, sort_keys=False))


if __name__ == "__main__":
    configure(REPO, RAW)
