"""Prepare an isolated, pinned upstream runner. Never write to the source checkout."""
import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

DATA = Path(os.getenv("PC_DATA", "data/prepared")).resolve()
WORK = Path(os.getenv("PC_WORK", "run")).resolve()
PRED = Path(os.getenv("PC_RESULT", "result")).resolve()/"predictions"
SRC = Path(os.getenv("PC_SRC", "env/upstream")).resolve()
RUN = WORK/"upstream"
PIN = "cba84bddef3c28fc262a134b3d88709f4a164998"


def edit(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError("unrecognized upstream hook: "+old)
    return s.replace(old, new)


def replace_region(s, left, right, new):
    begin = s.index(left)
    end = s.index(right, begin)
    return s[:begin] + new + s[end:]


def write(path, source):
    ast.parse(source, filename=str(path))
    path.write_text(source)


def stage():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(SRC)).decode().strip()
    if head != PIN:
        raise RuntimeError("expected revision "+PIN)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=str(SRC), check=True)
    if SRC in WORK.parents or WORK == SRC:
        raise ValueError("put PC_WORK outside PC_SRC")
    if WORK.exists() or PRED.exists():
        raise FileExistsError("select fresh PC_WORK and PC_RESULT directories")
    WORK.mkdir(parents=True)
    shutil.copytree(str(SRC), str(RUN),
                    ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc",
                                                  "scans", "scannet_train_detection_data"))
    patch(RUN)
    os.environ.update(PYTHONPATH=str(RUN)+os.pathsep+os.environ.get("PYTHONPATH",""),
                      WANDB_MODE="disabled", PC_PRED=str(PRED), PC_RUN=str(WORK))


def launch(args, gpus):
    env = os.environ.copy()
    ids = env.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpus)))).split(",")
    if not all(ids) or len(ids) < gpus:
        raise RuntimeError("insufficient visible devices")
    env["CUDA_VISIBLE_DEVICES"] = ",".join(ids[:gpus])
    subprocess.run([sys.executable]+args, check=True, cwd=str(RUN), env=env)


def patch(root):
    # Register only the requested model. Other backbones import optional sparse ops.
    write(root/"openpoints/models/backbone/__init__.py",
          "from .ptnet import PTSeg, PTSegStacked\n")
    # Keep the training recipe, remove the Area 5 validation and best-epoch search.
    f = root/"main/main_lpfp.py"
    s = f.read_text()
    s = edit(s, "from main.test_utils import write_to_csv, test_s3dis, validate_sphere",
             "from main.test_utils import test_s3dis")
    s = edit(s, "os.system('cp %s %s' % (args.cfg, cfg.run_dir))",
             "__import__('shutil').copy2(args.cfg, cfg.run_dir)")
    s = edit(s, "    cfg.debug = args.debug", """    cfg.debug = args.debug
    cfg.seed = 42
    cfg.root_dir = os.path.join(os.environ['PC_RUN'], 'logs')
    cfg.dataset.common.data_root = os.path.join(os.environ['PC_RUN'], 's3dis')
    cfg.val_freq = cfg.epochs + 1
    cfg.epochs = 100
    cfg.mode = 'train'
    cfg.pretrained_path = None""")
    s = replace_region(s, "    # build dataset", "    train_loader =", """    if os.getenv('PC_WEIGHTS'):
        load_checkpoint(model, pretrained_path=os.environ['PC_WEIGHTS'])
        test_s3dis(model, cfg.dataset.common.test_area, cfg)
        return
""")
    s = replace_region(s, "        if epoch % cfg.val_freq == 0:", "        lr = ", "")
    s = replace_region(s, "    # validate\n", "def train_one_epoch(", "    return True\n\n\n")
    write(f, s)
    f = root/"main/test_utils.py"
    s = f.read_text()
    s = replace_region(s, "        label = torch.from_numpy(cdata[:, 6]", "        colors =", "")
    s = replace_region(s, "            cm.update(all_logits", "    tp, union, count =", """            pred = all_logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
            if pred.shape != (len(cdata),):
                raise RuntimeError('incomplete voxel projection')
            np.save(os.path.join(os.environ['PC_PRED'], item+'.npy'), pred)
    return
""")
    s = s.split("    tp, union, count =")[0]
    write(f, s)


def export_model(path):
    PRED.parent.mkdir(parents=True, exist_ok=True)
    for name, source in [("model.pt",path), ("infer.py",Path(__file__))]:
        with (PRED.parent/name).open("xb") as out, source.open("rb") as src:
            shutil.copyfileobj(src, out)


def main():
    inference = Path(__file__).name == "infer.py"
    stage()
    raw = WORK/"s3dis/raw"
    raw.mkdir(parents=True)
    test = sorted((DATA/"test").glob("Area_5_*.npy"))
    if len(test) != 68:
        raise ValueError("incomplete S3DIS test split")
    args = ["main/main_lpfp.py", "--cfg", "cfgs/lpfp_pcln/lpfp_ptnet_setmodify_t.yaml"]
    os.environ.pop("PC_WEIGHTS", None)
    if inference:
        weights = Path(__file__).resolve().with_name("model.pt")
    else:
        train = sorted((DATA/"train").glob("Area_*.npy"))
        if len(train) != 204 or any(f.name.startswith("Area_5_") for f in train):
            raise ValueError("incomplete S3DIS train split")
        for f in train:
            (raw/f.name).symlink_to(f)
        launch(args, 4)
        weights, = (WORK/"logs").rglob("*_ckpt_latest.pth")
        export_model(weights)
    os.environ["PC_WEIGHTS"] = str(weights)
    PRED.mkdir(parents=True)
    for f in test:
        (raw/f.name).symlink_to(f)
    launch(args, 1)
    if sorted(p.name for p in PRED.glob("*.npy")) != [p.name for p in test]:
        raise ValueError("incomplete LPFP output")


if __name__ == "__main__":
    main()
