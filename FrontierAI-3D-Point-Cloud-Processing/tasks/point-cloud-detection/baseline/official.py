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
PIN = "9062d75fe2c91e5d4a771b5325483fc330a3e827"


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
    # Retain the optimizer and latest checkpoint. Never select a model on val.
    f = root/"main.py"
    s = replace_region(f.read_text(), '        curr_iter = epoch * len(dataloaders["train"])',
                       'def test_model(', '    return\n\n\n')
    s = replace_region(s, '    metrics = ap_calculator.compute_metrics()', 'def main(',
                       '    return\n\n\n')
    s = edit(s, '    datasets, dataset_config = build_dataset(args)',
             """    args.wandb_activate = False
    if args.test_only:
        args.filt_empty = False  # splits frozen before labels were removed
    datasets, dataset_config = build_dataset(args)""")
    write(f, s)

    # Reuse class-wise scoring and NMS, convert camera corners back to depth XYZ.
    f = root/"engine.py"
    s = edit(f.read_text(), "        ap_calculator.step_meter(outputs, batch_data_label)",
             """        import os
        start = ap_calculator.scan_cnt
        ap_calculator.step_meter(outputs, batch_data_label)
        for j, idx in enumerate(batch_data_label['scan_idx'].cpu().reshape(-1).tolist()):
            key = dataset_loader.dataset.scan_names[int(idx)]
            rows = []
            for cls, corners, score in ap_calculator.pred_map_cls.pop(start+j):
                xyz = np.asarray(corners)[:, [0, 2, 1]] * np.array([1., 1., -1.])
                lo, hi = xyz.min(0), xyz.max(0)
                if np.all(hi > lo):
                    rows.append(np.r_[(lo+hi)/2, hi-lo, cls, float(score)])
            boxes = np.asarray(rows, dtype=np.float64).reshape(-1, 8)
            np.save(os.path.join(os.environ['PC_PRED'], key+'.npy'), boxes)""")
    write(f, s)


def export_model(path):
    PRED.parent.mkdir(parents=True, exist_ok=True)
    for name, source in [("model.pt",path), ("infer.py",Path(__file__))]:
        with (PRED.parent/name).open("xb") as out, source.open("rb") as src:
            shutil.copyfileobj(src, out)


def main():
    inference = Path(__file__).name == "infer.py"
    stage()
    inputs = WORK/"scans"
    inputs.mkdir()
    meta = WORK/"metadata"
    meta.mkdir()
    val = (DATA/"scannetv2_val.txt").read_text().split()
    if not val:
        raise ValueError("empty ScanNet val split")
    args = ["main.py", "--dataset_name", "scannet", "--dataset_root_dir", str(inputs),
            "--meta_data_dir", str(meta), "--batchsize_per_gpu", "1",
            "--use_color", "--xyz_color", "--hard_anchor", "--max_epoch", "540",
            "--num_points", "100000", "--voxel_size", "0.01", "--dataset_num_workers", "6",
            "--checkpoint_dir", str(WORK/"ckpts")]
    if inference:
        weights = Path(__file__).resolve().with_name("model.pt")
    else:
        train = (DATA/"scannetv2_train.txt").read_text().split()
        if not train or set(train) & set(val):
            raise ValueError("invalid ScanNet split")
        for f in (DATA/"train").glob("scene*.npy"):
            (inputs/f.name).symlink_to(f)
        shutil.copyfile(DATA/"scannetv2_train.txt", meta/"scannetv2_train.txt")
        # The training builder requires a second loader, never iterated.
        (meta/"scannetv2_val.txt").write_text(train[0]+"\n")
        launch(args + ["--ngpus", "8"], 8)
        weights = WORK/"ckpts/checkpoint.pth"
        export_model(weights)
    PRED.mkdir(parents=True)
    shutil.copyfile(DATA/"scannetv2_val.txt", meta/"scannetv2_val.txt")
    for k in val:
        data = DATA/"test"/(k+".npy")
        (inputs/(k+"_vert.npy")).symlink_to(data)
        n = len(np.load(str(data), mmap_mode="r"))
        for suffix in ["_sem_label", "_ins_label"]:
            np.save(str(inputs/(k+suffix)), np.zeros(n, dtype=np.int64))
        np.save(str(inputs/(k+"_bbox")), np.zeros((0, 7), dtype=np.float32))
    launch(args + ["--ngpus", "1", "--test_only", "--test_ckpt",
                   str(weights), "--auto_test"], 1)
    if sorted(p.stem for p in PRED.glob("*.npy")) != sorted(val):
        raise ValueError("incomplete V-DETR output")


if __name__ == "__main__":
    main()
