import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])/"input"
root.mkdir()
rng = np.random.default_rng(55)
for split, k in zip(("train", "val"), ("scene0001_00", "scene0002_00")):
    (root/f"scannetv2_{split}.txt").write_text(k+"\n")
    rooms, boxes = [], []
    for i, cls in enumerate([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]):
        center = np.array([i%6, i//6, 0.5])
        size = np.array([0.18+i*0.02, 0.22+i*0.01, 0.4+i*0.02])
        xyz = center + (rng.random((600, 3))-0.5)*size
        rooms.append(np.c_[xyz, rng.random((600, 3))*255])
        boxes.append(np.r_[center, size, cls])
    np.save(root/(k+"_vert"), np.vstack(rooms))
    np.save(root/(k+"_bbox"), np.array(boxes))
    for suffix in ("_ins_label", "_sem_label"):
        np.save(root/(k+suffix), np.zeros(len(rooms)*600, dtype=int))
(root/"scannetv2_val.txt").open("a").write("scene0003_00\n")
np.save(root/"scene0003_00_bbox", np.zeros((0, 7)))
