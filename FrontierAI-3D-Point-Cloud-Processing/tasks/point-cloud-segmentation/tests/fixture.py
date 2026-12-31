import sys
from pathlib import Path
import numpy as np

rng = np.random.default_rng(42)
names = "ceiling floor wall beam column window door chair table sofa bookcase board clutter".split()
for area in (1, 5):
    root = Path(sys.argv[1])/"input"/f"Area_{area}"/"office_1"/"Annotations"
    root.mkdir(parents=True)
    for i, name in enumerate(names):
        xyz = rng.normal([i*0.2, i%3, 0.3*(i%5)], 0.04, (36, 3))
        rgb = np.clip(rng.normal([55+6*i, 220-7*i, 108], 25, (36, 3)), 0, 255)
        np.savetxt(root/(name+"_1.txt"), np.c_[xyz, rgb], fmt="%.6f")
