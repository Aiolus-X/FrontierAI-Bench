import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"evaluator"))
from metric import evaluate
from score import score


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected a validation error")


private = Path(os.environ["PC_DATA"])/"private"
result = Path(os.environ["PC_RESULT"])
f = next((result/"predictions").glob("*.npy"))
f.rename(f.with_suffix(".bak"))
reject(lambda: score(private, result, True))
f.with_suffix(".bak").rename(f)
np.save(f, np.array([{}], dtype=object))
reject(lambda: score(private, result, True))

gt = np.c_[np.zeros((18, 3)), np.ones((18, 3)), np.arange(18)]
pred = np.c_[gt, np.ones(18)]
assert evaluate([(gt, pred)])["score"] == 100
assert evaluate([(gt, pred[:0])])["score"] == 0
dup = np.vstack([pred, pred])
assert np.isclose(evaluate([(gt, dup), (gt, pred)])["score"], 100*5/6)
wide = pred.copy()
wide[:, 3] = 2
v = evaluate([(gt, wide)])
assert v["score"] == 0 and v["mAP@0.25"] == 100
for j, val in [(0, np.nan), (3, 0), (6, 1.5), (6, 18), (7, 1.1)]:
    bad = pred.copy()
    bad[0, j] = val
    reject(lambda: evaluate([(gt, bad)]))
print("Metric and rejection checks passed")
