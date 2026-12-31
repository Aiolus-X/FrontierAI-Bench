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

y = np.arange(13)
assert evaluate([(y, y)])["score"] == 100
z = y.copy()
z[0] = 1
values = evaluate([(y[:5], z[:5]), (y[5:], z[5:])])
assert np.isclose(values["mIoU"], 100*11.5/13)
assert np.isclose(values["OA"], 100*12/13)
for bad in [y[:-1], y.astype(float), y+1, y-1, y[:, None]]:
    reject(lambda: evaluate([(y, bad)]))
print("Metric and rejection checks passed")
