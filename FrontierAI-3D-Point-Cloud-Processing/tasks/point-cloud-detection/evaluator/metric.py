"""Greedy per-class detection AP. Boxes are axis aligned in upright depth space."""
import numpy as np


def check(a):
    if a.ndim != 2 or a.shape[1] != 8 or len(a) > 20000 or a.dtype.kind != "f":
        raise ValueError("expected <= 20000 rows, 8 columns of floats")
    b = a.astype(np.float64)
    if (not np.isfinite(b).all() or (np.abs(b[:, :6]) > 1e5).any()
            or (b[:, 3:6] <= 0).any() or not np.isin(b[:, 6], np.arange(18)).all()
            or (b[:, 7] < 0).any() or (b[:, 7] > 1).any()):
        raise ValueError("invalid box, class or confidence")
    return b


def match(pred, gt):
    # For each prediction, use its maximum-IoU GT even if that GT is taken.
    if not len(gt):
        return np.zeros(len(pred), dtype=int), np.zeros(len(pred))
    a = pred[:, None, :6]
    b = gt[None, :, :6]
    lo = np.maximum(a[..., :3]-a[..., 3:]/2, b[..., :3]-b[..., 3:]/2)
    hi = np.minimum(a[..., :3]+a[..., 3:]/2, b[..., :3]+b[..., 3:]/2)
    inter = np.prod(np.maximum(hi-lo, 0), axis=2)
    union = a[..., 3:].prod(2) + b[..., 3:].prod(2) - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return iou.argmax(1), iou.max(1)


def average_precision(rows, n_gt, threshold):
    if not n_gt:
        raise ValueError("missing reference class")
    if not rows:
        return 0.0
    conf, idx, iou = np.vstack(rows).T
    order = np.argsort(-conf, kind="stable")
    eligible = np.flatnonzero(iou[order] > threshold)
    hits = np.zeros(len(order))
    first = np.unique(idx[order[eligible]], return_index=True)[1]
    hits[eligible[first]] = 1
    precision = np.cumsum(hits)/np.arange(1, len(hits)+1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(100.0 * np.dot(hits, envelope)/n_gt)


def evaluate(pairs):
    rows = [[] for _ in range(18)]
    counts = np.zeros(18, dtype=int)
    for gt, raw in pairs:
        y = check(raw)
        for cls in range(18):
            ref = gt[gt[:, 6] == cls]
            pred = y[y[:, 6] == cls]
            if len(pred):
                idx, iou = match(pred, ref)
                rows[cls].append(np.c_[pred[:, 7], idx + counts[cls], iou])
            counts[cls] += len(ref)
    out = {}
    for threshold in [0.5, 0.25]:
        ap = [average_precision(r, n, threshold) for r, n in zip(rows, counts)]
        out[f"AP@{threshold:.2f}_by_class"] = ap
        out[f"mAP@{threshold:.2f}"] = float(np.mean(ap))
    out["score"] = out["mAP@0.50"]
    return out
