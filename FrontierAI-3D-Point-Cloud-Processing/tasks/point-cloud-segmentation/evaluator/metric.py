import numpy as np


def evaluate(pairs):
    cm = np.zeros((13, 13), dtype=np.int64)
    for gt, pred in pairs:
        if pred.ndim != 1 or pred.shape != gt.shape or pred.dtype.kind not in "iu":
            raise ValueError("one integer label per point required")
        if np.any(pred > 12) or np.any(pred < 0):
            raise ValueError("class out of range")
        for start in range(0, len(gt), 1000000):
            s = slice(start, start+1000000)
            code = 13*gt[s].astype(np.int64) + pred[s].astype(np.int64)
            cm += np.bincount(code, minlength=169).reshape(13, 13)
    diag = cm.diagonal()
    union = cm.sum(axis=0) + cm.sum(axis=1) - diag
    if not cm.sum() or np.any(union == 0):
        raise ValueError("incomplete reference or fixture")
    iou = 100.0*diag/union
    return {"score": float(iou.mean()), "mIoU": float(iou.mean()),
            "OA": float(100*diag.sum()/cm.sum()), "IoU_by_class": iou.tolist()}
