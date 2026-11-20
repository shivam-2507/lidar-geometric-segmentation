"""Dataset-level confusion counts; ignored supervision never enters metrics."""
import numpy as np


class BinaryMetrics:
    def __init__(self):
        self.counts = np.zeros((2, 2), dtype=np.int64)

    def update(self, prediction, target):
        prediction, target = np.asarray(prediction), np.asarray(target)
        if prediction.shape != target.shape:
            raise ValueError('Prediction/target shape mismatch')
        if not np.isin(target, [-1, 0, 1]).all() or not np.isin(prediction, [0, 1]).all():
            raise ValueError('Expected binary predictions and targets with optional -1 ignore')
        mask = target != -1
        self.counts += np.bincount((2*target[mask] + prediction[mask]).astype(np.int64),
                                   minlength=4).reshape(2, 2)

    def compute(self):
        tn, fp, fn, tp = map(int, self.counts.ravel())
        def ratio(a, b):
            return a / b if b else None
        iou = ratio(tp, tp+fp+fn)
        other = ratio(tn, tn+fp+fn)
        present = [v for v in (iou, other) if v is not None]
        return dict(tn=tn, fp=fp, fn=fn, tp=tp, labeled_points=tn+fp+fn+tp,
                    road_iou=iou, nonroad_iou=other,
                    mean_iou=sum(present)/len(present) if present else None,
                    precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                    accuracy=ratio(tp+tn, tn+fp+fn+tp))
