"""Streaming, point-aligned road-v1 evaluator and qualitative BEV comparison."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from learned.metrics import BinaryMetrics
from learned.targets import build_road_targets


# Names from waymo_open_dataset.protos.segmentation_pb2.Segmentation.Type.
# Evaluation slices only. Binary targets always come from build_road_targets.
SEMANTIC_NAMES = (
    "undefined", "car", "truck", "bus", "other_vehicle", "motorcyclist", "bicyclist",
    "pedestrian", "sign", "traffic_light", "pole", "construction_cone", "bicycle",
    "motorcycle", "building", "vegetation", "tree_trunk", "curb", "road", "lane_marker",
    "other_ground", "walkable", "sidewalk",
)
OBJECT_SLICES = {
    "vehicles_and_road_users": (1, 2, 3, 4, 5, 6, 7, 12, 13),
    "roadside_objects": (8, 9, 10, 11, 14, 15, 16),
}


def _ratio(a, b):
    return float(a / b) if b else None


def _binary(value, n):
    value = np.asarray(value)
    if value.shape != (n,) or not np.isin(value, [0, 1]).all():
        raise ValueError("Expected one binary flag per point")
    return value.astype(bool, copy=False)


def _metrics(metric):
    result = metric.compute()
    tp, fp, fn = result["tp"], result["fp"], result["fn"]
    result.update(f1=_ratio(2 * tp, 2 * tp + fp + fn),
                  false_road_rate=_ratio(fp, fp + result["tn"]))
    return result


def _class_counts(labels, predicted):
    return np.bincount(2 * labels.astype(np.intp) + predicted,
                       minlength=2 * len(SEMANTIC_NAMES)).reshape(-1, 2)


def _positive_summary(table):
    negative, positive = table.sum(axis=0).tolist()
    return dict(points=negative + positive, positives=positive,
                positive_fraction=_ratio(positive, negative + positive))


def _class_report(table):
    by_id = {
        str(i): dict(name=SEMANTIC_NAMES[i], **_positive_summary(table[i:i+1]))
        for i in np.flatnonzero(table.sum(axis=1))
    }
    objects = {
        name: dict(semantic_ids=list(ids), **_positive_summary(table[list(ids)]))
        for name, ids in OBJECT_SLICES.items()
    }
    return by_id, objects


class MethodAnalysis:
    """Pooled confusion, reliability and selective risk for one frozen decision policy."""

    def __init__(self, bins=10, confidence_levels=(0.6, 0.75, 0.9)):
        self.metric = BinaryMetrics()
        self.segments = defaultdict(BinaryMetrics)
        self.returns = defaultdict(BinaryMetrics)
        self.classes = np.zeros((len(SEMANTIC_NAMES), 2), np.int64)
        if not isinstance(bins, int) or bins < 1:
            raise ValueError("Expected a positive integer calibration bin count")
        self.bin_counts = np.zeros(bins, dtype=np.int64)
        self.bin_score = np.zeros(bins)
        self.bin_truth = np.zeros(bins)
        self.brier_sum = 0.0
        self.total = 0
        self.rejection = {}
        for level in confidence_levels:
            if not np.isfinite(level) or not 0 < level <= 1:
                raise ValueError("Confidence level must be in (0, 1]")
            self.rejection[f"predicted_class_probability>={level:g}"] = (
                float(level), np.zeros(3, dtype=np.int64))
        self.agree_only = np.zeros(3, dtype=np.int64)
        self.disagreement_population = 0
        self.disagreement_labeled = 0
        self.disagreement_errors = 0
        self.disagreement_samples = 0

    def update(self, semantic_labels, probability, prediction, segment=None, return_index=None,
               disagreement=None):
        labels = np.asarray(semantic_labels)
        target, scored = build_road_targets(labels)
        prob = np.asarray(probability)
        pred = _binary(prediction, len(labels))
        if prob.shape != labels.shape or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
            raise ValueError("Expected one finite road probability in [0,1] per point")
        if disagreement is not None:
            disagreement = _binary(disagreement, len(labels))

        self.metric.update(pred, target)
        if segment is not None:
            self.segments[str(segment)].update(pred, target)
        if return_index is not None:
            self.returns[str(return_index)].update(pred, target)
        self.total += len(labels)
        p, y = prob[scored].astype(np.float64), target[scored]
        self.classes += _class_counts(labels[scored], pred[scored])
        bins = len(self.bin_counts)
        idx = np.minimum((p * bins).astype(np.intp), bins - 1)
        self.bin_counts += np.bincount(idx, minlength=bins)
        self.bin_score += np.bincount(idx, weights=p, minlength=bins)
        self.bin_truth += np.bincount(idx, weights=y, minlength=bins)
        self.brier_sum += np.square(p - y).sum()

        confidence = np.where(pred, prob, 1 - prob)
        errors = scored & (pred != target)
        for level, counts in self.rejection.values():
            keep = confidence >= level
            counts += [keep.sum(), (scored & keep).sum(), (errors & keep).sum()]
        if disagreement is not None:
            keep = ~disagreement
            self.agree_only += [keep.sum(), (scored & keep).sum(), (errors & keep).sum()]
            self.disagreement_population += len(labels)
            self.disagreement_labeled += int(scored.sum())
            self.disagreement_errors += int(errors.sum())
            self.disagreement_samples += 1

    def compute(self):
        m = _metrics(self.metric)
        n = m["labeled_points"]
        reliability = []
        for i, (count, prob_sum, truth_sum) in enumerate(zip(
                self.bin_counts, self.bin_score, self.bin_truth)):
            reliability.append(dict(lower=i / len(self.bin_counts), upper=(i+1) / len(self.bin_counts),
                                    count=int(count), mean_score=_ratio(prob_sum, count),
                                    road_fraction=_ratio(truth_sum, count)))
        calibration = dict(brier=_ratio(self.brier_sum, n),
                           road_ece=_ratio(np.abs(self.bin_score - self.bin_truth).sum(), n),
                           bins=reliability)

        def rejection_row(counts, total, labeled, errors):
            kept_all, kept, mistakes = map(int, counts)
            return dict(retained_all=kept_all, rejected_all=total - kept_all,
                        all_coverage=_ratio(kept_all, total), retained_labeled=kept,
                        rejected_labeled=labeled - kept, labeled_coverage=_ratio(kept, labeled),
                        retained_errors=mistakes, retained_error_rate=_ratio(mistakes, kept),
                        rejected_errors=errors - mistakes,
                        rejected_error_rate=_ratio(errors - mistakes, labeled - kept))

        errors = m["fp"] + m["fn"]
        selective = {"all": rejection_row([self.total, n, errors], self.total, n, errors)}
        for name, (_, counts) in self.rejection.items():
            selective[name] = rejection_row(counts, self.total, n, errors)
        if self.disagreement_samples:
            selective["reject_valid_disagreement"] = rejection_row(
                self.agree_only, self.disagreement_population, self.disagreement_labeled,
                self.disagreement_errors)
        by_id, objects = _class_report(self.classes)
        return dict(metrics=m, points=self.total, ignored=self.total-n, calibration=calibration,
                    selective=selective, road_predictions_by_semantic_id=by_id,
                    false_road_on_objects=objects,
                    by_segment={key: _metrics(value) for key, value in self.segments.items()},
                    by_return={key: _metrics(value) for key, value in self.returns.items()})


class EvidenceAnalysis:
    """Association between geometric diagnostics and road-v1 errors in ML road calls."""

    # For each diagnostic, define its applicable population before looking at labels.
    signal_masks = {
        "fit_valid": None, "ground_flag": "fit_valid", "point_count": None,
        "surface_variation": "fit_valid", "slope_deg": "fit_valid",
        "plane_distance_m": "fit_valid", "inlier_fraction": "fit_valid",
        "geometry_confidence": "fit_valid", "height_valid": None,
        "height_residual_m": "height_valid", "has_region": None,
        "region_size": "has_region",
    }

    def __init__(self):
        # Axes: ML road, geometric ground (incl. invalid=false), fit validity, road-v1 truth
        self.cases = np.zeros((2, 2, 2, 2), dtype=np.int64)
        self.proxy = BinaryMetrics()
        self.classes = np.zeros((len(SEMANTIC_NAMES), 2), np.int64)
        # TP/FP strata, then count, sum, sum of squares of diagnostic.
        self.signals = defaultdict(lambda: np.zeros((2, 3), dtype=np.float64))

    def update(self, semantic_labels, ml_prediction, geometry):
        labels = np.asarray(semantic_labels)
        target, scored = build_road_targets(labels)
        pred = _binary(ml_prediction, len(labels))
        valid = _binary(geometry["fit_valid"], len(labels))
        ground = _binary(geometry["ground_flag"], len(labels))
        if np.any(ground & ~valid):
            raise ValueError("Ground flags require valid fits")
        self.proxy.update(ground, target)
        self.classes += _class_counts(labels[scored], ground[scored])
        idx = (8 * pred + 4 * ground + 2 * valid + target)[scored]
        self.cases += np.bincount(idx, minlength=16).reshape(self.cases.shape)
        for name, mask_name in self.signal_masks.items():
            if name not in geometry:
                continue
            signal = np.asarray(geometry[name])
            if signal.shape != labels.shape:
                raise ValueError(f"Expected one {name} per point")
            mask = scored & pred & np.isfinite(signal)
            if mask_name is not None:
                mask &= _binary(geometry[mask_name], len(labels))
            sums = self.signals[name]
            for false_road in (0, 1):
                values = signal[mask & (target == 1 - false_road)].astype(np.float64)
                sums[false_road] += [len(values), values.sum(), np.square(values).sum()]

    def compute(self):
        groups, missing = {}, {}
        for pred, ml in enumerate(("ml_nonroad", "ml_road")):
            for ground, geo in enumerate(("geometric_nonground", "geometric_ground")):
                cases = self.cases[pred, ground]
                nonroad, road = map(int, cases.sum(axis=0))
                wrong = (road, nonroad)[pred]
                n = nonroad + road
                groups[f"{ml}+{geo}"] = dict(labeled=n, truth_road=road, truth_nonroad=nonroad,
                                             ml_errors=wrong, ml_error_rate=_ratio(wrong, n),
                                             fit_invalid=int(cases[0].sum()),
                                             valid_labeled=int(cases[1].sum()),
                                             valid_ml_errors=int(cases[1, 1-pred]),
                                             valid_ml_error_rate=_ratio(cases[1, 1-pred], cases[1].sum()))
            counts = self.cases[pred, :, 0, :].sum(axis=0)
            missing[ml] = dict(truth_nonroad=int(counts[0]), truth_road=int(counts[1]))
        associations = {}
        for name, strata in self.signals.items():
            (n0, s0, ss0), (n1, s1, ss1) = strata
            n = n0 + n1
            # Point-biserial r between the diagnostic and 1[ML road is false],
            # within labeled ML road calls where the diagnostic exists.
            varsum = ss0 + ss1 - (s0 + s1)**2 / n if n else 0.0
            r = None
            if n0 and n1 and varsum > np.finfo(float).eps * (ss0 + ss1):
                r = float(np.clip((s1/n1 - s0/n0) * np.sqrt(n0*n1 / (n*varsum)), -1, 1))
            associations[name] = dict(ml_true_road=int(n0), ml_false_road=int(n1),
                                      mean_true_road=_ratio(s0, n0), mean_false_road=_ratio(s1, n1),
                                      correlation_with_false_road=r)
        by_id, objects = _class_report(self.classes)
        return dict(agreement=groups, invalid_fit=missing, signals=associations,
                    ground_as_road_proxy=_metrics(self.proxy),
                    geometric_ground_by_semantic_id=by_id, geometric_ground_on_objects=objects)


def plot_comparison(path, points, semantic_labels, ml_prediction, ground_flag, fit_valid,
                    hybrid_prediction, sample_id, method):
    """Save a fixed-extent BEV of one full aligned return. No data-dependent scene selection."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    xyz = np.asarray(points)
    target, scored = build_road_targets(semantic_labels)
    if xyz.shape != (len(target), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite XYZ aligned to semantic IDs")
    valid = _binary(fit_valid, len(xyz))
    ground = _binary(ground_flag, len(xyz))
    ml = _binary(ml_prediction, len(xyz))
    hybrid = _binary(hybrid_prediction, len(xyz))
    if np.any(ground & ~valid):
        raise ValueError("Ground flags require valid fits")
    visible = np.max(np.abs(xyz[:, :2]), axis=1) <= 50
    extent = (-50, 50)
    ink, light = "#344659", "#bcc6cd"
    teal, gold, violet = "#00867f", "#d05c00", "#804d99"
    road_colors = [(light, "Ignored"), (ink, "Non-road"), (teal, "Road")]
    fit_colors = [(light, "No fit"), (ink, "Other fit"), (teal, "Ground-like")]
    error_colors = [(light, "Ignored"), (ink, "TN"), (teal, "TP"), (gold, "False road"), (violet, "Missed road")]

    def errors(pred):
        return np.select([~scored, pred & (target == 0), ~pred & (target == 1), pred],
                         [0, 3, 4, 2], default=1)

    panels = [
        ("Waymo road-v1 reference", np.where(scored, target+1, 0), road_colors),
        ("Geometric plane classification", np.where(valid, ground.astype(int)+1, 0), fit_colors),
        ("ML only", errors(ml), error_colors), (method, errors(hybrid), error_colors),
    ]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9}):
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 10.7), sharex=True, sharey=True)
        for ax, (title, groups, colors) in zip(axes.flat, panels):
            handles = []
            for idx, (color, label) in enumerate(colors):
                mask = visible & (groups == idx)
                ax.scatter(xyz[mask, 0], xyz[mask, 1], s=1, c=color, linewidths=0,
                           rasterized=True)
                handles.append(Line2D([], [], color=color, marker="o", markersize=4,
                                      linestyle="none", label=label))
            ax.set(xlim=extent, ylim=extent, aspect="equal", title=title)
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08),
                      ncol=len(handles), frameon=False, handletextpad=0.1, columnspacing=0.6,
                      fontsize=8)
            ax.set_axisbelow(True)
            ax.grid(alpha=0.15)
            for spine in ax.spines.values():
                spine.set_color(light)
        for ax in axes[:, 0]:
            ax.set_ylabel("Vehicle left (m)")
        fig.supxlabel("Vehicle forward (m)", y=0.045, fontsize=10)
        fig.suptitle("Road segmentation on a calibrated LiDAR return", fontsize=16, y=0.985)
        fig.text(0.5, 0.949, str(sample_id), ha="center", fontsize=9)
        changed = visible & scored & (ml != hybrid)
        fixes = np.count_nonzero(changed & (hybrid == target))
        breaks = np.count_nonzero(changed & (ml == target))
        fig.text(0.5, 0.018, f"Within view: {int(visible.sum()):,} points  ·  "
                 f"{int((visible & scored).sum()):,} scored  ·  "
                 f"ML → {method}: {fixes:,} corrected, {breaks:,} introduced",
                 ha="center", fontsize=9)
        fig.subplots_adjust(top=0.905, bottom=0.12, left=0.08, right=0.98, hspace=0.32, wspace=0.09)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=155, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot saved, point-aligned predictions for one return.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--sample-id", required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as archive:
        keys = ("points", "semantic_labels", "ml_prediction", "ground_flag", "fit_valid", "hybrid_prediction")
        plot_comparison(args.output, **{key: archive[key] for key in keys},
                        sample_id=args.sample_id, method=args.method)


if __name__ == "__main__":
    main()
