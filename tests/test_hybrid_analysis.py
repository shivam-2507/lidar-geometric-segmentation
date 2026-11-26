import json

import numpy as np
import pytest

from src.hybrid.analysis import EvidenceAnalysis, MethodAnalysis


def test_streaming_counts_calibration_and_selective_risk():
    labels = np.array([18, 1, 0, 20, 19, 22])
    probs = np.array([1., .8, 1., 0., .3, .5])
    pred = probs >= .5
    disagree = np.array([False, True, True, False, False, False])
    m = MethodAnalysis(bins=2, confidence_levels=(.75,))
    for i, part in enumerate((slice(0, 4), slice(4, None))):
        m.update(labels[part], probs[part], pred[part], segment="scene",
                 return_index=i+1, disagreement=disagree[part])
    r = m.compute()
    json.dumps(r, allow_nan=False)
    assert r["ignored"] == 2
    assert r["metrics"]["labeled_points"] == r["by_segment"]["scene"]["labeled_points"] == 4
    assert r["by_return"]["2"]["fn"] == 1
    assert r["metrics"]["road_iou"] == .25
    assert r["calibration"]["brier"] == pytest.approx((0 + .8**2 + .7**2 + .5**2)/4)
    assert r["calibration"]["road_ece"] == pytest.approx((.7 + 1.3)/4)
    retained = r["selective"]["predicted_class_probability>=0.75"]
    assert retained["retained_labeled"] == 2
    assert retained["retained_error_rate"] == .5
    assert retained["all_coverage"] == 4/6
    rejected = r["selective"]["reject_valid_disagreement"]
    assert rejected["retained_labeled"] == 3
    assert rejected["rejected_labeled"] == 1
    assert rejected["retained_error_rate"] == 2/3
    assert rejected["rejected_error_rate"] == 1
    assert r["false_road_on_objects"]["vehicles_and_road_users"]["positives"] == 1
    assert "0" not in r["road_predictions_by_semantic_id"]


def test_four_way_agreement_with_missing_fit_and_known_association():
    labels = np.array([18, 1, 18, 1, 2, 19, 19, 0])
    pred = np.array([1, 1, 1, 1, 0, 0, 0, 1])
    valid = np.array([1, 1, 1, 0, 1, 1, 0, 1], dtype=bool)
    ground = np.array([1, 1, 0, 0, 0, 1, 0, 1], dtype=bool)
    variation = np.array([0.1, 0.2, 0.1, np.nan, .1, .1, np.nan, .9])
    g = dict(fit_valid=valid, ground_flag=ground, surface_variation=variation)
    a = EvidenceAnalysis()
    a.update(labels, pred, g)
    r = a.compute()
    json.dumps(r, allow_nan=False)
    assert len(r["agreement"]) == 4
    assert sum(group["labeled"] for group in r["agreement"].values()) == 7
    assert r["agreement"]["ml_road+geometric_nonground"]["ml_errors"] == 1
    assert r["agreement"]["ml_road+geometric_nonground"]["valid_ml_errors"] == 0
    assert r["agreement"]["ml_road+geometric_ground"]["ml_error_rate"] == .5
    assert r["invalid_fit"]["ml_nonroad"] == dict(truth_nonroad=0, truth_road=1)
    assoc = r["signals"]["surface_variation"]
    assert assoc["ml_true_road"] == 2 and assoc["ml_false_road"] == 1
    assert assoc["correlation_with_false_road"] == pytest.approx(1)
    assert r["ground_as_road_proxy"]["fp"] == 1
    assert r["geometric_ground_on_objects"]["vehicles_and_road_users"]["positive_fraction"] == 1/3


def test_empty_and_missing_denominators():
    labels = np.empty(0, dtype=np.int64)
    m = MethodAnalysis()
    a = EvidenceAnalysis()
    m.update(labels, [], [])
    a.update(labels, [], dict(fit_valid=[], ground_flag=[]))
    assert m.compute()["calibration"]["road_ece"] is None
    assert a.compute()["signals"]["fit_valid"]["correlation_with_false_road"] is None
    empty = m.compute()["selective"]["all"]
    assert empty["retained_labeled"] == 0
    assert empty["retained_error_rate"] is None
    json.dumps([a.compute(), m.compute()], allow_nan=False)


def test_rejects_misalignments():
    with pytest.raises(ValueError):
        MethodAnalysis().update([18], [np.nan], [1])
    with pytest.raises(ValueError):
        EvidenceAnalysis().update([18], [1], dict(fit_valid=[0], ground_flag=[1]))
    with pytest.raises(ValueError):
        MethodAnalysis().update([18], [.5], [1], disagreement=[True, False])
