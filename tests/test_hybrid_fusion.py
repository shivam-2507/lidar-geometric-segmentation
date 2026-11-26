import json

import numpy as np
import pytest

from src.hybrid.fusion import (FEATURE_NAMES, LogisticFusion, decisions, design_matrix,
                               fit_logistic, fused_logits, retained_mask, rule_evidence, sigmoid)


def surfaces():
    # Flat connected road-like fit, elevated flat roof, steep face, absent fit,
    # and a flat fit without an independent height reference.
    valid = np.array([True, True, True, False, True])
    g = dict(fit_valid=valid, ground_flag=np.array([True, True, False, False, True]),
             height_valid=np.array([True, True, True, False, False]),
             has_region=np.array([True, True, False, False, True]),
             normal=np.array([[0, 0, 1], [0, 0, 1], [1, 0, 0], [np.nan] * 3, [0, 0, 1]]),
             region_size=np.array([32, 32, 0, 0, 32]), point_count=np.array([50, 50, 20, 2, 3]))
    for key, values in dict(height_residual_m=[0, 1.8, 0, np.nan, np.nan],
                            slope_deg=[0, 0, 90, np.nan, 0],
                            geometry_confidence=[1, 1, 0.8, 0, 0.5],
                            surface_variation=[0, 0, 0.05, np.nan, 0.02],
                            plane_distance_m=[0, 0, 0.05, np.nan, 0],
                            inlier_fraction=[1, 1, 0.95, np.nan, 1]).items():
        g[key] = np.array(values, np.float32)
    return g


def test_rule_diagnostics_and_ablation_design():
    g = surfaces()
    np.testing.assert_allclose(rule_evidence(g, 'rule'), [0.25, -1, -0.8, 0, 0])
    np.testing.assert_array_equal(rule_evidence(g, 'binary'), [1, 1, -1, 0, 1])
    assert rule_evidence(g, 'pca')[1] > 0
    assert rule_evidence(g, 'height')[1] < 0
    assert rule_evidence(g, 'height')[2] == 0
    g['geometry_confidence'][:] = 0
    np.testing.assert_array_equal(rule_evidence(g), np.zeros(5))


def test_features_ignore_semantic_fields_preserve_order_and_handle_absent_fits():
    g = surfaces()
    logits = np.array([2, 1, 0, -0.5, -1], np.float32)
    x = design_matrix(logits, g)
    assert x.shape == (len(logits), len(FEATURE_NAMES))
    assert np.all(np.isfinite(x))
    np.testing.assert_array_equal(x[:, 0], logits)
    np.testing.assert_array_equal(x[3, 1:], 0)
    order = np.array([2, 4, 3, 0, 1])
    reordered = {key: values[order] for key, values in g.items()}
    reordered['semantic_labels'] = np.arange(len(order))
    np.testing.assert_array_equal(design_matrix(logits[order], reordered), x[order])


def test_ml_replay_decisions_rejection_and_numerics():
    logits = np.array([-1000, -1, 0, 1, 1000], np.float32)
    with np.errstate(over='raise'):
        np.testing.assert_allclose(sigmoid(logits), [0, 0.26894142, 0.5, 0.73105858, 1])
    assert fused_logits(logits, method='ml') is logits
    np.testing.assert_array_equal(decisions(logits), [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(retained_mask(logits, margin=0.1), [1, 1, 0, 1, 1])
    np.testing.assert_array_equal(decisions(np.array([np.log(3)]), 0.75), [1])
    with pytest.raises(ValueError):
        decisions([np.nan])
    empty = {key: value[:0] for key, value in surfaces().items()}
    assert fused_logits(logits[:0], empty, method='rule').size == 0
    assert design_matrix(logits[:0], empty).shape == (0, len(FEATURE_NAMES))


def test_fit_logistic_regularized_offset_and_roundtrip():
    g = surfaces()
    logits = np.zeros(5, np.float32)
    x = design_matrix(logits, g)
    # The invalid row is labeled but has no influence on its own output.
    y = np.array([1, 0, 0, 1, -1], np.int8)
    model = fit_logistic(x, y)
    loaded = LogisticFusion.from_dict(json.loads(json.dumps(model.to_dict())))
    scores = fused_logits(logits, g, method='learned', model=loaded)
    assert scores[0] > 0 and scores[1] < 0 and scores[2] < 0
    assert scores[3] == logits[3]
    refit = fit_logistic(x[:-1], y[:-1])
    np.testing.assert_allclose(refit.coefficients, model.coefficients)
    with pytest.raises(ValueError, match='schema'):
        LogisticFusion.from_dict(dict(model.to_dict(), features=['semantic_labels']))


def test_fusion_rejects_bad_alignment_or_nonfinite_valid_values():
    g = surfaces()
    with pytest.raises(ValueError, match='length'):
        fused_logits(np.zeros(4), g, method='rule')
    g['plane_distance_m'][0] = np.nan
    with pytest.raises(ValueError, match='plane_distance_m'):
        rule_evidence(g)
