import json
import numpy as np
import pytest
import torch
from learned.config import ModelConfig
from learned.preprocessing import prepare_input, prepare_target, point_predictions
from learned.targets import build_road_targets
from learned.metrics import BinaryMetrics
from learned.splits import load_manifest
from learned.model import RangeNet
from learned.train import masked_loss, load_checkpoint
from learned.predict import TorchRunner, predict_sample


def sample():
    return dict(points=np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], np.float32),
                pixel_indices=np.array([[0, 1], [1, 3], [3, 6]], np.int32),
                shape=np.array([4, 7]), semantic_labels=np.array([18, 0, 2]))


def test_targets_preserve_policy():
    target, mask = build_road_targets(np.arange(23))
    assert np.flatnonzero(target == 1).tolist() == [18, 19]
    assert np.flatnonzero(~mask).tolist() == [0, 20]
    with pytest.raises(ValueError):
        build_road_targets(np.array([23]))
    with pytest.raises(TypeError):
        build_road_targets(np.array([1.0]))


def test_alignment_and_empty_scan():
    config = ModelConfig(4, 7)
    s = sample()
    x = prepare_input(s, config)
    np.testing.assert_allclose(x[:3, 1, 3], s['points'][1]/75)
    assert x[3].sum() == 3
    y = prepare_target(s, config)
    assert y[0, 1] == 1 and y[1, 3] == -1 and y[3, 6] == 0
    logits = np.full((4, 7), -1.)
    logits[1, 3] = 1
    assert point_predictions(logits, s, config).tolist() == [0, 1, 0]
    empty = dict(points=np.empty((0, 3)), pixel_indices=np.empty((0, 2), np.int32),
                 shape=np.array([4, 7]), semantic_labels=np.array([], np.int64))
    assert prepare_input(empty, config).sum() == 0
    assert np.all(prepare_target(empty, config) == -1)
    assert point_predictions(logits, empty, config).size == 0


@pytest.mark.parametrize('kind', ['duplicate', 'unordered', 'bounds', 'nan', 'shape', 'labels'])
def test_bad_samples_rejected(kind):
    s = sample()
    if kind == 'duplicate': s['pixel_indices'][1] = s['pixel_indices'][0]
    if kind == 'unordered': s['pixel_indices'] = s['pixel_indices'][::-1]
    if kind == 'bounds': s['pixel_indices'][0, 0] = -1
    if kind == 'nan': s['points'][0, 0] = np.nan
    if kind == 'shape': s['shape'] = [4, 8]
    if kind == 'labels': s['semantic_labels'] = np.array([18])
    with pytest.raises(ValueError):
        prepare_target(s, ModelConfig(4, 7))


def test_confusion_aggregation_and_empty():
    m = BinaryMetrics()
    assert m.compute()['road_iou'] is None
    m.update(np.array([1, 0, 1]), np.array([1, 1, -1]))
    m.update(np.array([0, 1]), np.array([0, 0]))
    score = m.compute()
    assert (score['tn'], score['fp'], score['fn'], score['tp']) == (1, 1, 1, 1)
    assert score['road_iou'] == pytest.approx(1/3)
    assert score['labeled_points'] == 4


def test_split_leakage(tmp_path):
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps([dict(path='a.npz', segment='s', split='train'),
                                dict(path='b.npz', segment='s', split='test')]))
    with pytest.raises(ValueError, match='leakage'):
        load_manifest(path)


def test_archive_validation_selected_split(tmp_path):
    from learned.validate_data import validate
    config = ModelConfig(4, 7)
    s = dict(sample(), segment='dev', timestamp=1, laser=1,
             return_index=1, motion_compensated=True)
    np.savez(tmp_path/'dev.npz', **s)
    rows = [dict(path='dev.npz', segment='dev', split='val'),
            dict(path='unavailable.npz', segment='reserved', split='test')]
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(rows))
    assert validate(manifest, config, split='val')['valid_points'] == {'val': 3}
    with pytest.raises(ValueError, match='No samples'):
        validate(manifest, config, split='train')
    rows[1]['segment'] = 'dev'
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='leakage'):
        validate(manifest, config, split='val')


def test_masked_loss_gradients():
    logits = torch.zeros(1, 1, 1, 3, requires_grad=True)
    target = torch.tensor([[[1, 0, -1]]])
    loss = masked_loss(logits, target)
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    np.testing.assert_allclose(logits.grad.numpy().ravel(), [-.25, .25, 0])
    assert masked_loss(logits, torch.full_like(target, -1)).item() == 0


def test_model_checkpoint_predict(tmp_path):
    from dataclasses import asdict
    config = ModelConfig(4, 7, channels=4)
    model = RangeNet(config).eval()
    x = torch.from_numpy(prepare_input(sample(), config)[None])
    with torch.inference_mode():
        assert model(x).shape == (1, 1, 4, 7)
    path = tmp_path/'checkpoint.pt'
    torch.save(dict(config=asdict(config), model=model.state_dict()), path)
    restored, _, _ = load_checkpoint(path)
    with torch.inference_mode():
        torch.testing.assert_close(restored(x), model(x))
    prediction = predict_sample(TorchRunner(path), sample())
    assert prediction.shape == (3,) and prediction.dtype == np.uint8


def test_onnx_export_parity(tmp_path):
    import subprocess
    import sys
    config = tmp_path/'config.json'
    ModelConfig(8, 14, channels=4).save(config)
    subprocess.run([sys.executable, '-m', 'learned.export', '--config', str(config),
                    '--output', str(tmp_path/'model.onnx')], check=True)
    metadata = json.loads((tmp_path/'model.onnx.json').read_text())
    assert metadata['trained'] is False and metadata['max_abs_error'] < 1e-5


def test_export_probe_roundoff_and_invalid_outputs():
    from learned.export import check_probe
    ref = np.array([0.0100], dtype=np.float32)
    stats = check_probe(ref + np.float32(3e-5), ref, 0.5)
    assert stats['changed_decisions'] == 0
    # At logit 1 the relative logit tolerance permits this drift, but the
    # probability change exceeds the independent absolute probability budget.
    with pytest.raises(AssertionError):
        check_probe(np.array([1.0001], dtype=np.float32), np.ones_like(ref), 0.5)
    with pytest.raises(ValueError, match='Nonfinite'):
        check_probe(ref * np.nan, ref, 0.5)


def test_failed_export_preserves_existing_bundle(tmp_path, monkeypatch):
    from learned import export

    out = tmp_path / 'model.onnx'
    files = [out, tmp_path / 'model.onnx.validation.npz', tmp_path / 'model.onnx.json']
    for path in files:
        path.write_bytes(b'existing')
    def reject(*args):
        raise AssertionError('probe mismatch')
    monkeypatch.setattr(export, 'check_probe', reject)
    config = ModelConfig(8, 14, channels=4)
    with pytest.raises(AssertionError, match='probe mismatch'):
        export.export_bundle(RangeNet(config).eval(), config, None, out)
    assert all(path.read_bytes() == b'existing' for path in files)


def test_archive_validation_and_cli_replay(tmp_path):
    """Exercise artifact plumbing with untrained weights; no training or accuracy claim."""
    from dataclasses import asdict
    import subprocess
    import sys
    from learned.validate_data import validate
    config = ModelConfig(4, 7, channels=4)
    s = sample()
    s.update(segment=np.array('held-out'), timestamp=np.array(1), laser=np.array(1),
             return_index=np.array(1), motion_compensated=np.array(True))
    np.savez(tmp_path/'sample.npz', **s)
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps([dict(path='sample.npz', segment='held-out', split='test')]))
    assert validate(manifest, config)['valid_points']['test'] == 3
    model = RangeNet(config).eval()
    checkpoint = tmp_path/'untrained.pt'
    torch.save(dict(config=asdict(config), model=model.state_dict()), checkpoint)
    def run(module, *args):
        subprocess.run([sys.executable, '-m', 'learned.' + module, *map(str, args)],
                       check=True, capture_output=True, text=True)
    run('predict', '--checkpoint', checkpoint, '--sample', tmp_path/'sample.npz',
        '--output', tmp_path/'prediction.npz')
    run('evals', '--checkpoint', checkpoint, '--manifest', manifest, '--device', 'cpu',
        '--output', tmp_path/'eval.json')
    run('benchmark', '--checkpoint', checkpoint, '--manifest', manifest,
        '--seconds', 0, '--iterations', 2, '--warmup', 1,
        '--power-mode', 'test-cpu', '--jetpack', 'n/a', '--output', tmp_path/'bench.json')
    evaluation = json.loads((tmp_path/'eval.json').read_text())
    benchmark = json.loads((tmp_path/'bench.json').read_text())
    assert evaluation['metrics'] == benchmark['metrics']
    assert benchmark['metrics']['labeled_points'] == 2  # repeated timing does not double-score
    assert benchmark['iterations'] == 2 and benchmark['batch_size'] == 1
    assert benchmark['accuracy_gate_passed'] is None
    with np.load(tmp_path/'prediction.npz') as pred:
        assert pred['prediction'].shape == (3,)
        np.testing.assert_array_equal(pred['pixel_indices'], s['pixel_indices'])
