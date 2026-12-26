from dataclasses import asdict
import json

import pytest

from learned import evaluate_798 as ev


def test_best_is_first_maximum_and_run_is_complete():
    history = [dict(epoch=i, validation=dict(road_iou=score)) for i, score in enumerate([0.4, 0.7, 0.7, 0.6])]
    best = dict(epoch=1, best_epoch=1, history=history[:2], best=0.7)
    settings = dict(epochs=18, patience=2)
    ev.check_selection(best, history, settings)
    ev.check_selection(best, history[:2], dict(epochs=2, patience=2))
    with pytest.raises(ValueError, match='not finished'):
        ev.check_selection(best, history[:3], settings)
    with pytest.raises(ValueError, match='best validation'):
        ev.check_selection(dict(best, epoch=2, best_epoch=2, history=history[:3]), history, settings)


def test_check_freeze_rejects_changed_checkpoint_and_overlap(tmp_path, monkeypatch):
    baseline, candidate, cohort = (tmp_path / name for name in ('base', 'candidate', 'cohort'))
    baseline.write_bytes(b'100')
    candidate.write_bytes(b'798')
    monkeypatch.setattr(ev, 'PUBLISHED', tmp_path)
    monkeypatch.setattr(ev, 'LEDGER', cohort)
    scenes = dict(val=['v'], final=['f'], final_timestamps={'f': [12]})
    (tmp_path / 'freeze.json').write_text(json.dumps(dict(scenes, candidate_sha256=ev.digest(baseline))))
    cohort.write_text(json.dumps(dict(scenes, train=['t'])))
    frozen = dict(baseline_sha256=ev.digest(baseline), candidate_sha256=ev.digest(candidate),
                  training_manifest_sha256='manifest', best_epoch=2, train_segments=798,
                  cohort_sha256=ev.digest(cohort), model_config=asdict(ev.CONFIG), policy='road-v1',
                  thresholds=[0.5, 0.5], second_input='independent')
    saved = dict(manifest_sha256='manifest', epoch=2)
    ev.check_freeze(frozen, baseline, candidate, saved)
    candidate.write_bytes(b'changed')
    with pytest.raises(ValueError, match='freeze'):
        ev.check_freeze(frozen, baseline, candidate, saved)
    candidate.write_bytes(b'798')
    cohort.write_text(json.dumps(dict(scenes, train=['f'])))
    with pytest.raises(ValueError, match='overlap'):
        ev.check_freeze(dict(frozen, cohort_sha256=ev.digest(cohort)), baseline, candidate, saved)


def test_final_archive_identity_pinned_even_with_correct_timestamps(tmp_path):
    frozen = ev.compare_100.read(ev.PUBLISHED / 'freeze.json')
    hashes = ev.compare_100.read(ev.PUBLISHED / 'final.json')['archives']
    keys = sorted((s, t, r) for s, times in frozen['final_timestamps'].items()
                  for t in times for r in (1, 2))
    manifest = tmp_path / 'manifest.json'
    rows = [dict(segment=s, timestamp=t, return_index=r, split='test', laser=1,
                 path=f'{i}.npz', sha256=hashes[i]) for i, (s, t, r) in enumerate(keys)]
    manifest.write_text(json.dumps(rows))
    assert len(ev.evaluation_rows(manifest, 'final')[0]) == 64
    rows[0]['sha256'] = 'changed'
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='archive identities'):
        ev.evaluation_rows(manifest, 'final')


def test_metric_names_and_direction(monkeypatch):
    report = dict(models=dict(eight={'iou': 0.5}, hundred={'iou': 0.75}),
                  hundred_minus_eight={'iou': 0.25})
    monkeypatch.setattr(ev.compare_100, 'evaluate_pair', lambda args, rows: report)
    result = ev.compare(None, [])
    assert result['models'] == dict(c16_100={'iou': 0.5}, c16_798={'iou': 0.75})
    assert result['c16_798_minus_c16_100'] == {'iou': 0.25}
