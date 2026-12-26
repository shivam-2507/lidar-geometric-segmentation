import json

import pytest

from learned.legacy.compare_100 import cohort_rows


def final_manifest(tmp_path):
    times = {'scene1': list(range(16)), 'scene2': list(range(20, 36))}
    rows = [dict(segment=s, timestamp=t, laser=1, return_index=r, split='test',
                 path=f'{s}-{t}-{r}.npz', sha256='test') for s, ts in times.items()
            for t in ts for r in (1, 2)]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(rows))
    return manifest, times, rows


def test_final_keys_checked_before_opening_payload(tmp_path):
    manifest, timestamps, _ = final_manifest(tmp_path)
    rows = cohort_rows(manifest, 'final', list(timestamps), timestamps)
    assert len(rows) == 64
    assert [r['return_index'] for r in rows[:2]] == [1, 2]
    changed = {**timestamps, 'scene1': [*range(15), 999]}
    with pytest.raises(ValueError, match='timestamp'):
        cohort_rows(manifest, 'final', list(timestamps), changed)


def test_final_requires_complete_pairs(tmp_path):
    manifest, ts, rows = final_manifest(tmp_path)
    manifest.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match='Incomplete pair'):
        cohort_rows(manifest, 'final', list(ts), ts)


def test_final_materializer_checks_decision_policy_before_resolving_objects(tmp_path, monkeypatch):
    import sys
    from learned.legacy import prepare_final_100 as final
    from learned.legacy.compare_100 import BASELINE_SHA

    plan_file = tmp_path / 'plan.json'
    plan_file.write_text(json.dumps({'segments': {}, 'final': ['scene1', 'scene2']}))
    freeze_file = tmp_path / 'freeze.json'
    freeze_file.write_text(json.dumps(dict(final=['scene1', 'scene2'], baseline_sha256=BASELINE_SHA,
                                           policy='road-v1', thresholds=[0.5, 0.2])))
    monkeypatch.setattr(sys, 'argv', ['prepare_final_100', '--plan', str(plan_file),
                                      '--freeze', str(freeze_file), '--cache', str(tmp_path)])
    monkeypatch.setattr(final, 'resolve', lambda *args: pytest.fail('Opened a reserved source'))
    with pytest.raises(ValueError, match='checkpoint freeze'):
        final.main()
