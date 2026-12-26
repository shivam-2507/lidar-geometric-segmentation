import copy
import json
import sys
import types

import numpy as np
import pytest

from learned.legacy import prepare_100 as prep
from learned import prepare_cohort as cohort


def make_plan(segment='example'):
    ledger = json.loads(prep.LEDGER.read_text())
    job = dict(split='train', timestamps=list(range(16)), sources={k: {} for k in prep.COMPONENTS})
    plan = dict(seed=42, segments={segment: job}, development_test=ledger['test'],
                final=['unseen-1', 'unseen-2'], previously_inspected=ledger['previous_exposures'] + ledger['final'])
    return plan, ledger


def test_split_completeness_and_exposures():
    plan, ledger = make_plan()
    assert not prep.validate_plan(plan, ledger)
    job = plan['segments'].pop('example')
    for segment in ledger['val'] + ledger['test'] + ledger['final'] + plan['final']:
        plan['segments'][segment] = job
        with pytest.raises(ValueError, match='leakage'):
            prep.validate_plan(plan, ledger)
        del plan['segments'][segment]
    plan['segments'] = {str(i): job for i in range(100)}
    plan['segments'].update({s: dict(job, split='val') for s in ledger['val']})
    assert not prep.validate_plan(plan, ledger)
    plan['final_timestamps'] = {s: list(range(16)) for s in plan['final']}
    assert prep.validate_plan(plan, ledger)
    plan['final'] = [ledger['train'][0], 'unseen-2']
    with pytest.raises(ValueError, match='leakage'):
        prep.validate_plan(plan, ledger)


def test_timestamp_and_source_hash_checks(tmp_path, monkeypatch):
    plan, _ = make_plan()
    job = plan['segments']['example']
    raw = tmp_path / 'component.parquet'
    raw.write_bytes(b'content')
    job['sources'] = {k: dict(path=str(raw), sha256=prep.file_sha256(raw)) for k in prep.COMPONENTS}
    keys = [('example', i, 1) for i in reversed(range(17))]
    monkeypatch.setattr(prep, '_key_rows', lambda *args: (keys, None))
    selected = sorted(keys, key=lambda k: prep.rank(42, 'example', k[1]))[:16]
    job['timestamps'] = sorted(k[1] for k in selected)
    prep.verify_sources('example', job, 42)
    job['timestamps'][-1] += 1
    with pytest.raises(ValueError, match='Timestamps'):
        prep.verify_sources('example', job, 42)
    raw.write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest'):
        prep.verify_sources('example', job, 42)


def test_atomic_resume_uses_verified_archive_and_rejects_tampering(tmp_path, monkeypatch):
    """Simulate a failure between returns with SDK payloads mocked, using the real archive writer."""
    (tmp_path / 'samples').mkdir()
    segment, stamp = 'example', 7
    key = segment, stamp, 1
    job = dict(split='train', timestamps=[stamp], sources={k: dict(path=k, sha256='test') for k in prep.COMPONENTS})
    source = dict(zip(cohort.KEYS, key))
    raw = np.zeros((64, 2650, 3), np.float32)
    raw[1, 7, 0] = 8
    raw[4, 9, 0] = 70
    for ret in (1, 2):
        field = f'[LiDARComponent].range_image_return{ret}'
        source[field + '.values'] = raw.ravel()
        source[field + '.shape'] = raw.shape
    valid = raw[..., 0] > 0
    frame = dict(valid_mask=valid, pixel_indices=np.argwhere(valid), motion_compensated=True,
                 points=np.array([[8, 0, 0], [70, 0, 0]], np.float32), semantic_labels=np.array([18, 20]))
    api = types.ModuleType('geometric.data_parser')
    api.matching_component_row = lambda *a, **kw: {}
    monkeypatch.setitem(sys.modules, 'geometric.data_parser', api)
    monkeypatch.setattr(cohort, '_payloads', lambda *a, **kw: (source for _ in [1]))
    calls = []

    def decode(*args, return_index, **kwargs):
        calls.append(return_index)
        if calls == [1, 2]:
            raise RuntimeError('interrupted')
        return frame

    api.convert_waymo_frame = decode
    with pytest.raises(RuntimeError, match='interrupted'):
        prep.process_job(tmp_path, segment, job)
    rows, stats = prep.process_job(tmp_path, segment, job)
    assert calls == [1, 2, 2]
    assert stats[0]['by_distance']['0-20']['positive'] == stats[0]['by_distance']['60+']['ignored'] == 1
    assert [row['return_index'] for row in rows] == [1, 2]
    _, reproduced = prep.process_job(tmp_path, segment, job)
    assert stats == reproduced and calls == [1, 2, 2]
    path = tmp_path / rows[0]['path']
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match='mismatch'):
        prep.process_job(tmp_path, segment, job)


def test_additive_state_and_existing_outputs(tmp_path, monkeypatch):
    # The worker is exercised separately. Simulate inventory growth and an interrupted pilot.
    plan, _ = make_plan()
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    output = tmp_path / 'new'
    frozen = tmp_path / 'cohort.json'
    frozen.write_text(json.dumps({'objects': {'example': {}, 'later': {}}}))
    monkeypatch.setattr(prep, 'FROZEN', frozen)
    monkeypatch.setattr(prep, 'verify_frozen_plan', lambda *args, **kwargs: None)
    monkeypatch.setattr(prep, 'verify_sources', lambda *a: None)
    # This unit test exercises state transitions, not Linux /proc RAM discovery.
    monkeypatch.setattr(prep, 'available_ram', lambda: 8 * 2**30)
    monkeypatch.setattr(prep, '_identity', lambda *a: {'schema': 1})
    monkeypatch.setattr(prep, 'batches', lambda *a: (_ for _ in ()).throw(RuntimeError('pilot interrupted')))
    with pytest.raises(RuntimeError, match='interrupted'):
        prep.prepare(plan_path, output, 1)
    appended = copy.deepcopy(plan)
    appended['segments']['later'] = appended['segments']['example']
    plan_path.write_text(json.dumps(appended))
    with pytest.raises(RuntimeError, match='interrupted'):
        prep.prepare(plan_path, output, 1)
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='Previously bound'):
        prep.prepare(plan_path, output, 1)
    existing = tmp_path / 'existing'
    existing.mkdir()
    (existing / 'manifest.json').write_text('original')
    with pytest.raises(ValueError, match='empty directory'):
        prep.prepare(plan_path, existing, 1)
    assert [file.name for file in existing.iterdir()] == ['manifest.json']

def test_partial_plan_matches_published_source_objects_timestamps_and_reservations():
    frozen = json.loads(prep.FROZEN.read_text())
    s = frozen['train'][0]
    job = dict(split='train', timestamps=frozen['timestamps'][s],
               sources={part: dict(path='/mnt/raw/' + obj['name']) for part, obj in frozen['objects'][s].items()})
    plan = {k: frozen[k] for k in ('seed', 'previously_inspected', 'development_test', 'final', 'final_objects')}
    plan['segments'] = {s: job}
    prep.verify_frozen_plan(plan, frozen)
    with pytest.raises(ValueError, match='reservation'):
        prep.verify_frozen_plan(dict(plan, final=[]), frozen)
    with pytest.raises(ValueError, match='identities'):
        prep.verify_frozen_plan(dict(plan, final_objects={}), frozen)
    job['timestamps'] = list(range(16))
    with pytest.raises(ValueError, match='timestamps'):
        prep.verify_frozen_plan(plan, frozen)
    job['timestamps'] = frozen['timestamps'][s]
    job['sources']['labels']['path'] = '/mnt/raw/' + frozen['final_objects'][frozen['final'][0]]['labels']['name']
    with pytest.raises(ValueError, match='source object'):
        prep.verify_frozen_plan(plan, frozen)
