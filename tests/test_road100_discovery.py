"""Public metadata checks do not require licenses, Parquet payloads, or the SDK."""
from copy import deepcopy
import json

import pytest

from learned.legacy.discover_100 import LEDGER, PRIOR, diverse, validate


@pytest.fixture
def cohort():
    return json.loads(LEDGER.read_text()), json.loads(PRIOR.read_text())


def test_freeze_and_selection_replay(cohort):
    ledger, prior = cohort
    validate(ledger, prior)
    assert len(ledger['train']) == 100
    assert diverse(dict(reversed(list(ledger['training_profiles'].items()))), prior['train']) == ledger['train']
    assert set(ledger['training_profiles']).isdisjoint(set(ledger['val'] + ledger['development_test'] + ledger['final'] + prior['final']))


@pytest.mark.parametrize('edit', ['train_exposed', 'final_exposed', 'duplicated_time', 'wrong_raw_split', 'missing_sealed_time'])
def test_reject_split_or_identity_change(cohort, edit):
    ledger, prior = cohort
    bad = deepcopy(ledger)
    first = bad['train'][-1]
    if edit == 'train_exposed':
        bad['train'][-1] = prior['final'][0]
    elif edit == 'final_exposed':
        bad['final'][0] = prior['test'][0]
    elif edit == 'duplicated_time':
        bad['timestamps'][first][0] = bad['timestamps'][first][1]
    elif edit == 'wrong_raw_split':
        source = bad['objects'][first]['lidar']
        source['name'] = source['name'].replace('training', 'validation')
    elif edit == 'missing_sealed_time':
        del bad['final_timestamps'][bad['final'][0]]
    with pytest.raises(ValueError):
        validate(bad, prior)
