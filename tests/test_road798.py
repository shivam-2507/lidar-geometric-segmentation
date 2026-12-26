import json

import pytest

from learned import discover_798 as full
from learned.legacy import discover_100 as base, prepare_100 as prep


def test_full_training_partition():
    original = json.loads(base.LEDGER.read_text())
    names = original['train'] + [str(i) for i in range(698)]
    parts = {p: {s: {'name': f'training/{p}/{s}.parquet'} for s in names}
             for p in base.COMPONENTS.values()}
    catalog = {'training': parts}
    cohort = full.expand(catalog, original)
    for s in names:
        cohort['timestamps'].setdefault(s, list(range(16)))
    prior = json.loads(base.PRIOR.read_text())
    base.validate(cohort, prior, train_count=798)
    assert cohort['final'] == original['final']
    assert cohort['val'] == original['val']
    assert len(original['timestamps']) == 103
    with pytest.raises(ValueError, match='split/exposure'):
        base.validate(cohort, prior)
    plan = dict(cohort, segments={
        s: dict(split='train' if s in names else 'val', timestamps=cohort['timestamps'][s],
                sources=objects) for s, objects in cohort['objects'].items()})
    assert prep.validate_plan(plan, prior, train_count=798)
    plan['segments'].pop('0')
    assert not prep.validate_plan(plan, prior, train_count=798)
    del parts['lidar']['0']
    with pytest.raises(ValueError, match='798 complete'):
        full.expand(catalog, original)


def test_transfer_chunks_preserve_order_and_partial_batch(tmp_path):
    import torch
    from learned import train
    from learned.legacy import train_100
    args = train.parse_args(train_100.training_args('launch', tmp_path, tmp_path, train_count=798))
    assert args.batch_size == 729 and args.transfer_size == 27
    x = torch.arange(1511)
    chunks = [(c, -c) for c in x.split(args.transfer_size)]
    seen = []
    for features, labels in train.device_batches(chunks, args.batch_size, 'cpu'):
        assert torch.equal(-features, labels)
        seen.append(features.clone())
    assert list(map(len, seen)) == [729, 729, 53]
    assert torch.equal(torch.cat(seen), x)
