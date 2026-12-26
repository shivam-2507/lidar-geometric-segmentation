"""Exercise the manual-launch gates and epoch-boundary recovery without training."""
from dataclasses import asdict
import json

import pytest
import torch

from learned import train
from learned.legacy import train_100
from learned.config import ModelConfig
from learned.model import RangeNet


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    frozen = json.loads(train_100.FROZEN.read_text())
    cohort = {key: frozen[key] for key in ('seed', 'development_test', 'previously_inspected',
                                           'final', 'final_objects', 'final_timestamps')}
    segments = {}
    for role in ('train', 'val'):
        for s in frozen[role]:
            sources = {key: dict(path='/mnt/waymo/' + obj['name'], sha256='raw-digest')
                       for key, obj in frozen['objects'][s].items()}
            segments[s] = dict(split=role, timestamps=frozen['timestamps'][s], sources=sources)
    cohort['segments'] = segments
    rows = [dict(segment=s, split=e['split'], timestamp=t, laser=1, return_index=r,
                 path=f'{s}-{t}-{r}.npz', sha256='archive-digest', sources=e['sources'])
            for s, e in segments.items() for t in e['timestamps'] for r in (1, 2)]
    digest = train_100.file_sha256
    monkeypatch.setattr(train_100, 'file_sha256', lambda path:
                        'archive-digest' if str(path).endswith('.npz') else digest(path))

    def write(complete=True):
        plan = tmp_path / 'plan.json'
        manifest = tmp_path / 'manifest.json'
        plan.write_text(json.dumps(cohort))
        manifest.write_text(json.dumps(rows))
        (tmp_path / 'dataset-summary.json').write_text(json.dumps(dict(
            complete=complete, plan_sha256=digest(plan), manifest_sha256=digest(manifest),
            cohort_sha256=digest(train_100.FROZEN))))
        return plan, tmp_path

    return cohort, rows, write


def test_cohort_gate(dataset):
    _, rows, write = dataset
    assert train_100.check_dataset(*write())['samples'] == {'train': 3200, 'val': 96}
    with pytest.raises(ValueError, match='Incomplete dataset'):
        train_100.check_dataset(*write(complete=False))
    rows[-1]['sha256'] = 'different'
    with pytest.raises(ValueError, match='digest mismatch'):
        train_100.check_dataset(*write())
    rows.pop()
    with pytest.raises(ValueError, match='Missing 1 planned'):
        train_100.check_dataset(*write())


@pytest.mark.parametrize('change', ['training_in_final', 'old_final', 'one_final', 'old_test_in_train'])
def test_exposure_gate(dataset, change):
    cohort, _, write = dataset
    first = next(s for s, job in cohort['segments'].items() if job['split'] == 'train')
    if change == 'training_in_final':
        cohort['final'][0] = first
    elif change == 'old_final':
        cohort['final'][0] = cohort['previously_inspected'][-1]
    elif change == 'one_final':
        cohort['final'].pop()
    else:
        cohort['segments'][cohort['development_test'][0]] = cohort['segments'].pop(first)
    with pytest.raises(ValueError, match='leakage|incomplete'):
        train_100.check_dataset(*write())


def test_wrong_training_scene_and_final_timestamps(dataset):
    cohort, _, write = dataset
    first = next(s for s, job in cohort['segments'].items() if job['split'] == 'train')
    cohort['segments']['unpublished-training-scene'] = cohort['segments'].pop(first)
    with pytest.raises(ValueError, match='published cohort'):
        train_100.check_dataset(*write())
    cohort['segments'][first] = cohort['segments'].pop('unpublished-training-scene')
    cohort['final_timestamps'][cohort['final'][0]].pop()
    with pytest.raises(ValueError, match='timestamp reservation'):
        train_100.check_dataset(*write())


def test_manual_commands_and_c16():
    model = ModelConfig.load(train_100.MODEL)
    assert model == ModelConfig(64, 2650)
    assert sum(p.numel() for p in RangeNet(model).parameters()) == 72225
    for phase in ('launch', 'resume'):
        args = train.parse_args(train_100.training_args(phase, train_100.PREPARED, train_100.OUTPUT))
        assert args.scheduler == 'plateau' and args.patience == 6 and args.deterministic
        assert (args.seed, args.epochs, args.batch_size, args.lr, args.amp) == (42, 18, 4, .001, 'bf16')
        assert args.resume == (str(train_100.OUTPUT / 'last.pt') if phase == 'resume' else None)


def test_resume_after_last_rename_repairs_history_and_best(tmp_path):
    # A completed epoch with no stored best/history simulates a crash just after last.pt commit.
    config = ModelConfig(4, 4)
    config_path = tmp_path / 'model.json'
    config.save(config_path)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([dict(split=s, segment=s, path=s + '.npz') for s in ('train', 'val')]))
    output = tmp_path / 'run'
    output.mkdir()
    last = output / 'last.pt'
    argv = ['--manifest', str(manifest), '--config', str(config_path), '--output', str(output),
            '--policy', 'road-v1', '--device', 'cpu', '--amp', 'off', '--epochs', '1', '--workers', '0',
            '--scheduler', 'plateau', '--patience', '6', '--resume', str(last)]
    args = train.parse_args(argv)
    model = RangeNet(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=1)
    scheduler.step(.5)
    history = [dict(epoch=0, lr=.001, loss=1.0, validation=dict(road_iou=.5))]
    options = {k: getattr(args, k) for k in
               ('batch_size', 'lr', 'seed', 'amp', 'device', 'scheduler', 'patience', 'deterministic')}
    train.save_checkpoint(dict(config=asdict(config), manifest_sha256=train_100.file_sha256(manifest),
                               model=model.state_dict(), optimizer=optimizer.state_dict(), scaler={},
                               scheduler=scheduler.state_dict(), training_options=options, epoch=0,
                               best=.5, best_epoch=0, history=history, rng=torch.get_rng_state(),
                               loader_rng=torch.Generator().get_state(), cuda_rng=[]), last)
    train.main(argv)
    assert (output / 'history.jsonl').read_text().splitlines() == [json.dumps(history[0])]
    repaired = torch.load(output / 'best.pt', weights_only=True)
    assert repaired['scheduler'] == scheduler.state_dict() and repaired['epoch'] == 0
    with pytest.raises(ValueError, match='options mismatch'):
        train.main(argv + ['--lr', '.01'])
