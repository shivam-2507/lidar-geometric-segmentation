"""Local PyTorch training; no Waymo SDK or Colab dependency."""
import argparse
from dataclasses import asdict
import json
import hashlib
import os
from pathlib import Path
import random
from datetime import datetime, timezone
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .config import ModelConfig
from .dataset import ScanDataset
from .model import RangeNet
from .metrics import BinaryMetrics


def masked_loss(logits, target):
    valid = target >= 0
    # Mask before reduction; clamp avoids treating ignored targets as negatives.
    losses = F.binary_cross_entropy_with_logits(logits[:, 0].float(),
                                               target.clamp_min(0).float(), reduction='none')
    return (losses * valid).sum() / valid.sum().clamp_min(1)


@torch.inference_mode()
def evaluate(model, loader, device, config):
    model.eval()
    metrics = BinaryMetrics()
    cutoff = np.log(config.threshold / (1-config.threshold))
    for x, target in loader:
        logits = model(x.to(device, non_blocking=True))[:, 0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite validation logits')
        metrics.update((logits >= cutoff).cpu().numpy(), target.numpy())
    return metrics.compute()


def load_checkpoint(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(checkpoint['config'])
    model = RangeNet(config).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval(), config, checkpoint


def save_checkpoint(checkpoint, path):
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def save_history(history, output):
    temporary = output / 'history.tmp'
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in history))
    temporary.replace(output / 'history.jsonl')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--policy', choices=['road-v1'], required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--transfer-size', type=int, help='Load this many samples at once into a reusable full batch')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume')
    p.add_argument('--amp', choices=['off', 'fp16', 'bf16'], default='bf16')
    p.add_argument('--scheduler', choices=['none', 'plateau'], default='none')
    p.add_argument('--patience', type=int, default=0, help='Early-stop after this many unimproved epochs (0 disables)')
    p.add_argument('--deterministic', action='store_true',
                   help='Use the expanded C16 deterministic kernels and per-epoch shuffle seed')
    args = p.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.lr <= 0 or args.patience < 0:
        p.error('Invalid training hyperparameters')
    if args.transfer_size is not None and (args.transfer_size < 1 or args.batch_size % args.transfer_size):
        p.error('Transfer size must be a positive divisor of batch size')
    if torch.device(args.device).type != 'cuda' and args.amp != 'off':
        p.error('Use --amp off on CPU')
    return args


def device_batches(loader, batch_size, device):
    """Assemble full batches without prefetching multiple full batches in host RAM.

    The buffers are reused on the same stream after each training step completes.
    """
    offset = 0
    features = targets = None
    for x, target in loader:
        if features is None:
            features = x.new_empty((batch_size, *x.shape[1:]), device=device)
            targets = target.new_empty((batch_size, *target.shape[1:]), device=device)
        end = offset + len(x)
        features[offset:end].copy_(x, non_blocking=True)
        targets[offset:end].copy_(target, non_blocking=True)
        offset = end
        if offset == batch_size:
            yield features, targets
            offset = 0
    if offset:
        yield features[:offset], targets[:offset]


def main(argv=None):
    started = datetime.now(timezone.utc).isoformat()
    wall_start = perf_counter()
    args = parse_args(argv)
    config = ModelConfig.load(args.config)
    manifest_hash = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = device.type == 'cuda' and not args.deterministic
    train = ScanDataset(args.manifest, 'train', config)
    val = ScanDataset(args.manifest, 'val', config)
    generator = torch.Generator().manual_seed(args.seed)
    options = dict(batch_size=args.transfer_size or args.batch_size, num_workers=args.workers,
                   pin_memory=device.type == 'cuda', persistent_workers=args.workers > 0 and not args.deterministic)
    train_loader = DataLoader(train, shuffle=True, generator=generator, **options)
    val_generator = torch.Generator().manual_seed(args.seed) if args.deterministic else None
    val_loader = DataLoader(val, generator=val_generator, **options)
    model = RangeNet(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=1, threshold=0.0)
        if args.scheduler == 'plateau' else None)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp == 'fp16')
    start, best, best_epoch, history = 0, -1.0, -1, []
    train_options = {k: getattr(args, k) for k in
                     ('batch_size', 'lr', 'seed', 'amp', 'device', 'scheduler', 'patience', 'deterministic')}
    if args.transfer_size is not None:
        train_options['transfer_size'] = args.transfer_size
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((output / name).exists() for name in
                               ('last.pt', 'best.pt', 'run.json', 'config.json', 'history.jsonl')):
        raise ValueError('Output already contains a run; use --resume or a new directory')
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=True)
        saved_config = ModelConfig.from_dict(ckpt['config'])
        if ckpt.get('manifest_sha256') != manifest_hash:
            raise ValueError('Resume manifest mismatch')
        if saved_config != config:
            raise ValueError('Resume config mismatch')
        if ckpt.get('training_options', train_options) != train_options:
            raise ValueError('Resume training options mismatch')
        if 'training_options' not in ckpt and (args.deterministic or scheduler or args.patience):
            raise ValueError('Resume training options mismatch')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scaler.load_state_dict(ckpt['scaler'])
        if scheduler is not None:
            scheduler.load_state_dict(ckpt['scheduler'])
        start, best = ckpt['epoch'] + 1, ckpt['best']
        if 'history' in ckpt:
            history, best_epoch = ckpt['history'], ckpt['best_epoch']
            # last.pt commits each epoch. Recover derived artifacts after interruption.
            if best_epoch == ckpt['epoch']:
                save_checkpoint(ckpt, output / 'best.pt')
            elif not (output / 'best.pt').is_file() and args.deterministic:
                raise ValueError('Missing best checkpoint for an earlier epoch')
            save_history(history, output)
        elif (output / 'history.jsonl').exists():
            history = [json.loads(line) for line in (output / 'history.jsonl').read_text().splitlines()
                       if line.strip()]
            history = [row for row in history if row['epoch'] < start]
            if history:
                best_epoch = max(history, key=lambda row: row['validation']['road_iou'])['epoch']
        torch.set_rng_state(ckpt['rng'].cpu())
        generator.set_state(ckpt['loader_rng'].cpu())
        if device.type == 'cuda' and ckpt['cuda_rng']:
            torch.cuda.set_rng_state_all([state.cpu() for state in ckpt['cuda_rng']])
    config.save(output / 'config.json')
    (output / 'run.json').write_text(json.dumps(dict(arguments=vars(args), torch=str(torch.__version__),
        manifest_sha256=manifest_hash, cudnn=torch.backends.cudnn.version(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cuda=torch.version.cuda, device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None), indent=2))
    for epoch in range(start, args.epochs):
        if args.patience and epoch - 1 - best_epoch >= args.patience:
            break
        if args.deterministic:
            generator.manual_seed(args.seed + epoch)
        epoch_start = perf_counter()
        learning_rate = optimizer.param_groups[0]['lr']
        model.train()
        total_loss, count = 0.0, 0
        batches = (device_batches(train_loader, args.batch_size, device)
                   if args.transfer_size else train_loader)
        for x, target in batches:
            # Empty supervision must not update BatchNorm statistics or AdamW weights.
            n = int((target >= 0).sum())
            if not n:
                continue
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp != 'off',
                                dtype=torch.bfloat16 if args.amp == 'bf16' else torch.float16):
                loss = masked_loss(model(x), target)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * n
            count += n
        if not count:
            raise ValueError('Training split has no usable supervision')
        del x, target
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        validation_start = perf_counter()
        metrics = evaluate(model, val_loader, device, config)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        validation_end = perf_counter()
        if metrics['road_iou'] is None or metrics['tp'] + metrics['fn'] == 0 or metrics['tn'] + metrics['fp'] == 0:
            raise ValueError('Validation road IoU undefined; provide representative labels')
        improved = metrics['road_iou'] > best
        if improved:
            best_epoch = epoch
        best = max(best, metrics['road_iou'])
        if scheduler is not None:
            scheduler.step(metrics['road_iou'])
        record = dict(epoch=epoch, loss=total_loss/count, lr=learning_rate, validation=metrics)
        record.update(train_seconds=validation_start - epoch_start,
                      validation_seconds=validation_end - validation_start)
        if args.transfer_size and device.type == 'cuda':
            record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        history.append(record)
        checkpoint = dict(config=asdict(config), manifest_sha256=manifest_hash, model=model.state_dict(),
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), epoch=epoch, best=best,
            best_epoch=best_epoch, history=history, training_options=train_options,
            scheduler=scheduler.state_dict() if scheduler is not None else None,
            rng=torch.get_rng_state(), loader_rng=generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
        save_checkpoint(checkpoint, output / 'last.pt')
        if improved:
            save_checkpoint(checkpoint, output / 'best.pt')
        save_history(history, output)
        print(json.dumps(record), flush=True)
    timing = dict(started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                  wall_seconds=perf_counter() - wall_start, first_epoch_index=start,
                  epochs_completed=len(history) - start,
                  training_seconds=sum(row['train_seconds'] for row in history[start:]),
                  validation_seconds=sum(row['validation_seconds'] for row in history[start:]))
    with (output / 'timing.jsonl').open('a') as stream:
        print(json.dumps(timing), file=stream)
    print(json.dumps(timing), flush=True)


if __name__ == '__main__':
    main()
