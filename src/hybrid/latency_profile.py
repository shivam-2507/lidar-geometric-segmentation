"""Diagnostic synchronized stage timings on validation, outside the headline replay."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch

from . import paired_return
from . import predict as single
from .benchmark import paired_rows
from .cohort import check_archive
from .performance import percentiles, validation_rows
from .predict import TorchRunner, digest, load_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('manifest', 'checkpoint', 'paired', 'output'):
        p.add_argument('--' + field, required=True, type=Path)
    p.add_argument('--archives', type=Path, help='Pinned archive ledger for a relocated validation set')
    a = p.parse_args()
    if a.output.exists():
        p.error('Choose a fresh path')
    cfg = paired_return.read_spec(a.paired, a.checkpoint)
    rows = paired_rows(validation_rows(a.manifest, cfg['manifest_sha256'], a.archives), 0)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    stages = defaultdict(int)
    traces = defaultdict(list)

    def timed(name, call):
        def measured(*args, **kwargs):
            start = perf_counter_ns()
            output = call(*args, **kwargs)
            stages[name] += perf_counter_ns() - start
            return output
        return measured

    class ProfileRunner(TorchRunner):
        @torch.inference_mode()
        def infer(self):
            # These barriers deliberately split the normal synchronous round-trip.
            start = perf_counter_ns()
            device_input = torch.from_numpy(self.input_buffer[None]).to(self.device)
            torch.cuda.synchronize()
            transferred = perf_counter_ns()
            device_output = self.model(device_input)
            torch.cuda.synchronize()
            executed = perf_counter_ns()
            output = device_output.cpu().numpy()
            stages['host_to_device'] += transferred-start
            stages['cnn'] += executed-transferred
            stages['device_to_host'] += perf_counter_ns()-executed
            return output

    runner = ProfileRunner(a.checkpoint, 'cuda')
    try:
        with ExitStack() as stack:
            for module, field, name in [
                    (single, 'prepare_input', 'make_image'), (paired_return, 'prepare_input', 'make_image'),
                    (paired_return, 'validate_sample', 'check_echo'), (paired_return, 'geometry_features', 'geometry'),
                    (paired_return, 'rule_evidence', 'geometry_rule')]:
                stack.enter_context(patch.object(module, field, timed(name, getattr(module, field))))
            # First two pairs warm the kernels and populate working buffers.
            for i in list(range(0, 4, 2)) + list(range(0, len(rows), 2)):
                stages.clear()
                pair = rows[i:i+2]
                for r in pair:
                    if digest(r['path']) != r['sha256']:
                        raise ValueError('Archive digest mismatch')
                start = perf_counter_ns()
                samples = timed('input_io', lambda: [load_inputs(r['path']) for r in pair])()
                scores = paired_return.predict_pair(runner, *samples, cfg)
                for s, t in zip(scores, cfg['thresholds']):
                    timed('threshold', paired_return.decisions)(s, t)
                total = perf_counter_ns()-start
                stages['gather_overlay_and_other'] = total-sum(stages.values())
                stages['archive_to_masks'] = total
                for name, value in stages.items():
                    traces[name].append(value/1e6)
                for row, sample in zip(pair, samples):
                    check_archive(row, sample)
    finally:
        runner.close()
    report = dict(scope='Diagnostic two-return stages with additional CUDA barriers. All validation frames.',
                  checkpoint_sha256=digest(a.checkpoint), spec_sha256=digest(a.paired),
                  manifest_sha256=digest(a.manifest), profiler_sha256=digest(__file__),
                  torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  stage_ms={k: percentiles(v[2:]) for k, v in traces.items()}, frames=len(rows)//2)
    with a.output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
