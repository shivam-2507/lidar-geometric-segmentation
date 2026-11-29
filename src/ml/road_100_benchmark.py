"""Matched independent-return ML timing in a fresh Linux/CUDA worker per checkpoint."""
import platform
import resource
from time import perf_counter_ns

import numpy as np

from src.hybrid.cohort import check_archive
from src.hybrid.fusion import decisions
from src.hybrid.performance import percentiles, process_gpu_mib
from src.hybrid.predict import load_inputs, point_logits
from .predict import TorchRunner


def measure(checkpoint, rows, seconds):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.cuda.get_device_properties(0)
    budget = 8 * 2**30
    torch.cuda.set_per_process_memory_fraction(budget / device.total_memory, 0)
    runner = TorchRunner(checkpoint, 'cuda')
    returns = {1: [], 2: []}
    pair_times, pair_compute = [], []
    for row in rows[:20]:
        decisions(point_logits(runner, load_inputs(row['path'])))
    process_usage = [process_gpu_mib()]
    start = perf_counter_ns()
    elapsed = 0
    while elapsed < seconds:
        for i in range(0, len(rows), 2):
            pair = rows[i:i+2]
            t0 = perf_counter_ns()
            samples = [load_inputs(row['path']) for row in pair]
            t1 = perf_counter_ns()
            masks = []
            for row, sample in zip(pair, samples):
                begin = perf_counter_ns()
                mask = decisions(point_logits(runner, sample))
                end = perf_counter_ns()
                returns[row['return_index']].append((end - begin) / 1e6)
                masks.append(mask)
            for row, sample, mask in zip(pair, samples, masks):
                check_archive(row, sample)
                if len(mask) != row['valid_points']:
                    raise ValueError('Invalid output point correspondence')
            pair_times.append((end - t0) / 1e6)
            pair_compute.append((end - t1) / 1e6)
        elapsed = (perf_counter_ns() - start) / 1e9
    process_usage.append(process_gpu_mib())
    observed = [x for x in process_usage if x is not None]
    peak_reserved = torch.cuda.max_memory_reserved()
    runner.close()
    return dict(batch_size=1, precision='FP32', tf32=False, gpu=device.name, platform=platform.platform(),
                cuda=torch.version.cuda, torch=str(torch.__version__), cudnn=torch.backends.cudnn.version(),
                warmup_returns=min(len(rows), 20), duration_s=elapsed, frames=len(pair_times),
                return_compute={k: percentiles(v) for k, v in returns.items()},
                paired_archive_to_masks=percentiles(pair_times), paired_prepared_to_masks=percentiles(pair_compute),
                frames_per_second=len(pair_times)/elapsed, returns_per_second=2*len(pair_times)/elapsed,
                host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(), torch_peak_reserved_bytes=peak_reserved,
                sampled_process_gpu_mib=process_usage, allocator_cap_bytes=budget,
                observed_within_budget=(peak_reserved <= budget and max(observed)*2**20 <= budget
                                        if observed else None))
