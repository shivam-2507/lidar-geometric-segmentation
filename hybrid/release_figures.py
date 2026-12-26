"""Render the release validation figures from scored points and benchmark records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


INK = '#182c37'
MUTED = '#4f646e'
TEAL = '#08756a'
PURPLE = '#67518e'
ORANGE = '#be4c19'
LIGHT = '#b5c2c6'
ACCENT = '#206e99'


def tradeoff(validation, timing_files, output):
    names = (
        ('ml', 'neural', 'C16 · independent echoes'),
        ('paired-ml', 'context_only', 'C16 · second-return context'),
        ('rule-reference', 'frozen_rule', 'Frozen rule · original connectivity'),
        ('rule', 'frozen_rule', 'Frozen rule · indexed connectivity'),
        ('tuned', 'tuned_rule', 'Tuned rule · independent echoes'),
        ('paired', 'selected', 'Selected hybrid · second-return context'),
    )
    accuracy = json.loads(validation.read_text())
    benchmarks = {}
    expected_archives = set(accuracy['archive_sha256'])
    for path in timing_files:
        timing = json.loads(path.read_text())
        if (timing['checkpoint_sha256'] != accuracy['checkpoint_sha256']
                or {s['sha256'] for s in timing['samples']} != expected_archives
                or timing['split'] != 'val' or timing['precision'] != 'FP32'):
            raise ValueError('Timing and accuracy must describe the same checkpoint and validation cohort')
        for record in timing['results']:
            if record['allocator_cap_bytes'] == 8 * 2**30:
                method = record['method']
                if method == 'paired' and record['second_input'] == 'independent' and record['thresholds'] == [.4, .4]:
                    method = 'tuned'
                if method in benchmarks:
                    raise ValueError('Duplicate 8 GiB measurement')
                benchmarks[method] = record

    fig = plt.figure(figsize=(11.4, 5.0))
    grid = fig.add_gridspec(1, 2, left=.32, right=.95, top=.70, bottom=.19, wspace=.36)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    methods = [n[2] for n in names]
    for axis in axes:
        axis.set_ylim(len(names) - .45, -.55)
        axis.set_yticks(range(len(names)))
        axis.tick_params(axis='both', length=0, pad=8)
        axis.grid(axis='x', color='#dbe2e4', linewidth=.8)
        axis.spines[['top', 'left', 'right']].set_visible(False)
        axis.spines['bottom'].set_color(LIGHT)
    axes[0].set_yticklabels(methods, ha='right', color=INK, fontsize=10)
    axes[1].set_yticklabels([])
    for i, (timed_name, scored_name, _) in enumerate(names):
        latency = benchmarks[timed_name]['archive_to_masks']['p95_ms']
        iou = 100 * accuracy['methods'][scored_name]['road_iou']
        color = TEAL if i == len(names) - 1 else ACCENT
        for axis, value, label in zip(axes, (iou, latency), (f'{iou:.2f}%', f'{latency:.1f}')):
            axis.scatter(value, i, color=color, edgecolor='white', linewidth=1, s=85, zorder=3)
            axis.annotate(label, (value, i), xytext=(8, 0), textcoords='offset points',
                          va='center', fontsize=9, color=color, fontweight='bold')
    axes[0].set_xlim(68.1, 70.85)
    axes[0].set_xticks((68.5, 69, 69.5, 70, 70.5))
    axes[1].set_xlim(0, max(r['archive_to_masks']['p95_ms'] for r in benchmarks.values()) * 1.24)
    axes[1].xaxis.set_major_locator(MaxNLocator(5))
    for axis, title in zip(axes, ('Road IoU (%)', 'Frame latency, p95 (ms)')):
        axis.set_title(title, fontsize=12, loc='left', pad=10, color=INK, fontweight='bold')
    fig.text(.055, .90, 'Validation accuracy and workstation latency', fontsize=21, color=INK, weight='bold')
    fig.text(.055, .825, 'Three Waymo scenes  ·  48 two-return frames  ·  batch one  ·  FP32',
             color=MUTED, fontsize=11)
    fig.text(.055, .052, 'Accuracy from pooled labeled points. Latency from warm-cache archives to both point masks on RTX 5090, with an 8 GiB PyTorch allocator cap.',
             color=MUTED, fontsize=9)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def point_cloud(example, output):
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.082, right=.981, top=.836, bottom=.145, wspace=.06, hspace=.20)
    extent = 45
    with np.load(example, allow_pickle=False) as data:
        for row, ret in enumerate((1, 2)):
            xy = data[f'xy{ret}']
            target = data[f'target{ret}']
            keep = np.all(np.abs(xy) <= extent, axis=1) & (target >= 0)
            xy, target = xy[keep], target[keep]
            ml, paired = (data[f'{name}{ret}'][keep] for name in ('ml', 'paired'))
            for col, (axis, prediction) in enumerate(zip(axes[row], (None, ml, paired))):
                axis.set_facecolor('#f7f9fa')
                axis.set_aspect('equal', adjustable='box')
                axis.set_xlim(-extent, extent)
                axis.set_ylim(-extent, extent)
                axis.set_xticks((-40, -20, 0, 20, 40))
                axis.set_yticks((-40, -20, 0, 20, 40))
                axis.tick_params(labelsize=8, length=0, pad=4, colors=MUTED)
                axis.spines[:].set_color('#d8e0e2')
                axis.axhline(0, color='#e3e7e8', linewidth=.5, zorder=0)
                axis.axvline(0, color='#e3e7e8', linewidth=.5, zorder=0)
                if prediction is None:
                    groups = [(target == 0, LIGHT, .7), (target == 1, TEAL, .85)]
                    summary = f'{np.count_nonzero(target == 1):,} road points'
                else:
                    fp, fn = (prediction == 1) & (target == 0), (prediction == 0) & (target == 1)
                    groups = [(prediction == target, LIGHT, .65), (fn, PURPLE, 1), (fp, ORANGE, 1)]
                    summary = f'{int(fp.sum()):,} false roads   ·   {int(fn.sum()):,} missed'
                for mask, color, alpha in groups:
                    pts = xy[mask]
                    axis.scatter(pts[:, 0], pts[:, 1], s=1.1 if ret == 1 else 2.4,
                                 color=color, alpha=alpha, edgecolors='none')
                axis.set_title(summary, fontsize=9, color=MUTED, pad=4)
                if col == 0:
                    axis.set_ylabel(f'Return {ret}\nLeft (m)', color=INK)
                if row == 1 and col == 1:
                    axis.set_xlabel('Forward (m)', fontsize=10, color=INK)
        ident = f"{data['segment'].item()}   ·   {data['timestamp'].item()} μs"
    for axis, label in zip(axes[0], ('Semantic reference', 'Independent C16 errors', 'Selected hybrid errors')):
        position = axis.get_position()
        fig.text(position.x0 + position.width / 2, .887, label, ha='center', color=INK,
                 fontsize=12, weight='bold')
    fig.text(.048, .945, 'Road decisions on one validation frame', color=INK,
             fontsize=21, weight='bold')
    legend = [Line2D([], [], linestyle='', marker='o', markersize=6, color=c, label=l)
              for c, l in ((TEAL, 'Reference road'), (ORANGE, 'False road'),
                           (PURPLE, 'Missed road'), (LIGHT, 'Other reference / correct prediction'))]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .037),
               ncol=4, frameon=False, fontsize=9, handletextpad=.3)
    fig.text(.5, .018, f'First validation frame by segment and timestamp   ·   {ident}   ·   Counts within ±45 m in each axis, eligible labels only',
             color=MUTED, fontsize=8, ha='center')
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figure', choices=('tradeoff', 'point-cloud'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--example', type=Path, default=Path('runs/release-export/validation-example.npz'))
    parser.add_argument('--validation', type=Path, default=Path('experiments/rtx5090/history/docs/project/release/paired-validation.json'))
    parser.add_argument('--timings', type=Path, nargs='+', default=[
        Path('experiments/rtx5090/history/docs/project/hybrid/performance-rtx-baselines.json'),
        Path('experiments/rtx5090/history/docs/project/hybrid/performance-rtx-independent-tuned.json'),
        Path('experiments/rtx5090/history/docs/project/hybrid/performance-rtx-paired.json')])
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.figure == 'point-cloud':
        point_cloud(args.example, args.output)
    else:
        tradeoff(args.validation, args.timings, args.output)


if __name__ == '__main__':
    main()
