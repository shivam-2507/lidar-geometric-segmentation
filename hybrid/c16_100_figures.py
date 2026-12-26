"""Render C16-100 validation figures from scored real scans and the archived metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from learned.targets import build_road_targets
from .fusion import decisions
from .predict import digest


LABELS = dict(ml='C16 only', original='Original rule', independent='Independent rule',
              paired='Paired rule', context_calibrated='Context only', tile_suppression='Tile suppression')
INK = '#172d39'
MUTED = '#485d69'
ACCENT = '#106e83'
ORANGE = '#c15c15'
PURPLE = '#7058a4'
GRAY = '#acb9c0'


def read(path):
    return json.loads(path.read_text())


def finish(fig, output):
    fig.savefig(output, dpi=175, facecolor='white', bbox_inches='tight', pad_inches=.22)
    plt.close(fig)


def accuracy(methods, output):
    names = list(methods)
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1), sharey=True)
    fig.subplots_adjust(top=.78, left=.19, right=.96, bottom=.17, wspace=.27)
    y = np.arange(len(names))
    for ret, ax in enumerate(axes):
        rows = [methods[n]['by_return'][str(ret)] if ret else methods[n]['metrics'] for n in names]
        values = np.array([100 * row['road_iou'] for row in rows])
        span = max(1., np.ptp(values))
        ax.axvline(values[0], color='#9aaab2', linestyle='--', lw=1)
        ax.scatter(values, y, color=[INK if i == 0 else ACCENT for i in y], s=31, zorder=3)
        for v, height in zip(values, y):
            ax.annotate(f'{v:.2f}', (v, height), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=9, color=INK)
        ax.set_xlim(values.min() - .12 * span, values.max() + .43 * span)
        ax.set_title(('Both returns', 'Return 1', 'Return 2')[ret], loc='left', color=INK, fontsize=11)
        ax.set_xlabel('Road IoU (%)', color=MUTED, fontsize=9)
        ax.grid(axis='y', alpha=.17)
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.tick_params(axis='y', length=0, pad=8)
    axes[0].set_yticks(y, labels=[LABELS[n] for n in names])
    axes[0].invert_yaxis()
    fig.suptitle('Validation road IoU by return', x=.03, ha='left', color=INK, fontsize=17, weight='bold')
    fig.text(.03, .866, 'Three Waymo TOP scenes   ·   48 paired frames   ·   Dashed lines mark the C16-only operating point',
             color=MUTED, fontsize=10)
    finish(fig, output)


def confusion(methods, output):
    names = list(methods)
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.7))
    fig.subplots_adjust(left=.09, right=.98, top=.80, bottom=.10, hspace=.65, wspace=.42)
    for i, (name, ax) in enumerate(zip(names, axes.flat)):
        m = methods[name]['metrics']
        counts = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
        shares = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        for row, col in np.ndindex(2, 2):
            ax.text(col, row, f'{counts[row, col]:,}\n({shares[row,col]:.1%})', ha='center',
                    va='center', fontsize=9, color='white' if shares[row, col] > .6 else INK)
        ax.set_title(LABELS[name], fontsize=11, loc='left', color=INK, pad=5)
        ax.set_xticks((0, 1), labels=('Non-road', 'Road'))
        ax.set_yticks((0, 1), labels=('Non-road', 'Road'))
        ax.tick_params(length=0, labelsize=8)
        ax.spines[:].set_visible(False)
    for ax in list(axes.flat)[len(names):]:
        ax.remove()
    fig.suptitle('Validation confusion matrices', x=.025, ha='left', fontsize=17, weight='bold', color=INK)
    fig.text(.025, .884, 'Rows are reference classes and columns are predictions. Percentages are within each reference class.',
             fontsize=10, color=MUTED)
    finish(fig, output)


def cloud(frozen, candidate_spec, output):
    from .c16_100_diagnostics import candidate_scores

    index = read(frozen / 'index.json')
    pair = []
    for row in index[:2]:
        path = frozen / row['file']
        if digest(path) != row['cache_sha256']:
            raise ValueError('Changed validation frame')
        with np.load(path, allow_pickle=False) as archive:
            pair.append({k: archive[k] for k in archive.files})
    first, second = pair
    scores = candidate_scores(first, second, (first['ml_logit'], second['context_logit']), candidate_spec)
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.055, right=.99, top=.83, bottom=.14, hspace=.23, wspace=.11)
    for ret, (sample, score, threshold) in enumerate(zip(pair, scores, candidate_spec['thresholds'])):
        target, eligible = build_road_targets(sample['semantic'])
        xy = sample['points'][:, :2]
        keep = eligible & np.all(np.abs(xy) <= 45, axis=1)
        xy, target = xy[keep], target[keep]
        preds = (None, sample['ml'], sample['original'], decisions(score, threshold))
        for ax, pred in zip(axes[ret], preds):
            ax.set_aspect('equal')
            ax.set_xlim(-45, 45)
            ax.set_ylim(-45, 45)
            ax.set_xticks((-40, 0, 40))
            ax.set_yticks((-40, 0, 40))
            ax.tick_params(labelsize=8, colors=MUTED, length=2)
            ax.spines[:].set_color('#cfdae0')
            if pred is None:
                groups = [(target == 0, GRAY), (target == 1, ACCENT)]
                summary = f'{(target == 1).sum():,} road points'
            else:
                pred = pred[keep]
                fp, fn = (pred == 1) & (target == 0), (pred == 0) & (target == 1)
                groups = [(pred == target, GRAY), (fn, PURPLE), (fp, ORANGE)]
                summary = f'{fp.sum():,} false roads  ·  {fn.sum():,} missed'
            for mask, color in groups:
                ax.scatter(xy[mask, 0], xy[mask, 1], s=.65 if ret == 0 else 1.8,
                           c=color, linewidths=0)
            ax.set_title(summary, fontsize=8, color=MUTED)
        axes[ret, 0].set_ylabel(f'Return {ret+1}\nLeft (m)', fontsize=10, color=INK)
    for label, ax in zip(('Road-v1 labels', 'C16 only', 'Original rule', 'Tile suppression'), axes[0]):
        mid = ax.get_position()
        fig.text(mid.x0 + mid.width / 2, .884, label, ha='center', color=INK, weight='bold')
    fig.suptitle('Road decisions on the first validation frame', x=.025, ha='left', weight='bold', fontsize=17, color=INK)
    axes[1, 1].set_xlabel('Forward (m)', color=INK)
    colors = [(ACCENT, 'Reference road'), (GRAY, 'Other reference / correct prediction'),
              (ORANGE, 'False road'), (PURPLE, 'Missed road')]
    fig.legend(handles=[Line2D([], [], color=c, linestyle='', marker='o', label=t) for c,t in colors],
               loc='lower center', bbox_to_anchor=(.5,.032), ncol=4, frameon=False, fontsize=9)
    fig.text(.5, .017, f"{index[0]['segment']}   ·   {index[0]['timestamp']} μs   ·   Original vehicle-frame XYZ within ±45 m   ·   Eligible labels only",
             ha='center', fontsize=8, color=MUTED)
    finish(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', type=Path, default=Path('runs/c16-100-hybrid/frozen'))
    parser.add_argument('--candidates', type=Path, default=Path('runs/c16-100-hybrid/diagnostics/candidates.json'))
    parser.add_argument('--out', type=Path, default=Path('experiments/rtx5090/history/docs/project/c16-100-hybrid/figures'))
    args = parser.parse_args()
    evaluated = read(args.frozen / 'metrics.json')
    cfg = read(args.frozen / 'config.json')
    candidates = read(args.candidates)
    index_sha = digest(args.frozen / 'index.json')
    if (evaluated['index_sha256'] != index_sha or candidates['index_sha256'] != index_sha
            or evaluated['config_sha256'] != digest(args.frozen / 'config.json')
            or candidates['checkpoint_sha256'] != cfg['checkpoint_sha256']
            or candidates['scope'] != 'validation' or cfg['cohort'] != 'validation'):
        raise ValueError('Require frozen and candidate validation results from the same checkpoint and scans')
    methods = evaluated['methods'].copy()
    for name in ('context_calibrated', 'tile_suppression'):
        table = candidates['methods'][name]
        methods[name] = dict(metrics=table['eligible'], by_return={str(r): table[f'return/{r}'] for r in (1, 2)})
    if any(v['metrics']['labeled_points'] != methods['ml']['metrics']['labeled_points'] for v in methods.values()):
        raise ValueError('Different supervision masks')
    args.out.mkdir(parents=True, exist_ok=True)
    accuracy(methods, args.out / 'validation-accuracy.png')
    confusion(methods, args.out / 'validation-confusions.png')
    cloud(args.frozen, candidates['candidate_configurations']['tile_suppression'], args.out / 'validation-cloud.png')


if __name__ == '__main__':
    main()
