"""Layout-only export from audited Phase 3E CSVs; no model or evaluation code."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DIRECTIONS = ('wt-to-tt', 'tt-to-wt')
KINDS = ('speckle_like', 'contrast', 'blur', 'gain', 'gaussian')
NAMES = ('Speckle-like', 'Contrast', 'Blur', 'Gain', 'Gaussian')
BANDS = ('LL', 'LH', 'HL', 'HH')
STYLES = {
    'B3': ('Gray96 (B3)', '#666b78', 'v', '--'),
    'B4': ('Gray51 (B4)', '#218383', 'D', '--'),
    'B5': ('Fixed DWT (B5)', '#5479ae', 's', '-'),
    'B7': ('SE-style (B7)', '#b56b2e', '^', '-'),
    'M1': ('TGSG (M1)', '#8d2644', 'o', '-'),
}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def export(figure, path):
    figure.savefig(path.with_suffix('.pdf'))
    figure.savefig(path.with_suffix('.png'), dpi=300)
    plt.close(figure)


def robustness(rows, output):
    values = {(r['direction'], r['model'], r['corruption'], int(r['severity'])): r for r in rows}
    assert len(values) == len(rows) == 180
    fig, axes = plt.subplots(5, 2, figsize=(6.45, 6.7), sharex=True, sharey=True)
    for row, (kind, name) in enumerate(zip(KINDS, NAMES)):
        for col, direction in enumerate(DIRECTIONS):
            ax = axes[row, col]
            for i, (model, (label, color, marker, linestyle)) in enumerate(STYLES.items()):
                points = [values[direction, model, kind, level] for level in (1, 2, 3)]
                x = np.arange(1, 4) + (i-2)*.055
                ax.errorbar(x, [float(r['macro_f1_mean_pct']) for r in points],
                            yerr=[float(r['macro_f1_sample_sd_pp']) for r in points],
                            label=label, color=color, marker=marker, linestyle=linestyle,
                            linewidth=1, markersize=3, capsize=2, elinewidth=.75)
            ax.set_title(name, fontsize=8.5, pad=3)
            ax.set_ylim(75, 105)
            ax.set_yticks((80, 90, 100))
            ax.set_xticks((1, 2, 3))
            ax.tick_params(labelsize=7.5, length=3, pad=2)
            ax.grid(axis='y', alpha=.25)
            if row == 4:
                ax.set_xlabel('Severity level', fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.53, .995), ncol=3,
               fontsize=8, frameon=False, columnspacing=1.2, handlelength=2)
    fig.text(.30, .896, 'WT source (WT to TT)', ha='center', fontsize=9, weight='bold')
    fig.text(.76, .896, 'TT source (TT to WT)', ha='center', fontsize=9, weight='bold')
    fig.text(.015, .46, 'Source-test Macro-F1 (%)', rotation=90, va='center', fontsize=9)
    fig.subplots_adjust(left=.11, right=.985, bottom=.075, top=.86, hspace=.64, wspace=.18)
    export(fig, output/'fig_corruption_robustness')


def gates(rows, output):
    values = {(r['direction'], int(r['seed']), r['corruption'], int(r['severity']), r['subband']): float(r['mean_gate']) for r in rows}
    assert len(values) == len(rows) == 384
    conditions = [('clean', 0)]+[(k, l) for k in KINDS for l in (1, 2, 3)]
    labels = ['Clean']+[f'{n} L{l}' for n in NAMES for l in (1, 2, 3)]
    fig, axes = plt.subplots(2, 3, figsize=(6.45, 5.9))
    for i, direction in enumerate(DIRECTIONS):
        for j, seed in enumerate((11, 22, 33)):
            ax = axes[i, j]
            array = [[values[direction, seed, kind, level, b] for b in BANDS] for kind, level in conditions]
            mesh = ax.pcolormesh(array, vmin=0, vmax=2, cmap='RdBu_r', shading='flat', rasterized=False)
            ax.invert_yaxis()
            ax.set_xticks(np.arange(4)+.5, BANDS)
            ax.set_yticks(np.arange(16)+.5, labels if j == 0 else ['']*16)
            ax.tick_params(length=0, labelsize=7.5, pad=3)
            for edge in (1, 4, 7, 10, 13):
                ax.axhline(edge, linewidth=.7, color='white')
            name = 'WT to TT' if i == 0 else 'TT to WT'
            ax.set_title(f'{name} | Seed {seed}', fontsize=8, pad=5)
    fig.subplots_adjust(left=.18, right=.985, bottom=.17, top=.95, wspace=.16, hspace=.24)
    cb = fig.colorbar(mesh, cax=fig.add_axes((.30, .075, .54, .018)), orientation='horizontal')
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.set_label('Mean subband scale', fontsize=8.5, labelpad=3)
    cb.ax.tick_params(labelsize=7.5, length=2)
    export(fig, output/'fig_gate_response')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1]/'results'/'figure_inputs')
    parser.add_argument('--output-dir', type=Path, required=True, help='Must not already exist')
    args = parser.parse_args()
    data = read(args.data_dir/'corruption_conditions.csv')
    summary = read(args.data_dir/'gate_summary.csv')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8.5, 'pdf.fonttype':42,
                        'ps.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
    robustness(data, args.output_dir)
    gates(summary, args.output_dir)


if __name__ == '__main__':
    main()
