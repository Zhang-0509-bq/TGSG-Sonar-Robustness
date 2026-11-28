"""Build paper tables and the robustness figure from official Phase 3 results."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from phase3.evaluate import conditions, evaluation_summary
from phase3.legacy import benchmark
from phase3.runtime import DIRECTIONS, new_run

from .common import (CORRUPTION_LABEL, DIRECTION_LABEL, MODELS, SEEDS, Results,
                     run_path, verified_provenance, write_csv)
from .figures import export, plt
from .latency import BATCHES, PATHS

METRICS = ('source_clean', 'mean_corruption', 'worst_corruption', 'target_clean')
METRIC_LABELS = (r'\shortstack{Source\\clean}', r'\shortstack{Source mean\\corruption}',
                 r'\shortstack{Source worst\\corruption}', r'\shortstack{Target\\clean}')
ABLATIONS = ('B5', 'B6', 'B7', 'M1')
ARCH_FIELDS = ('parameters', 'conv_linear_macs_per_image')
SHORT = {'wt-to-tt': r'WT$\to$TT', 'tt-to-wt': r'TT$\to$WT'}


def checked_metrics(rows, direction):
    source, target = DIRECTIONS[direction]
    expected = [(role, domain, kind, level, strength)
                for role, domain in (('source', source), ('target', target))
                for kind, level, strength in conditions(role)]
    keys = ('role', 'domain', 'corruption', 'severity', 'strength')
    if [tuple(row[key] for key in keys) for row in rows] != expected:
        raise ValueError(f'Expected 16 source conditions and one target clean condition in {direction}')
    for row in rows:
        cm = np.asarray(row['confusion_matrix'])
        if cm.shape != (5, 5) or not np.issubdtype(cm.dtype, np.integer) or (cm < 0).any():
            raise ValueError('Invalid five-class confusion matrix')
        count = int(cm.sum())
        if count < 1 or count != row['n']:
            raise ValueError('Condition count differs from confusion matrix')
        tp = cm.diagonal()
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2 * tp, denom, out=np.zeros(5), where=denom != 0).mean()
        if (not math.isclose(row['macro_f1'], f1, rel_tol=0, abs_tol=1e-12)
                or not math.isclose(row['accuracy'], tp.sum() / count, rel_tol=0, abs_tol=1e-12)):
            raise ValueError('Recorded Macro-F1 or accuracy differs from confusion matrix')
    if len({row['n'] for row in rows[:-1]}) != 1:
        raise ValueError('Source conditions differ in sample count')
    return evaluation_summary(rows[:-1], rows[-1:])


def collect(results):
    performance, condition_data, architecture, evidence, datasets = {}, {}, {}, {}, {}
    for direction in DIRECTIONS:
        for variant in MODELS:
            for seed in SEEDS:
                run, provenance = verified_provenance(results, direction, variant, seed)
                train = run_path('train', direction, variant, seed)
                raw_config = results.read(f'{train}/config.json')
                config = json.loads(raw_config)
                if (config != provenance['training_config']
                        or hashlib.sha256(raw_config).hexdigest() != provenance['hashes']['training_config']):
                    raise ValueError(f'Training config/provenance mismatch in {run}')
                stats = {field: config['architecture'][field] for field in ARCH_FIELDS}
                if architecture.setdefault(variant, stats) != stats:
                    raise ValueError(f'Architecture values disagree for {variant}')
                identities = {key: row['sha256'] for key, row in provenance['datasets'].items()}
                if datasets.setdefault(direction, identities) != identities:
                    raise ValueError(f'Dataset identity differs in {run}')
                raw_metrics = results.read(f'{run}/metrics.json')
                metrics = json.loads(raw_metrics)
                recomputed = checked_metrics(metrics, direction)
                stored = results.json(f'{run}/summary.json')
                for role in ('source', 'target'):
                    if stored[role]['clean'] != recomputed[role]['clean']:
                        raise ValueError(f'Clean summary differs in {run} ({role})')
                if stored['source']['corruption_conditions'] != 15:
                    raise ValueError(f'Unexpected number of corruption conditions in {run}')
                for key in ('mean_corruption_macro_f1', 'worst_condition_macro_f1'):
                    if not math.isclose(stored['source'][key], recomputed['source'][key], rel_tol=0, abs_tol=1e-12):
                        raise ValueError(f'{key} differs from the recorded conditions in {run}')
                key = (direction, variant, seed)
                performance[key] = dict(zip(METRICS, [
                    metrics[0]['macro_f1'], recomputed['source']['mean_corruption_macro_f1'],
                    recomputed['source']['worst_condition_macro_f1'], metrics[-1]['macro_f1'],
                ]))
                condition_data[key] = {(row['corruption'], row['severity']): row['macro_f1'] for row in metrics[1:-1]}
                evidence[key] = {'evaluation': run, 'metrics_sha256': hashlib.sha256(raw_metrics).hexdigest(),
                                 'dataset_sha256': identities, **provenance['hashes']}
    return performance, condition_data, architecture, evidence


def groups(performance, variants=MODELS):
    rows = []
    for direction in DIRECTIONS:
        for variant in variants:
            row = {'direction': direction, 'model': variant, 'n_seeds': len(SEEDS)}
            for metric in METRICS:
                values = [performance[direction, variant, seed][metric] * 100 for seed in SEEDS]
                row[f'{metric}_mean_pct'] = mean(values)
                row[f'{metric}_sample_sd_pp'] = stdev(values)
            rows.append(row)
    return rows


def robustness_groups(condition_data):
    rows = []
    for direction in DIRECTIONS:
        for variant in MODELS:
            for kind, level, strength in list(conditions('source'))[1:]:
                values = [condition_data[direction, variant, seed][kind, level] * 100 for seed in SEEDS]
                rows.append({'direction': direction, 'model': variant, 'corruption': kind,
                             'severity': level, 'strength': strength, 'n_seeds': len(SEEDS),
                             'macro_f1_mean_pct': mean(values), 'macro_f1_sample_sd_pp': stdev(values)})
    return rows


def paired_differences(performance):
    return [
        {'direction': direction, 'comparison': f'M1 vs {variant}', 'seed': seed,
         **{f'{metric}_delta_pp': (performance[direction, 'M1', seed][metric]
                                 - performance[direction, variant, seed][metric]) * 100
            for metric in ('source_clean', 'mean_corruption', 'worst_corruption', 'target_clean')}}
        for direction in DIRECTIONS for variant in ABLATIONS[:-1] for seed in SEEDS
    ]


def checked_latency(path, evidence):
    if path is None:
        return {}, None
    document = json.loads(path.read_bytes())
    if (document['unit'] != 'ms/batch' or document['boundaries'] != PATHS
            or 'RTX 4060 Ti' not in document['environment']['gpu_name']
            or document['environment']['dtype'] != 'float32'
            or document['environment']['tf32'] is not False):
        raise ValueError('Latency summary does not match the RTX 4060 Ti FP32 timing protocol')
    values = {}
    seeds = set()
    for row in document['runs']:
        run = (row['direction'], row['model'], row['seed'])
        key = (*run[:2], row['batch_size'], row['path'])
        source = DIRECTIONS[run[0]][0]
        dataset = document['sources'][run[0]]['dataset_sha256']
        if (key in values or row['path'] not in PATHS or row['batch_size'] not in BATCHES
                or run not in evidence or row['checkpoint_sha256'] != evidence[run]['checkpoint']
                or dataset != evidence[run]['dataset_sha256'][source]):
            raise ValueError(f'Latency record does not match official run: {run}')
        if not math.isfinite(row['median_ms']) or row['median_ms'] <= 0 or row['repeats'] < 2:
            raise ValueError(f'Invalid latency measurement: {run}')
        seeds.add(row['seed'])
        values[key] = row['median_ms']
    if len(seeds) != 1:
        raise ValueError('Efficiency table requires one common measured latency seed')
    return values, seeds.pop()


def latex(path, headers, rows, caption, label):
    linebreak = r' \\'
    lines = [r'\begin{table}[htbp]', r'\centering', rf'\caption{{{caption}}}',
             rf'\label{{{label}}}', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{ll' + 'r' * (len(headers) - 2) + '}',
             r'\hline', ' & '.join(headers) + linebreak, r'\hline']
    lines.extend(' & '.join(str(value) for value in row) + linebreak for row in rows)
    lines.extend([r'\hline', r'\end{tabular}', r'\end{table}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def performance_table(output, stem, rows, title):
    write_csv(output / f'{stem}.csv', rows)
    latex(output / f'{stem}.tex', ['Direction', 'Model', *METRIC_LABELS],
          [[SHORT[row['direction']], row['model'],
            *(rf"${row[f'{metric}_mean_pct']:.2f}\pm {row[f'{metric}_sample_sd_pp']:.2f}$"
              for metric in METRICS)] for row in rows],
          title + r'. Macro-F1 (\%) as mean $\pm$ sample SD across seeds 11, 22, 33.', f'tab:{stem}')


def efficiency_table(output, architecture, latency, latency_seed):
    rows = [{'direction': direction, 'model': model, 'batch_size': batch, **architecture[model],
             'latency_seed': latency_seed if latency_seed is not None else 'NA',
             **{f'{path}_median_ms_per_batch': latency.get((direction, model, batch, path), 'NA') for path in PATHS}}
            for direction in DIRECTIONS for model in MODELS for batch in BATCHES]
    write_csv(output / 'efficiency_table.csv', rows)
    latex(output / 'efficiency_table.tex',
          ['Direction', 'Model', 'Batch', 'Parameters', r'\shortstack{Conv/Linear\\MACs}', 'Forward', 'End to end'],
          [[SHORT[r['direction']], r['model'], r['batch_size'], r['parameters'],
            f"{r['conv_linear_macs_per_image'] / 1e6:.3f} M",
            *('NA' if r[f'{p}_median_ms_per_batch'] == 'NA' else f"{r[f'{p}_median_ms_per_batch']:.3f}"
              for p in PATHS)] for r in rows],
          f'Model cost and median latency (ms/batch). Latency seed: {latency_seed or "NA"}. NA denotes unavailable measurements.',
          'tab:efficiency')


def plot_robustness(rows, output):
    values = {(r['direction'], r['model'], r['corruption'], r['severity']): r for r in rows}
    styles = {
        'B3': ('Gray96 (B3)', '#666b78', 'v', '--'), 'B4': ('Gray51 (B4)', '#218383', 'D', '--'),
        'B5': ('Fixed DWT (B5)', '#5479ae', 's', '-'), 'B7': ('SE-style (B7)', '#b56b2e', '^', '-'),
        'M1': ('TGSG (M1)', '#8d2644', 'o', '-'),
    }
    figure, panels = plt.subplots(2, 5, figsize=(12.9, 5.5), sharex=True, sharey=True)
    for i, direction in enumerate(DIRECTIONS):
        for j, kind in enumerate(benchmark.SPEC['levels']):
            ax = panels[i, j]
            for k, (variant, (label, color, marker, line)) in enumerate(styles.items()):
                rows = [values[direction, variant, kind, level] for level in (1, 2, 3)]
                x = np.arange(1, 4) + (k - 2) * .055
                ax.errorbar(x, [r['macro_f1_mean_pct'] for r in rows],
                            yerr=[r['macro_f1_sample_sd_pp'] for r in rows], color=color, marker=marker,
                            linestyle=line, linewidth=1.2, markersize=4, capsize=2, label=label)
            if i == 0:
                ax.set_title(CORRUPTION_LABEL[kind])
            if j == 0:
                ax.set_ylabel(f'{DIRECTION_LABEL[direction]}\nMacro-F1 (%)')
            if i == 1:
                ax.set_xlabel('Severity level')
            ax.set_xticks([1, 2, 3])
            ax.grid(axis='y', alpha=.25)
    shown = [row for row in values.values() if row['model'] in styles]
    lower = min(row['macro_f1_mean_pct'] - row['macro_f1_sample_sd_pp'] for row in shown)
    upper = max(row['macro_f1_mean_pct'] + row['macro_f1_sample_sd_pp'] for row in shown)
    # One explicitly numbered range for every panel, with room for all error bars.
    panels[0, 0].set_ylim(max(0, 5 * math.floor((lower - 1) / 5)), 5 * math.ceil((upper + 1) / 5))
    handles, labels = panels[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=5, loc='upper center', frameon=False, bbox_to_anchor=(.52, .995))
    figure.subplots_adjust(left=.077, right=.985, top=.87, bottom=.13, wspace=.16, hspace=.19)
    export(figure, output / 'fig_corruption_robustness')


def build(args):
    with new_run(args.output_dir) as status, Results(args.results) as results:
        performance, by_condition, architecture, evidence = collect(results)
        latency, latency_seed = checked_latency(args.latency_summary, evidence)
        output = args.output_dir
        performance_table(output, 'main_performance_table', groups(performance), 'Phase 3 performance')
        performance_table(output, 'ablation_table', groups(performance, ABLATIONS), 'Subband gating ablation')
        efficiency_table(output, architecture, latency, latency_seed)
        pair = paired_differences(performance)
        write_csv(output / 'paired_seed_differences.csv', pair)
        latex(output / 'paired_seed_differences.tex', ['Direction', 'Comparison', 'Seed', *METRIC_LABELS],
              [[SHORT[r['direction']], r['comparison'], r['seed'],
                *(f"{r[f'{metric}_delta_pp']:+.2f}" for metric in METRICS)] for r in pair],
              'Paired Macro-F1 differences in percentage points for each seed.', 'tab:paired_seeds')
        corruption_rows = robustness_groups(by_condition)
        write_csv(output / 'corruption_conditions.csv', corruption_rows)
        plot_robustness(corruption_rows, output)
        benchmark.save(output / 'table_provenance.json', {
            'results_input': str(args.results), 'archive_sha256': benchmark.sha(args.results) if args.results.is_file() else None,
            'latency_summary_sha256': benchmark.sha(args.latency_summary) if args.latency_summary else None,
            'missing_latency_cells': len(DIRECTIONS) * len(MODELS) * len(BATCHES) * len(PATHS) - len(latency),
            'source_corruption_conditions': 15, 'seeds': SEEDS,
            'aggregation': 'per-seed equal mean and minimum across corruptions, then mean and sample SD across seeds',
            'evaluations': list(evidence.values()),
        })
        status.update(evaluations=len(evidence), latency_measurements=len(latency))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True, help='results_phase3 directory or review ZIP')
    parser.add_argument('--latency-summary', type=Path, help='Optional Phase 3E latency_summary.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    build(parser.parse_args())


if __name__ == '__main__':
    main()
