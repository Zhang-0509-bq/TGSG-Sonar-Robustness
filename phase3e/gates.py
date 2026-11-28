"""Measure the actual M1 gates used by unmodified Phase 3 forwards."""

from statistics import mean, stdev
from unittest.mock import patch

import numpy as np
import torch

from phase3.evaluate import conditions
from phase3.inputs import BANDS, raw_hash
from phase3.legacy import benchmark
from phase3.runtime import DIRECTIONS, configure_torch, new_run, versions

from .common import (CORRUPTION_LABEL, DIRECTION_LABEL, SEEDS, Results, analysis_parser,
                     load_source_test, verified_checkpoint, write_csv)
from .figures import export, plt


def capture_forward(model, inputs):
    actual_gates = model.gates
    captured = []

    def observe(*args, **kwargs):
        value = actual_gates(*args, **kwargs)
        captured.append(value.detach())
        return value

    with patch.object(model, 'gates', observe):
        logits = model(*inputs)
    if len(captured) != 1 or captured[0].shape != (len(inputs[0]), len(BANDS)):
        raise ValueError('Expected one M1 gate tensor of shape (batch, 4)')
    values = captured[0]
    if not torch.isfinite(values).all() or not ((values >= 0) & (values <= 2)).all():
        raise ValueError('Non-finite or out-of-range M1 gate')
    return logits, values


def realization_index(records, manifest):
    sample_ids = {record['sample_id'] for record in manifest}
    selected = [row for row in records if row['sample_id'] in sample_ids]
    index = {(row['sample_id'], row['corruption'], row['severity']): row['raw_float32_sha256']
             for row in selected}
    expected = {(identity, kind, level) for identity in sample_ids
                for kind, level, _ in conditions('source')}
    if len(index) != len(selected) or index.keys() != expected:
        raise ValueError('Missing, duplicate, or unexpected source realization records')
    return index


def extract_conditions(model, prepare, images, manifest, expected, device, batch_size):
    model.to(device)
    with torch.inference_mode():
        for kind, level, strength in conditions('source'):
            raw = benchmark.perturb(images, manifest, kind, strength)
            hashes = [raw_hash(image) for image in raw]
            for record, digest in zip(manifest, hashes):
                sample_id = record['sample_id']
                if digest != expected[sample_id, kind, level]:
                    raise ValueError(f'Realization SHA256 mismatch: {sample_id}, {kind} L{level}')
            batches = []
            for start in range(0, len(raw), batch_size):
                inputs = tuple(tensor.to(device) for tensor in prepare(raw[start:start + batch_size]))
                _, gates = capture_forward(model, inputs)
                batches.append(gates.cpu().numpy())
            yield kind, level, strength, hashes, np.concatenate(batches)


def plot_gates(summary, output):
    ordering = [(kind, level) for kind, level, _ in conditions('source')]
    values = {(r['direction'], r['seed'], r['corruption'], r['severity'], r['subband']): r['mean_gate']
              for r in summary}
    figure, panels = plt.subplots(2, 3, figsize=(14.1, 5.7), layout='constrained')
    for i, direction in enumerate(DIRECTIONS):
        for j, seed in enumerate(SEEDS):
            ax = panels[i, j]
            array = [[values[direction, seed, kind, level, band] for kind, level in ordering] for band in BANDS]
            plot = ax.pcolormesh(array, vmin=0, vmax=2, cmap='RdBu_r', shading='flat')
            for boundary in (1, 4, 7, 10, 13):
                ax.axvline(boundary, linewidth=.75, color='white')
            ax.set_yticks(np.arange(4) + .5, BANDS if j == 0 else [''] * 4)
            ax.invert_yaxis()
            labels = [CORRUPTION_LABEL[kind] if kind == 'clean' else f'{CORRUPTION_LABEL[kind]} {level}'
                      for kind, level in ordering]
            ax.set_xticks(np.arange(16) + .5, labels if i == 1 else [''] * 16, rotation=65, ha='right',
                          fontsize=8)
            ax.tick_params(length=0)
            ax.set_title(f'{DIRECTION_LABEL[direction]} | Seed {seed}')
    figure.colorbar(plot, ax=panels, label='Mean subband scaling', shrink=.82)
    export(figure, output / 'fig_gate_response')


def analyze(args):
    configure_torch(args.device, args.threads)
    with new_run(args.output_dir) as status, Results(args.results) as results:
        sample_rows, summary, evidence = [], [], []
        for direction in DIRECTIONS:
            images, manifest, digest = load_source_test(args, direction)
            for seed in SEEDS:
                model, prepare, hashes, run = verified_checkpoint(
                    results, args.checkpoints, direction, 'M1', seed, digest, manifest)
                relative = f'{run}/realizations.json'
                realizations = realization_index(results.json(relative), manifest)
                evidence.append(f'- {direction}, seed {seed}, {len(manifest)} source images, '
                                f'checkpoint SHA256 `{hashes["checkpoint"]}`, evaluation record `{relative}`')
                for kind, level, strength, raw_hashes, gates in extract_conditions(
                        model, prepare, images, manifest, realizations, args.device, args.batch_size):
                    key = {'direction': direction, 'seed': seed, 'corruption': kind,
                           'severity': level, 'strength': strength}
                    for identity, digest_raw, values in zip(manifest, raw_hashes, gates):
                        sample_rows.append({**key, **identity, 'raw_float32_sha256': digest_raw,
                                            'checkpoint_sha256': hashes['checkpoint'],
                                            **dict(zip(BANDS, values.tolist()))})
                    for band, values in zip(BANDS, gates.T.tolist()):
                        summary.append({**key, 'subband': band, 'n_samples': len(values),
                                        'mean_gate': mean(values), 'sample_sd_gate': stdev(values)})
        output = args.output_dir
        write_csv(output / 'gate_responses.csv', sample_rows)
        write_csv(output / 'gate_summary.csv', summary)
        plot_gates(summary, output)
        (output / 'PHASE3E_GATE_ANALYSIS_REPORT.md').write_text(
            '# Phase 3E TGSG gate responses\n\n'
            f'All {len(sample_rows)} source sample-condition records matched the recorded Phase 3 realization hashes. '
            f'Inference device: `{args.device}`, batch size {args.batch_size}, CPU threads {args.threads}.\n\n'
            'Means and sample standard deviations use all source test samples within each direction, seed and '
            'condition. The four coefficients are task-related learned scales. Physical reliability and causal '
            'interpretation require separate evidence. Samples recur across paired conditions.\n\n'
            + '\n'.join(evidence) + '\n\nSoftware: `' + str(versions()) + '`\n', encoding='utf-8')
        status.update(sample_condition_records=len(sample_rows), aggregate_rows=len(summary))


def main():
    parser = analysis_parser(__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error('Positive threads and batch size required')
    analyze(args)


if __name__ == '__main__':
    main()
