"""Benchmark synchronized FP32 inference on a single RTX 4060 Ti."""

from functools import partial
import os
from statistics import mean, median, stdev
from time import perf_counter_ns

import numpy as np
import torch

from phase3.legacy import benchmark
from phase3.runtime import DIRECTIONS, configure_torch, new_run, versions

from .common import (DIRECTION_LABEL, MODELS, Results, analysis_parser, load_source_test,
                     verified_checkpoint, write_csv)
from .figures import export, plt

BATCHES = (1, 32)
PATHS = {
    'forward': 'GPU-resident preprocessed tensors to GPU logits; model forward and dispatch',
    'end_to_end': 'RAM float32 images to CPU logits; CPU preprocessing, H2D, forward, D2H',
}


def measure_ms(operation, synchronize, warmup, repeats, timer=perf_counter_ns):
    for _ in range(warmup):
        operation()
    for _ in range(repeats):
        synchronize()
        start = timer()
        operation()
        synchronize()
        yield (timer() - start) / 1_000_000


def to_device(features, device):
    return tuple(tensor.to(device) for tensor in features)


def plot_latency(summary, output):
    values = {(r['direction'], r['model'], r['batch_size'], r['path']): r['median_ms']
              for r in summary}
    figure, panels = plt.subplots(2, 2, figsize=(9.6, 6.2), layout='constrained')
    x = np.arange(len(MODELS))
    for row, direction in enumerate(DIRECTIONS):
        for column, batch in enumerate(BATCHES):
            ax = panels[row, column]
            for path, delta, color in [('forward', -.18, '#257b87'), ('end_to_end', .18, '#bd5539')]:
                ax.bar(x + delta, [values[direction, model, batch, path] for model in MODELS],
                       width=.35, color=color, label=path.replace('_', ' ').capitalize())
            ax.set_xticks(x, MODELS)
            ax.set_title(f'{DIRECTION_LABEL[direction]} | Batch {batch}')
            ax.set_ylabel('Median latency (ms/batch)')
            ax.grid(axis='y', alpha=.25)
            ax.set_axisbelow(True)
    panels[0, 0].legend(frameon=False, fontsize=9)
    export(figure, output / 'fig_latency')


def benchmark_latency(args):
    configure_torch('cuda', args.threads)
    device = torch.device('cuda', args.gpu_index)
    gpu = torch.cuda.get_device_name(device)
    if 'RTX 4060 Ti' not in gpu:
        raise RuntimeError(f'Expected NVIDIA RTX 4060 Ti on {device}; found {gpu}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    synchronize = partial(torch.cuda.synchronize, device)
    with new_run(args.output_dir) as status, Results(args.results) as results:
        rows, summary, sources = [], [], {}
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            for direction in DIRECTIONS:
                images, manifest, digest = load_source_test(args, direction)
                if len(images) < max(BATCHES):
                    raise ValueError(f'{direction} needs at least {max(BATCHES)} source test samples')
                sources[direction] = {'dataset_sha256': digest,
                                      'sample_ids': [r['sample_id'] for r in manifest[:max(BATCHES)]]}
                for variant in MODELS:
                    model, prepare, hashes, _ = verified_checkpoint(
                        results, args.checkpoints, direction, variant, args.seed, digest, manifest)
                    model.to(device=device, dtype=torch.float32)
                    for batch in BATCHES:
                        raw = images[:batch]
                        resident = to_device(prepare(raw), device)
                        operations = {
                            'forward': lambda: model(*resident),
                            'end_to_end': lambda: model(*to_device(prepare(raw), device)).cpu(),
                        }
                        for path, operation in operations.items():
                            key = {'direction': direction, 'model': variant, 'seed': args.seed,
                                   'batch_size': batch, 'path': path, 'checkpoint_sha256': hashes['checkpoint']}
                            values = list(measure_ms(operation, synchronize, args.warmup, args.repeats))
                            rows.extend({**key, 'repeat': i, 'ms_per_batch': value}
                                        for i, value in enumerate(values, 1))
                            summary.append({**key, 'warmup': args.warmup, 'repeats': len(values),
                                            'mean_ms': mean(values), 'sample_sd_ms': stdev(values),
                                            'median_ms': median(values)})
                    del model, prepare, resident, operations
        environment = {
            **versions(), 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'gpu_name': gpu, 'device': str(device), 'threads': torch.get_num_threads(),
            'interop_threads': torch.get_num_interop_threads(),
            'thread_environment': {name: os.getenv(name) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                                      'OPENBLAS_NUM_THREADS', 'CUDA_VISIBLE_DEVICES')},
            'dtype': 'float32', 'tf32': False, 'autocast': False, 'deterministic_algorithms': True,
        }
        output = args.output_dir
        write_csv(output / 'latency_results.csv', rows)
        benchmark.save(output / 'latency_summary.json', {
            'environment': environment, 'unit': 'ms/batch', 'boundaries': PATHS, 'sources': sources,
            'measurement': 'perf_counter_ns bracketed by CUDA device synchronization',
            'runs': summary,
        })
        plot_latency(summary, output)
        (output / 'PHASE3E_LATENCY_REPORT.md').write_text(
            '# Phase 3E inference latency\n\n'
            f'{gpu}, seed {args.seed}, batches 1 and 32, {args.warmup} warmups and '
            f'{args.repeats} recorded repetitions per direction, model, batch and path. All values are ms/batch.\n\n'
            f'- Forward: {PATHS["forward"]}.\n- End to end: {PATHS["end_to_end"]}.\n\n'
            'Both paths use a monotonic wall clock with CUDA device synchronization before starting and '
            'before stopping. Disk reads and checkpoint load are outside timing. Each source direction uses '
            'the first 1 or 32 clean test images in the frozen manifest order. '
            'Conv/Linear MACs omit preprocessing and do not measure deployment latency.\n\n'
            f'- Environment: `{environment}`.\n'
            '- Per-iteration times: `latency_results.csv`.\n'
            '- Mean, sample standard deviation, median and source/checkpoint identities: `latency_summary.json`.\n',
            encoding='utf-8')
        status.update(measurement_groups=len(summary), timed_repetitions=len(rows))


def main():
    parser = analysis_parser(__doc__)
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--seed', type=int, choices=(11, 22, 33), default=11)
    parser.add_argument('--warmup', type=int, default=25)
    parser.add_argument('--repeats', type=int, default=100)
    args = parser.parse_args()
    if args.threads < 1 or args.gpu_index < 0 or args.warmup < 1 or args.repeats < 2:
        parser.error('Use positive threads/warmup, nonnegative GPU index and at least two repetitions')
    benchmark_latency(args)


if __name__ == '__main__':
    main()
