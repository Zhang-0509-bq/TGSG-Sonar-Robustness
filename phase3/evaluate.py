"""Evaluate a Phase 3 checkpoint on the frozen source and target test protocol."""

import argparse
import json
from pathlib import Path

from .legacy import benchmark, data
import numpy as np
import torch

from .inputs import REPRESENTATION_KIND, Preprocessor, raw_hash, with_identity
from .nets import Classifier
from .runtime import BATCH_SIZE, DIRECTIONS, code_hashes, configure_torch, is_training_seed, new_run, predict, versions


def load_checkpoint(path, direction, source_digest):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if (config['phase'] != 3 or config['model'] not in REPRESENTATION_KIND or config['direction'] != direction
            or not is_training_seed(config['seed']) or checkpoint['source_sha256'] != source_digest):
        raise ValueError('Phase, model, direction, seed or source file hash mismatch')
    config_path = path.with_name('config.json')
    if json.loads(config_path.read_bytes()) != config:
        raise ValueError('Checkpoint/config sidecar mismatch')
    manifest_path = path.with_name('split_manifest.json')
    manifest_hash = benchmark.sha(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest_hash != checkpoint['split_manifest_sha256'] or manifest['sha256'] != source_digest
            or config['classes'] != data.CLASSES or manifest['classes'] != data.CLASSES):
        raise ValueError('Training split manifest, source file hash or class mapping mismatch')
    prepare = Preprocessor(config['model'], config['normalization'], config['descriptor_statistics'])
    model = Classifier(config['model'])
    model.load_state_dict(checkpoint['model'], strict=True)
    model.requires_grad_(False).eval()
    return model, prepare, config, {
        'checkpoint': benchmark.sha(path), 'training_manifest': manifest_hash,
        'training_config': benchmark.sha(config_path),
    }


def conditions(role):
    yield 'clean', 0, 0.0
    if role == 'source':
        for kind, strengths in benchmark.SPEC['levels'].items():
            for index, strength in enumerate(strengths, 1):
                yield kind, index, strength


def evaluation_summary(source, target):
    corrupted = source[1:]
    worst = min(corrupted, key=lambda row: row['macro_f1'])
    return {
        'source': {
            'clean': source[0],
            'corruption_conditions': len(corrupted),
            'mean_corruption_macro_f1': float(np.mean([row['macro_f1'] for row in corrupted])),
            'mean_corruption_accuracy': float(np.mean([row['accuracy'] for row in corrupted])),
            'worst_condition_macro_f1': worst['macro_f1'],
            'worst_macro_f1_condition': {k: worst[k] for k in ('corruption', 'severity', 'strength')},
        },
        'target': {'clean': target[0]},
    }


def evaluate(args):
    with new_run(args.output_dir) as status:
        configure_torch(args.device, args.threads)
        source, target = DIRECTIONS[args.direction]
        paths = {'watertank': args.watertank, 'turntable': args.turntable}
        datasets = {domain: benchmark.load_test(path) for domain, path in paths.items()}
        if datasets[source][3] == datasets[target][3]:
            raise ValueError('Source and target must be different HDF5 files')
        model, prepare, config, hashes = load_checkpoint(args.checkpoint, args.direction, datasets[source][3])
        model.to(args.device)
        output = args.output_dir
        benchmark.save(output / 'corruption_spec.json', benchmark.SPEC)
        records = {'source': [], 'target': []}
        realizations = []
        with (output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
            for role, domain in (('source', source), ('target', target)):
                images, labels, identities, digest = datasets[domain]
                manifest = with_identity(identities, images, digest)
                benchmark.save(output / f'{role}_manifest.json', manifest)
                for kind, severity, strength in conditions(role):
                    raw = benchmark.perturb(images, manifest, kind, strength)
                    logits = predict(model, prepare(raw), args.device, BATCH_SIZE)
                    records[role].append({
                        'role': role, 'domain': domain, 'corruption': kind, 'severity': severity,
                        'strength': strength, **benchmark.metrics(logits, labels),
                    })
                    for sample, image, prediction in zip(manifest, raw, logits):
                        identity = {
                            'sample_id': sample['sample_id'], 'corruption': kind, 'severity': severity,
                            'raw_float32_sha256': raw_hash(image),
                        }
                        realizations.append(identity)
                        row = {
                            **identity, 'role': role, 'true_class': sample['class_name'],
                            'original_raw_float32_sha256': sample['original_raw_float32_sha256'],
                            'logits': prediction.tolist(),
                        }
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
        benchmark.save(output / 'realizations.json', realizations)
        benchmark.save(output / 'metrics.json', records['source'] + records['target'])
        benchmark.save(output / 'summary.json', evaluation_summary(records['source'], records['target']))
        benchmark.save(output / 'provenance.json', {
            'direction': args.direction, 'model': config['model'], 'classes': data.CLASSES,
            'training_config': config, 'hashes': hashes, 'code_sha256': code_hashes(), 'versions': versions(),
            'datasets': {domain: {'path': str(path.resolve()), 'sha256': datasets[domain][3]} for domain, path in paths.items()},
            'spec_sha256': benchmark.sha(output / 'corruption_spec.json'), 'device': args.device,
            'batch_size': BATCH_SIZE, 'threads': args.threads, 'target_corruptions': False,
            'aggregation': 'source mean and minimum over 15 nonzero conditions; target clean only',
        })
        status.update(conditions=len(records['source']) + len(records['target']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watertank', type=Path, required=True)
    parser.add_argument('--turntable', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--direction', choices=DIRECTIONS, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('Expected positive threads')
    evaluate(args)


if __name__ == '__main__':
    main()
