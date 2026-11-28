"""Train one Phase 3 variant on its source set and select on clean source validation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from .legacy import benchmark, data
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import augmentation
from .inputs import REPRESENTATION_KIND, Preprocessor, fit_statistics, with_identity
from .nets import Classifier, profile
from .runtime import BATCH_SIZE, DEFAULT_SEED, DIRECTIONS, code_hashes, configure_torch, is_training_seed, new_run, predict, versions

MAX_EPOCHS = 100
PATIENCE = 15
LR = 0.001
WEIGHT_DECAY = 0.0001


def load_source(data_dir, direction):
    train, labels, val, val_labels, manifest = data.source_data(data_dir, direction)
    manifest['train'] = with_identity(manifest['train'], train, manifest['sha256'])
    manifest['val'] = with_identity(manifest['val'], val, manifest['sha256'])
    return train, labels, val, val_labels, manifest


class SourceTrainingEpoch(Dataset):
    def __init__(self, images, labels, records, plan):
        self.images = images
        self.labels = labels
        self.records = records
        self.plan = plan

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample_id = self.records[index]['sample_id']
        image = augmentation.apply(self.images[index], sample_id, self.plan[index])
        return image, self.labels[index]


def train(args):
    seed = args.seed
    with new_run(args.output_dir) as status:
        configure_torch(args.device, args.threads, seed)
        images, labels, val, val_labels, manifest = load_source(args.data_dir, args.direction)
        normalization, descriptor_statistics = fit_statistics(images, args.model)
        prepare = Preprocessor(args.model, normalization, descriptor_statistics)
        val_features = prepare(val)
        model = Classifier(args.model)
        architecture = profile(model)
        model.to(args.device)
        config = {
            'phase': 3, 'model': args.model, 'direction': args.direction, 'seed': seed,
            'classes': data.CLASSES, 'data_dir': str(args.data_dir), 'output_dir': str(args.output_dir),
            'device': args.device, 'threads': args.threads, 'epochs': args.epochs,
            'batch_size': BATCH_SIZE, 'patience': PATIENCE,
            'optimizer': {'name': 'AdamW', 'lr': LR, 'weight_decay': WEIGHT_DECAY},
            'scheduler': {'name': 'CosineAnnealingLR', 'T_max': args.epochs},
            'selection': 'highest clean source validation macro_f1; earliest epoch on ties',
            'representation': REPRESENTATION_KIND[args.model], 'architecture': architecture,
            'normalization': normalization, 'descriptor_statistics': descriptor_statistics,
            'statistics_source': 'unaugmented source train only',
            'augmentation': augmentation.specification(), 'versions': versions(), 'code_sha256': code_hashes(),
        }
        print(json.dumps({'model': args.model, 'direction': args.direction, 'architecture': architecture}), flush=True)
        output = args.output_dir
        benchmark.save(output / 'config.json', config)
        benchmark.save(output / 'split_manifest.json', manifest)
        manifest_hash = benchmark.sha(output / 'split_manifest.json')
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        criterion = nn.CrossEntropyLoss()
        shuffle = torch.Generator().manual_seed(seed)
        best, stale = -1.0, 0
        with (output / 'metrics.jsonl').open('w', encoding='utf-8') as log:
            for epoch in range(1, args.epochs + 1):
                start = time.monotonic()
                plan, plan_hash = augmentation.epoch_plan(manifest['train'], epoch, seed)
                dataset = SourceTrainingEpoch(images, labels, manifest['train'], plan)
                loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=shuffle, num_workers=0)
                model.train()
                train_loss = 0.0
                for batch, truth in loader:
                    inputs = tuple(tensor.to(args.device) for tensor in prepare(batch.numpy()))
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(*inputs), truth.to(args.device))
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item() * len(truth)
                model.eval()
                logits = predict(model, val_features, args.device, BATCH_SIZE)
                validation = benchmark.metrics(logits, val_labels)
                val_loss = criterion(torch.from_numpy(logits), torch.from_numpy(val_labels)).item()
                record = {
                    'epoch': epoch, 'train_loss': train_loss / len(labels), 'val_loss': val_loss,
                    'lr': optimizer.param_groups[0]['lr'], 'seconds': time.monotonic() - start,
                    'augmentation_plan_sha256': plan_hash,
                    'augmentation_counts': dict(Counter(entry.kind for entry in plan)),
                    **validation,
                }
                log.write(json.dumps(record, allow_nan=False) + '\n')
                log.flush()
                if validation['macro_f1'] > best:
                    best, stale = validation['macro_f1'], 0
                    checkpoint = {
                        'model': model.state_dict(), 'epoch': epoch, 'config': config, 'validation': validation,
                        'source_sha256': manifest['sha256'], 'split_manifest_sha256': manifest_hash,
                    }
                    temporary = output / 'best.tmp'
                    torch.save(checkpoint, temporary)
                    temporary.replace(output / 'best.pt')
                    benchmark.save(output / 'best_validation.json', record)
                else:
                    stale += 1
                scheduler.step()
                print(json.dumps(record, allow_nan=False), flush=True)
                if stale >= PATIENCE:
                    break
        status.update(epochs_completed=epoch, best_val_macro_f1=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--direction', choices=DIRECTIONS, required=True)
    parser.add_argument('--model', choices=REPRESENTATION_KIND, required=True)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help='Training seed (default: %(default)s)')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=MAX_EPOCHS, help='Use 100 for formal runs; shorter for synthetic smoke tests')
    args = parser.parse_args()
    if not 1 <= args.epochs <= MAX_EPOCHS or args.threads < 1:
        parser.error('Expected 1–100 epochs and positive threads')
    if not is_training_seed(args.seed):
        parser.error('--seed must be an integer in [0, 2**64 - 1]')
    train(args)


if __name__ == '__main__':
    main()
