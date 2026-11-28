"""File contracts and provenance shared by Phase 3E entry points."""

import argparse
import csv
import json
from pathlib import Path
import re
from zipfile import ZipFile

from phase3.evaluate import load_checkpoint
from phase3.inputs import REPRESENTATION_KIND, with_identity
from phase3.legacy import benchmark
from phase3.runtime import DIRECTIONS

MODELS = tuple(REPRESENTATION_KIND)
SEEDS = (11, 22, 33)
DIRECTION_LABEL = {'wt-to-tt': 'Watertank to Turntable', 'tt-to-wt': 'Turntable to Watertank'}
CORRUPTION_LABEL = {'clean': 'Clean', 'speckle_like': 'Speckle-like', 'contrast': 'Contrast',
                    'blur': 'Blur', 'gain': 'Gain', 'gaussian': 'Gaussian'}


def run_path(stage, direction, model, seed):
    return f'{stage}/{direction}/{model}_s{seed}'


class Results:
    """Open an existing results_phase3 directory or a review ZIP without extraction."""
    def __init__(self, location):
        self.location = Path(location)
        self.archive = None

    def __enter__(self):
        if self.location.is_dir():
            return self
        if not self.location.is_file():
            raise FileNotFoundError(f'Missing Phase 3 results: {self.location}')
        self.archive = ZipFile(self.location)
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.archive is not None:
            self.archive.close()

    def read(self, relative):
        if self.archive is None:
            path = self.location / relative
            if not path.is_file():
                raise FileNotFoundError(f'Missing Phase 3 result: {path}')
            return path.read_bytes()
        for name in (f'results_phase3/{relative}', relative):
            try:
                return self.archive.read(name)
            except KeyError:
                pass
        raise FileNotFoundError(f'Missing Phase 3 result: {self.location}!{relative}')

    def json(self, relative):
        return json.loads(self.read(relative))


def verified_provenance(results, direction, model, seed):
    run = run_path('eval', direction, model, seed)
    status = results.json(f'{run}/status.json')
    if status.get('status') != 'SUCCESS' or status.get('conditions') != 17:
        raise ValueError(f'Expected successful 17-condition Phase 3 evaluation in {run}')
    if results.json(f'{run}/corruption_spec.json') != benchmark.SPEC:
        raise ValueError(f'Frozen Benchmark v2 mismatch in {run}')
    provenance = results.json(f'{run}/provenance.json')
    config = provenance['training_config']
    if ((provenance['direction'], provenance['model']) != (direction, model)
            or (config['direction'], config['model'], config['seed']) != (direction, model, seed)
            or provenance.get('target_corruptions') is not False):
        raise ValueError(f'Run identity or target treatment mismatch in {run}')
    for name in ('checkpoint', 'training_manifest', 'training_config'):
        if not re.fullmatch('[0-9a-f]{64}', provenance['hashes'][name]):
            raise ValueError(f'Invalid {name} hash in {run}')
    return run, provenance


def load_source_test(args, direction):
    source = DIRECTIONS[direction][0]
    path = getattr(args, source)
    if not path.is_file():
        raise FileNotFoundError(f'Missing source test HDF5: {path}')
    images, _, ids, digest = benchmark.load_test(path)
    return images, with_identity(ids, images, digest), digest


def verified_checkpoint(results, root, direction, variant, seed, digest, manifest):
    source = DIRECTIONS[direction][0]
    run, provenance = verified_provenance(results, direction, variant, seed)
    if (provenance['datasets'][source]['sha256'] != digest
            or results.json(f'{run}/source_manifest.json') != manifest):
        raise ValueError(f'Source test identity mismatch in {run}')
    checkpoint = root / run_path('train', direction, variant, seed) / 'best.pt'
    for path in (checkpoint, checkpoint.with_name('config.json'), checkpoint.with_name('split_manifest.json')):
        if not path.is_file():
            raise FileNotFoundError(f'Missing Phase 3 checkpoint or sidecar: {path}')
    if benchmark.sha(checkpoint) != provenance['hashes']['checkpoint']:
        raise ValueError(f'Checkpoint SHA256 differs from official evaluation: {checkpoint}')
    model, prepare, config, hashes = load_checkpoint(checkpoint, direction, digest)
    if hashes != provenance['hashes'] or config != provenance['training_config']:
        raise ValueError(f'Checkpoint metadata differs from official evaluation: {checkpoint}')
    return model, prepare, hashes, run


def analysis_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for dataset in ('watertank', 'turntable'):
        parser.add_argument(f'--{dataset}', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True, help='Phase 3 results directory or review ZIP')
    parser.add_argument('--checkpoints', type=Path, required=True, help='results_phase3 directory containing train/')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    return parser


def write_csv(path, rows, fields=None):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
