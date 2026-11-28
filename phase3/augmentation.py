"""Model-independent augmentation of source training images."""

import hashlib
import json
from typing import NamedTuple

import numpy as np

from .legacy import benchmark

VERSION = 'phase3-source-augmentation-v1'
RANGES = {
    'speckle_like': (0.02, 0.20),
    'gaussian': (0.005, 0.06),
    'blur': (0.30, 1.20),
    'contrast': (0.05, 0.40),
    'gain': (0.02, 0.25),
}
CHOICES = ('clean', *RANGES)
PROBABILITIES = (0.50, 0.10, 0.10, 0.10, 0.10, 0.10)


class Draw(NamedTuple):
    kind: str
    strength: float
    corruption_seed: int


def specification():
    return {
        'version': VERSION,
        'seed_key': ['version', 'training_seed', 'epoch_1based', 'sample_id'],
        'rng': 'SHA256 compact JSON; first/last 16 bytes are PCG64 plan seed/frozen corrupt seed',
        'selection_probabilities': dict(zip(CHOICES, PROBABILITIES)),
        'uniform_strength_ranges': {name: list(bounds) for name, bounds in RANGES.items()},
        'bounds': [0, 1],
    }


def draw(sample_id, epoch, training_seed):
    key = json.dumps([VERSION, training_seed, epoch, sample_id], separators=(',', ':')).encode('utf-8')
    digest = hashlib.sha256(key).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], 'big')))
    kind = str(rng.choice(CHOICES, p=PROBABILITIES))
    strength = 0.0 if kind == 'clean' else float(rng.uniform(*RANGES[kind]))
    return Draw(kind, strength, int.from_bytes(digest[16:], 'big'))


def epoch_plan(records, epoch, training_seed):
    plan = [draw(record['sample_id'], epoch, training_seed) for record in records]
    payload = [(record['sample_id'], entry) for record, entry in zip(records, plan)]
    digest = hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode('utf-8')).hexdigest()
    return plan, digest


def apply(image, sample_id, entry):
    if entry.kind == 'clean':
        return image
    image_2d, _ = benchmark.corrupt(
        image[0], entry.kind, entry.strength, sample_id=sample_id,
        seed=entry.corruption_seed, bounds=(0, 1),
    )
    return image_2d[None]
