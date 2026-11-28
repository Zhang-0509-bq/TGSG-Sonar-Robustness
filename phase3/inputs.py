"""Frozen representations and source-only input statistics."""

import hashlib

import numpy as np
import torch

from .legacy import data

BANDS = ('LL', 'LH', 'HL', 'HH')
DESCRIPTOR_ORDER = [f'{band}/{name}' for band in BANDS for name in ('mean', 'mean_abs', 'std', 'rms')]
REPRESENTATION_KIND = {'B3': 'gray', 'B4': 'gray51', 'B5': 'dwt', 'B6': 'dwt', 'B7': 'dwt', 'M1': 'dwt'}
SHAPES = {'gray': (1, 96, 96), 'gray51': (1, 51, 51), 'dwt': (4, 51, 51)}
FLOOR = 1e-6


def raw_hash(image):
    return hashlib.sha256(np.asarray(image, dtype='<f4').tobytes()).hexdigest()


def with_identity(records, images, digest):
    return [
        dict(record, sample_id=f"{digest}/{record['split']}/{record['index']}",
             original_raw_float32_sha256=raw_hash(image))
        for record, image in zip(records, images)
    ]


def descriptors(coefficients):
    values = np.asarray(coefficients, dtype=np.float64)
    spatial = (-2, -1)
    return np.stack((
        values.mean(axis=spatial),
        np.abs(values).mean(axis=spatial),
        values.std(axis=spatial),
        np.sqrt(np.square(values).mean(axis=spatial)),
    ), axis=-1).reshape(len(values), 16).astype(np.float32)


def fit_statistics(clean_source_train, variant):
    kind = REPRESENTATION_KIND[variant]
    training = data.representation(clean_source_train, kind)
    axes = (0, 2, 3)
    mean = training.mean(axis=axes, dtype=np.float64).astype(np.float32)
    std = training.std(axis=axes, dtype=np.float64).astype(np.float32)
    normalization = {
        'shape': list(training.shape[1:]),
        'mean': mean.tolist(),
        'std': np.maximum(std, FLOOR).tolist(),
    }
    descriptor_statistics = None
    if variant == 'M1':
        features = descriptors(training)
        descriptor_statistics = {
            'order': DESCRIPTOR_ORDER,
            'mean': features.mean(axis=0, dtype=np.float64).astype(np.float32).tolist(),
            'std': np.maximum(features.std(axis=0, dtype=np.float64).astype(np.float32), FLOOR).tolist(),
        }
    return normalization, descriptor_statistics


def _moments(statistics, width):
    mean = np.asarray(statistics['mean'], dtype=np.float32)
    std = np.asarray(statistics['std'], dtype=np.float32)
    if (mean.shape != (width,) or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError('Invalid source statistics')
    return mean, std


class Preprocessor:
    def __init__(self, variant, normalization, descriptor_statistics):
        self.kind = REPRESENTATION_KIND[variant]
        expected = SHAPES[self.kind]
        if normalization['shape'] != list(expected):
            raise ValueError('Normalization shape does not match the model representation')
        self.mean, self.std = _moments(normalization, expected[0])
        self.descriptor_moments = None
        if variant == 'M1':
            if descriptor_statistics is None or descriptor_statistics['order'] != DESCRIPTOR_ORDER:
                raise ValueError('M1 requires the source training descriptor order and statistics')
            self.descriptor_moments = _moments(descriptor_statistics, len(DESCRIPTOR_ORDER))

    def __call__(self, images):
        raw = data.representation(images, self.kind)
        normalized = (raw - self.mean[None, :, None, None]) / self.std[None, :, None, None]
        inputs = (torch.from_numpy(normalized),)
        if self.descriptor_moments is not None:
            mean, std = self.descriptor_moments
            inputs += (torch.from_numpy((descriptors(raw) - mean) / std),)
        return inputs
