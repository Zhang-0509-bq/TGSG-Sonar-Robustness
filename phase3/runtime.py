"""Run provenance and inference shared by the Phase 3 commands."""

from contextlib import contextmanager
import platform

from .legacy import ROOT, benchmark
import h5py
import numpy as np
import pywt
import scipy
import torch
import torchvision

DEFAULT_SEED = 11
BATCH_SIZE = 32
DIRECTIONS = {'wt-to-tt': ('watertank', 'turntable'), 'tt-to-wt': ('turntable', 'watertank')}
CODE_FILES = (
    'phase3/__init__.py', 'phase3/legacy.py', 'phase3/augmentation.py', 'phase3/inputs.py',
    'phase3/nets.py', 'phase3/runtime.py', 'phase3/train.py', 'phase3/evaluate.py',
    'phase2/data.py', 'phase2/models.py', 'phase2/evaluate_baselines.py', 'phase1b/corruptions.py',
)


def versions():
    return {
        'python': platform.python_version(), 'torch': str(torch.__version__),
        'torchvision': torchvision.__version__, 'numpy': np.__version__,
        'scipy': scipy.__version__, 'pywavelets': pywt.__version__, 'h5py': h5py.__version__,
    }


def code_hashes():
    return {name: benchmark.sha(ROOT / name) for name in CODE_FILES}


def is_training_seed(seed):
    return type(seed) is int and 0 <= seed < 2**64


def configure_torch(device, threads, seed=DEFAULT_SEED):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; explicitly select CPU for local smoke tests')
        torch.cuda.manual_seed_all(seed)


@contextmanager
def new_run(directory):
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / 'status.json'
    benchmark.save(path, {'status': 'RUNNING'})
    details = {}
    try:
        yield details
    except Exception as error:
        benchmark.save(path, {'status': 'FAILED', 'error': str(error)})
        raise
    else:
        benchmark.save(path, {'status': 'SUCCESS', **details})


def predict(model, features, device, batch_size):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(features[0]), batch_size):
            batch = tuple(inputs[start:start + batch_size].to(device) for inputs in features)
            outputs.append(model(*batch).cpu().numpy())
    return np.concatenate(outputs)
