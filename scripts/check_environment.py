"""Inspect dependencies and configuration without requiring CUDA."""
import argparse
import importlib
from pathlib import Path
from _common import ROOT, DATASETS, configuration, json_print

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT/"data")
    a = p.parse_args()
    configuration("training"); configuration("evaluation")
    dependencies = {}
    for name in ["numpy", "scipy", "pywt", "h5py", "torch", "torchvision", "matplotlib"]:
        try:
            module = importlib.import_module(name)
            dependencies[name] = {"available": True, "version": str(module.__version__)}
        except Exception as e:
            dependencies[name] = {"available": False, "error_type": type(e).__name__}
    gpu = None
    if dependencies["torch"]["available"]:
        import torch
        gpu = {"available": torch.cuda.is_available(), "cuda_version": torch.version.cuda}
    ready = all(x["available"] for x in dependencies.values())
    json_print({"dependencies": dependencies, "cpu_dependencies_ready": ready, "gpu": gpu,
        "configurations": "PASS", "datasets_present": {k:(a.data_dir/v[0]).is_file() for k,v in DATASETS.items()}})
    return 0 if ready else 1

if __name__ == "__main__":
    raise SystemExit(main())
