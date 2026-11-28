"""Access the frozen script interfaces from a package entry point."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

# The frozen evaluator and its siblings use imports relative to their script directory.
search_path = sys.path[:]
try:
    sys.path.insert(0, str(ROOT / 'phase2'))
    import data
    import models
    from phase2 import evaluate_baselines as benchmark
finally:
    sys.path[:] = search_path

if any(Path(module.__file__).resolve().parent != ROOT / 'phase2' for module in (data, models)):
    raise ImportError('Run Phase 3 with the frozen Phase 2 data and models modules')
