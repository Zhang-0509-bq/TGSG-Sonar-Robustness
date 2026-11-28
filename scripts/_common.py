import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DIRECTIONS = ("wt-to-tt", "tt-to-wt")
MODELS = ("B3", "B4", "B5", "B6", "B7", "M1")
SEEDS = (11, 22, 33)
DATASETS = {
    "WT": ("marine-debris-watertank-classification-96x96.hdf5",
           "b36da2bfa1e8f8ef6ff9ab15b949e7f7",
           "2d88f7e26a7b44b4f617dba6643e8d1b7547208e96f9200cce598387e2c47d58"),
    "TT": ("marine-debris-turntable-classification-object_classes-platform-96x96.hdf5",
           "5c14a87dfbb4847d967e03b4b338a112",
           "07e8d0c9027d2effe4dd2256acce751a02e19069c64be48cc5813821031b497d"),
}

PROTOCOL_SHA256 = {'training': '884415223bf316928418f2ef99e7a0ad9e56e7dfee266e42308a128f61b42e01', 'evaluation': 'a882351999784d1427ecc74897dc6955fbbde2210ce74e01b533e804239e5f03'}

def configuration(kind, path=None):
    original = ROOT / "configs" / kind / "protocol.json"
    if hashlib.sha256(original.read_bytes()).hexdigest() != PROTOCOL_SHA256[kind]:
        raise ValueError("Canonical protocol was modified; consult the provenance audit")
    expected = json.loads(original.read_text(encoding="utf-8"))
    value = json.loads(Path(path or original).read_text(encoding="utf-8"))
    if value != expected:
        raise ValueError("Configuration differs from the archived formal protocol")
    return value

def output_path(value):
    path = Path(value).resolve()
    if ROOT / "runs" not in path.parents:
        raise ValueError("Output must be a new directory below this repository's runs/")
    if path.exists():
        raise FileExistsError("Refusing to overwrite an existing run")
    return path

def json_print(value):
    print(json.dumps(value, indent=2, allow_nan=False))
