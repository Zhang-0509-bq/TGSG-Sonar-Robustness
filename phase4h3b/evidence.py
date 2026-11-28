"""Read the matching Phase 3D and 3E archives without importing model code."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

ARCHIVE_DIGESTS = (
    "2aa5bd99fd3e5a3819321d11911b54fe7c91d5315ba5cbce01c433a306d79604",
    "063ef371f690b67d88760c6600b65c6ec393f4e04b2a2315e1d821548a2eabee",
)
DIRECTIONS = {"wt-to-tt": "watertank", "tt-to-wt": "turntable"}
SEEDS = (11, 22, 33)
BANDS = ("LL", "LH", "HL", "HH")
CLASSES = ("bottle", "can", "propeller", "tire", "valve")
FOCUS = (("speckle_like", 3), ("gaussian", 3), ("blur", 3))
GATE_MEMBER = "phase3e_outputs/gates/gate_responses.csv"
TABLE_MEMBER = "phase3e_outputs/paper_with_latency/table_provenance.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class RunKey:
    direction: str
    seed: int

    @property
    def suffix(self):
        return f"{self.direction}/M1_s{self.seed}"


@dataclass
class Reference:
    key: RunKey
    spec: dict
    provenance: dict
    manifest: list
    conditions: tuple
    metrics: dict
    realizations: dict
    logits: dict
    gates: dict

    @property
    def sample_ids(self):
        return tuple(row["sample_id"] for row in self.manifest)

    @property
    def identity(self):
        dataset = self.provenance["datasets"][DIRECTIONS[self.key.direction]]["sha256"]
        return (self.key.direction, self.key.seed, self.provenance["hashes"]["checkpoint"], dataset)


def read_gate_rows(archive):
    result = {}
    data = archive.read(GATE_MEMBER).decode("utf-8-sig")
    for row in csv.DictReader(StringIO(data, newline="")):
        key = RunKey(row["direction"], int(row["seed"]))
        condition = row["corruption"], int(row["severity"])
        sample = row["sample_id"]
        index = (key, condition, sample)
        require(index not in result, f"Duplicate Phase 3E gate row: {index}")
        result[index] = row
    return result


def read_reference(archive, gate_rows, key, table):
    base = f"results_phase3/eval/{key.suffix}/"
    training = f"results_phase3/train/{key.suffix}/"

    def read(name):
        return json.loads(archive.read(base + name))

    status = read("status.json")
    require(status.get("status") == "SUCCESS" and status.get("conditions") == 17,
            f"Incomplete reference evaluation: {key.suffix}")
    provenance = read("provenance.json")
    config = provenance["training_config"]
    require((provenance["direction"], provenance["model"], config["seed"]) ==
            (key.direction, "M1", key.seed), f"Different model, direction, or seed: {key.suffix}")
    require(tuple(provenance["classes"]) == CLASSES and tuple(config["classes"]) == CLASSES,
            f"Class order mismatch: {key.suffix}")
    require(provenance["target_corruptions"] is False and provenance["batch_size"] == 32
            and provenance["threads"] == 4 and provenance["device"] == "cuda",
            f"Unexpected official evaluation settings: {key.suffix}")
    require(json.loads(archive.read(training + "config.json")) == config,
            f"Reference training config differs: {key.suffix}")
    for name, filename in (("training_config", "config.json"), ("training_manifest", "split_manifest.json")):
        digest = sha256(archive.read(training + filename)).hexdigest()
        require(digest == provenance["hashes"][name] == table[name], f"Bad {name}: {key.suffix}")
    require(provenance["hashes"]["checkpoint"] == table["checkpoint"], f"Checkpoint reference mismatch: {key.suffix}")
    require({d: v["sha256"] for d, v in provenance["datasets"].items()} == table["dataset_sha256"],
            f"Dataset reference mismatch: {key.suffix}")
    spec_bytes = archive.read(base + "corruption_spec.json")
    require(sha256(spec_bytes).hexdigest() == provenance["spec_sha256"], f"Spec hash differs: {key.suffix}")
    spec = json.loads(spec_bytes)
    conditions = (("clean", 0, 0.0),) + tuple(
        (kind, level, strength) for kind, levels in spec["levels"].items()
        for level, strength in enumerate(levels, 1)
    )
    require(len(conditions) == 16 and spec["version"] == "benchmark-v2" and spec["seed"] == 1729,
            f"Unexpected source condition set: {key.suffix}")

    metric_bytes = archive.read(base + "metrics.json")
    require(sha256(metric_bytes).hexdigest() == table["metrics_sha256"], f"Metric hash differs: {key.suffix}")
    source_metrics = [row for row in json.loads(metric_bytes) if row["role"] == "source"]
    require(tuple((r["corruption"], r["severity"], r["strength"]) for r in source_metrics) == conditions,
            f"Official source condition/strength order mismatch: {key.suffix}")
    metrics = {(r["corruption"], r["severity"]): r for r in source_metrics}

    manifest = read("source_manifest.json")
    samples = {r["sample_id"]: r for r in manifest}
    dataset = provenance["datasets"][DIRECTIONS[key.direction]]["sha256"]
    require(len(samples) == len(manifest), f"Duplicate source manifest key: {key.suffix}")
    for sid, row in samples.items():
        require(sid == f'{dataset}/test/{row["index"]}' and row["split"] == "test" and row["class_name"] in CLASSES,
                f"Source manifest identity mismatch: {key.suffix} {sid}")
    realization_rows = [row for row in read("realizations.json") if row["sample_id"] in samples]
    realizations = {(r["corruption"], r["severity"], r["sample_id"]): r["raw_float32_sha256"]
                    for r in realization_rows}
    expected = {(kind, level, sid) for kind, level, _ in conditions for sid in samples}
    require(set(realizations) == expected and len(realizations) == len(realization_rows),
            f"Missing, duplicate, or extra source realizations: {key.suffix}")

    predictions = {c: [] for c in metrics}
    id_order = {c: [] for c in metrics}
    for line in archive.read(base + "predictions.jsonl").splitlines():
        row = json.loads(line)
        if row["role"] != "source":
            continue
        condition = row["corruption"], row["severity"]
        sid = row["sample_id"]
        original = samples[sid]
        require(row["true_class"] == original["class_name"] and
                row["original_raw_float32_sha256"] == original["original_raw_float32_sha256"] and
                row["raw_float32_sha256"] == realizations[(*condition, sid)],
                f"Prediction identity mismatch: {key.suffix} {condition} {sid}")
        logits = row["logits"]
        require(len(logits) == len(CLASSES) and all(map(isfinite, logits)),
                f"Invalid saved logits: {key.suffix} {condition} {sid}")
        predictions[condition].append(logits)
        id_order[condition].append(sid)

    gates = {}
    for kind, level, strength in conditions:
        c = kind, level
        require(id_order[c] == list(samples) and metrics[c]["n"] == len(manifest),
                f"Source predictions differ in membership/order: {key.suffix} {c}")
        values = []
        for sample, original in samples.items():
            row = gate_rows.pop((key, c, sample))
            require(row["class_name"] == original["class_name"] and int(row["index"]) == original["index"]
                    and row["split"] == original["split"] and float(row["strength"]) == strength
                    and row["original_raw_float32_sha256"] == original["original_raw_float32_sha256"]
                    and row["raw_float32_sha256"] == realizations[(*c, sample)]
                    and row["checkpoint_sha256"] == provenance["hashes"]["checkpoint"],
                    f"Phase 3E gate identity mismatch: {key.suffix} {c} {sample}")
            g = [float(row[b]) for b in BANDS]
            require(all(isfinite(x) and 0 < x < 2 for x in g), f"Invalid saved gate: {key.suffix} {c}")
            values.append(g)
        gates[c] = values
    return Reference(key, spec, provenance, manifest, conditions, metrics, realizations, predictions, gates)


def load_references(phase3d, phase3e):
    archives = (phase3d, phase3e)
    for path, expected in zip(archives, ARCHIVE_DIGESTS):
        require(file_sha256(path) == expected, f"SHA256 differs from the Phase 4H-3A official archive: {path}")
    with ZipFile(phase3d) as formal, ZipFile(phase3e) as timing:
        table = json.loads(timing.read(TABLE_MEMBER))
        indexed = {r["evaluation"]: r for r in table["evaluations"]}
        gates = read_gate_rows(timing)
        result = {}
        for direction in DIRECTIONS:
            for seed in SEEDS:
                key = RunKey(direction, seed)
                result[key] = read_reference(formal, gates, key, indexed["eval/" + key.suffix])
            first = result[RunKey(direction, SEEDS[0])]
            for seed in SEEDS[1:]:
                other = result[RunKey(direction, seed)]
                require((other.manifest, other.conditions, other.realizations) ==
                        (first.manifest, first.conditions, first.realizations),
                        f"Source benchmark differs across seeds: {direction}")
        require(not gates, "Unexpected extra Phase 3E gate rows")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3d", type=Path, default=Path("PHASE3D_MULTISEED_REVIEW.zip"))
    parser.add_argument("--phase3e", type=Path, default=Path("PHASE3E_FINAL_REVIEW.zip"))
    args = parser.parse_args()
    refs = load_references(args.phase3d, args.phase3e)
    count = sum(len(r.sample_ids) * len(r.conditions) for r in refs.values())
    print(f"Reference archive verification PASS: {len(refs)} runs, {count} joined source prediction/gate records.")


if __name__ == "__main__":
    main()

