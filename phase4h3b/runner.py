"""Run the three preregistered gate arms on frozen, strictly verified M1 checkpoints."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from phase3.evaluate import conditions
from phase3.inputs import with_identity, raw_hash
from phase3.legacy import benchmark
from phase3.runtime import BATCH_SIZE, CODE_FILES, configure_torch, new_run, versions
from phase3e.common import Results, verified_checkpoint

from .evidence import BANDS, CLASSES, DIRECTIONS, FOCUS, RunKey, file_sha256, load_references, require
from .intervention import CleanGates, METRIC_ATOL, batch_digest, correctness, frozen_state, parity, predict

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ("clean", 0)
CONTRASTS = (("A", "C"), ("A", "B"), ("C", "B"))
SMOKE_KEY = RunKey("wt-to-tt", 22)
PROTOCOL_ID = "phase4h3a-frozen-gate-v1"


def save(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def jsonl(stream, obj):
    stream.write(json.dumps(obj, allow_nan=False, ensure_ascii=False) + "\n")
    stream.flush()


def environment(device):
    configure_torch(device.type, 4)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.empty(1, device=device)
    info = {
        **versions(),
        "device": str(device),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "batch_size": BATCH_SIZE,
        "dtype": "float32",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "autocast": torch.is_autocast_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }
    require(not info["autocast"], "Autocast must be disabled")
    return info


@dataclass
class Source:
    images: np.ndarray
    labels: np.ndarray
    manifest: list
    digest: str


def load_sources(args, refs):
    sources = {}
    for direction, domain in DIRECTIONS.items():
        path = getattr(args, domain)
        images, labels, ids, digest = benchmark.load_test(path)
        manifest = with_identity(ids, images, digest)
        for key, reference in refs.items():
            if key.direction != direction:
                continue
            require(manifest == reference.manifest and digest == reference.identity[3],
                    f"Source data/labels/order differ from archive: {key.suffix}")
            require(reference.spec == benchmark.SPEC and reference.conditions == tuple(conditions("source")),
                    f"Current evaluator differs from frozen spec: {key.suffix}")
            expected_labels = [CLASSES.index(row["class_name"]) for row in manifest]
            require(labels.tolist() == expected_labels, f"Incorrect label order: {key.suffix}")
        sources[direction] = Source(images, labels, manifest, digest)
    require(len({s.digest for s in sources.values()}) == 2, "Identical WT and TT HDF5")
    return sources


def checked_model(results, root, reference, source, device):
    key = reference.key
    model, prepare, hashes, _ = verified_checkpoint(
        results, root, key.direction, "M1", key.seed, source.digest, source.manifest)
    require(hashes == reference.provenance["hashes"], f"Loaded checkpoint differs: {key.suffix}")
    model.to(device)
    return model, prepare, hashes


def protected_files(args):
    trees = [p.resolve() for p in (args.checkpoints, ROOT / "configs", ROOT / "results")]
    direct = {args.phase3d.resolve(), args.phase3e.resolve(), args.watertank.resolve(), args.turntable.resolve()}
    direct.update(ROOT / name for name in (*CODE_FILES, "phase3e/common.py"))
    direct.update(Path(__file__).parent.glob("*.py"))
    direct.add(Path(__file__).with_name("run_linux.sh"))
    return trees, direct


def snapshot(trees, direct):
    files = set(direct)
    for tree in trees:
        files.update(p for p in tree.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {str(p): file_sha256(p) for p in sorted(files)}


def guard_output(output, trees, direct):
    output = output.resolve()
    require(not output.exists(), f"Output already exists: {output}")
    for path in [*trees, *direct]:
        path = path.resolve()
        require(output != path and path not in output.parents and output not in path.parents,
                f"Output overlaps protected input: {path}")
    return output


def validated_prepare(prepare, source, ref, condition):
    kind, level, strength = condition
    ims = benchmark.perturb(source.images, source.manifest, kind, strength)
    require(ims.dtype == np.float32 and ims.shape == source.images.shape, "Incorrect perturbed array shape or dtype")
    for sid, image in zip(ref.sample_ids, ims):
        require(raw_hash(image) == ref.realizations[kind, level, sid],
                f"Realization SHA256 mismatch: {ref.key.suffix} {kind} L{level} {sid}")
    inputs = prepare(ims)
    require(len(inputs) == 2 and tuple(inputs[0].shape) == (len(ims), 4, 51, 51)
            and tuple(inputs[1].shape) == (len(ims), 16) and all(x.dtype == torch.float32 for x in inputs)
            and all(torch.isfinite(x).all().item() for x in inputs), "Unexpected M1 prepared features")
    return inputs


def condition_record(reference, condition, arm):
    return dict(direction=reference.key.direction, seed=reference.key.seed, arm=arm,
                corruption=condition[0], severity=condition[1], strength=condition[2])


def condition_path(folder, condition):
    return folder / f"{condition[0]}_L{condition[1]}.npz"


def save_forward(folder, condition, logits, gates):
    folder.mkdir(parents=True, exist_ok=True)
    with condition_path(folder, condition).open("xb") as f:
        np.savez(f, logits=logits, gates=gates)


def load_forward(folder, condition):
    with np.load(condition_path(folder, condition), allow_pickle=False) as data:
        return data["logits"], data["gates"]


def load_features(folder, condition, expected):
    with np.load(condition_path(folder, condition), allow_pickle=False) as data:
        inputs = (torch.from_numpy(data["coefficients"]), torch.from_numpy(data["descriptor"]))
    require(batch_digest(inputs) == expected, "Prepared inputs differ from A")
    return inputs


def gate_a(model, prepare, ref, source, selected, device, cache, run, events):
    cache.mkdir()
    before = frozen_state(model, prepare)
    records, fixed_inputs = [], {}
    for condition in selected:
        kind, level, _ = condition
        inputs = validated_prepare(prepare, source, ref, condition)
        fingerprint = batch_digest(inputs)
        logits, gates = predict(model, inputs, ref.sample_ids, device, "A", ref.identity)
        require(batch_digest(inputs) == fingerprint, "A modified prepared inputs")
        score, check = parity(logits, gates, ref.logits[kind, level], ref.gates[kind, level],
                              source.labels, ref.sample_ids, ref.metrics[kind, level])
        tag = condition_record(ref, condition, "A")
        jsonl(events, {**tag, **check, "all_realization_hashes_equal": True,
                       "n": len(ref.sample_ids), "input_sha256": fingerprint})
        require(check["passed"], f"Adaptive parity failed: {ref.key.suffix} {kind} L{level}")
        with condition_path(cache, condition).open("xb") as f:
            np.savez(f, coefficients=inputs[0].numpy(), descriptor=inputs[1].numpy())
        fixed_inputs[kind, level] = fingerprint
        save_forward(run / "A", condition, logits, gates)
        records.append({**tag, **score})
    after = frozen_state(model, prepare)
    require(before == after, "A changed model, buffer, or normalization bytes")
    return records, fixed_inputs, {"before": before, "after": after}, file_sha256(condition_path(run / "A", CLEAN))


def intervention_arm(model, prepare, reference, source, device, selected, arm, clean, cache, run, inputs_hashes, reference_state):
    before = frozen_state(model, prepare)
    require(before == reference_state, f"State differs from A before {arm}")
    results = []
    for condition in selected:
        if condition[:2] == CLEAN:
            continue
        fingerprint = inputs_hashes[condition[:2]]
        inputs = load_features(cache, condition, fingerprint)
        logits, gated = predict(model, inputs, reference.sample_ids, device, arm, reference.identity, clean)
        require(batch_digest(inputs) == fingerprint, f"{arm} modified prepared features")
        save_forward(run / arm, condition, logits, gated)
        score = benchmark.metrics(logits, source.labels)
        results.append({**condition_record(reference, condition, arm), **score})
    after = frozen_state(model, prepare)
    require(after == before, f"{arm} changed model, buffer, or normalization bytes")
    return results, {"before": before, "after": after}


def control_checks(model, prepare, ref, source, device, clean, cached, run, fingerprints, state):
    """Check clean C=A and replay the focus batch after completing B and C."""
    stop = min(BATCH_SIZE, len(ref.sample_ids))
    ids, labels = ref.sample_ids[:stop], source.labels[:stop]
    for condition, arm in ((CLEAN, "C"), (FOCUS[0], "A")):
        inputs = load_features(cached, condition, fingerprints[condition[:2]])
        clean_or_focus = tuple(x[:stop] for x in inputs)
        actual, gates = predict(model, clean_or_focus, ids, device, arm, ref.identity, clean)
        original, original_gates = load_forward(run / "A", condition)
        expected_score = benchmark.metrics(original[:stop], labels)
        _, event = parity(actual, gates, original[:stop], original_gates[:stop], labels, ids, expected_score)
        require(event["passed"], f"Control check failed for {ref.key.suffix} {condition} {arm}")
        require(batch_digest(inputs) == fingerprints[condition[:2]], "Control check modified shared inputs")
    clean_inputs = load_features(cached, CLEAN, fingerprints[CLEAN])
    predict(model, tuple(x[:stop] for x in clean_inputs), ids, device, "B", ref.identity)
    require(batch_digest(clean_inputs) == fingerprints[CLEAN], "Clean B integrity check changed input")
    require(frozen_state(model, prepare) == state, "State differs after controls")
    return {"clean_c_matches_a": True, "clean_b_unit_gate": True, "focus_a_replay_matches": True,
            "clean_control_images": stop, "focus_replay_images": stop}


def paired_counts(ref, source, selected, run):
    for condition in selected:
        if condition[:2] == CLEAN:
            continue
        arrays = {arm: load_forward(run / arm, condition)[0] for arm in ("A", "B", "C")}
        for left, right in CONTRASTS:
            record = condition_record(ref, condition, left)
            record.pop("arm")
            yield {**record, "contrast": f"{left}-{right}",
                   **correctness(arrays[left], arrays[right], source.labels)}


def evaluate(args, refs, device, sources=None, out=None):
    """Internal evaluation path. The CLI supplies only hash-pinned formal references."""
    selected_keys = (SMOKE_KEY,) if args.command == "smoke" else tuple(refs)
    out = out or args.output_dir
    stages = []
    official_scores = []
    counts = []
    state = {}
    with Results(args.phase3d) as legacy, TemporaryDirectory(prefix="prepared-", dir=out) as stage:
        source_sets = load_sources(args, refs) if sources is None else sources
        cache = Path(stage)
        with (out / "adaptive_parity.jsonl").open("x", encoding="utf-8") as events:
            for key in selected_keys:
                ref, source = refs[key], source_sets[key.direction]
                selected = tuple(c for c in ref.conditions if args.command != "smoke" or c[:2] in (CLEAN, FOCUS[0]))
                require(len(selected) == (2 if args.command == "smoke" else 16), "Missing required conditions")
                run = out / "internal" / key.suffix
                run.mkdir(parents=True)
                save(run / "source_manifest.json", source.manifest)
                save(run / "reference.json", {
                    "protocol_id": PROTOCOL_ID, "band_order": BANDS, "class_order": CLASSES,
                    "run": key.suffix, "spec": ref.spec, "checkpoint_identity": ref.identity,
                    "config": ref.provenance["training_config"], "versions": ref.provenance["versions"],
                })
                cached = cache / key.suffix
                cached.parent.mkdir(parents=True, exist_ok=True)
                model, prepare, _ = checked_model(legacy, args.checkpoints, ref, source, device)
                metrics, fingerprint, a_state, clean_hash = gate_a(
                    model, prepare, ref, source, selected, device, cached, run, events)
                del model, prepare
                official_scores.extend(metrics)
                state[key] = a_state
                stages.append((key, selected, run, cached, fingerprint, clean_hash))
                print(f"A parity PASS: {key.suffix}, {len(selected)} source conditions", flush=True)

        # This marker precedes all B/C forwards, including integrity checks.
        save(out / "adaptive_stage.json", {"status": "PASS", "runs": len(stages),
                                           "conditions": len(official_scores)})
        for key, selected, run, cached, fingerprint, clean_hash in stages:
            ref, source = refs[key], source_sets[key.direction]
            model, prepare, _ = checked_model(legacy, args.checkpoints, ref, source, device)
            require(file_sha256(condition_path(run / "A", CLEAN)) == clean_hash, "A clean gate artifact changed")
            _, actual_clean_gates = load_forward(run / "A", CLEAN)
            clean = CleanGates.capture(ref.identity, ref.sample_ids, actual_clean_gates)
            base = state[key]["before"]
            state_by_arm = {"A": state[key]}
            for arm in ("B", "C"):
                metrics, arm_state = intervention_arm(model, prepare, ref, source, device, selected,
                                                       arm, clean, cached, run, fingerprint, base)
                official_scores.extend(metrics)
                state_by_arm[arm] = arm_state
                require(len(metrics) == len(selected)-1, f"Missing {arm} condition result")
            control = control_checks(model, prepare, ref, source, device, clean, cached, run, fingerprint, base)
            save(run / "state_checks.json", {"run": key.suffix, "arms": state_by_arm, "controls": control})
            counts.extend(paired_counts(ref, source, selected, run))
            del model, prepare
            print(f"B/C and frozen-state controls PASS: {key.suffix}", flush=True)

    save(out / "metrics.json", official_scores)
    save(out / "paired_correctness.json", counts)
    return {"checkpoint_runs": len(stages), "metrics_rows": len(official_scores),
            "paired_correctness_rows": len(counts)}


def run_experiment(args):
    trees, direct = protected_files(args)
    out = guard_output(args.output_dir, trees, direct)
    device = torch.device("cuda", args.gpu_index)
    with new_run(out) as status:
        status.update(mode=args.command)
        start = time.perf_counter()
        before = snapshot(trees, direct)
        save(out / "frozen_files_before.json", before)
        save(out / "protected_roots.json", [str(p) for p in trees])
        try:
            info = environment(device)
            save(out / "environment.json", info)
            refs = load_references(args.phase3d, args.phase3e)
            sources = load_sources(args, refs)
            active = [refs[SMOKE_KEY]] if args.command == "smoke" else refs.values()
            cache_bytes = sum(len(r.sample_ids) * (4 * 51 * 51 + 16) * 4 *
                              (2 if args.command == "smoke" else 16) for r in active)
            free_bytes = shutil.disk_usage(out).free
            save(out / "run_config.json", {
                "protocol_id": PROTOCOL_ID, "mode": args.command, "batch_size": BATCH_SIZE,
                "estimated_prepared_cache_bytes": cache_bytes, "free_bytes_before": free_bytes,
                "archive_sha256": {"phase3d": before[str(args.phase3d.resolve())],
                                   "phase3e": before[str(args.phase3e.resolve())]},
                "source_conditions": list(conditions("source")),
                "run_keys": [r.key.suffix for r in active],
                "focus_conditions": FOCUS, "target_interventions": False,
                "recorded_environment": {r.key.suffix: r.provenance["versions"] for r in active},
                "code_sha256": {name: before[str(ROOT / name)] for name in (*CODE_FILES, "phase3e/common.py")},
                "recorded_evaluation_code_sha256": {r.key.suffix: r.provenance["code_sha256"] for r in active},
                "intervention_code_sha256": {
                    p.name: before[str(p)] for p in sorted(
                        [*Path(__file__).parent.glob("*.py"), Path(__file__).with_name("run_linux.sh")]
                    )
                },
                "datasets_sha256": {direction: source.digest for direction, source in sources.items()},
            })
            require(free_bytes > cache_bytes, "Insufficient free space for the shared prepared-input cache")
            result = evaluate(args, refs, device, sources=sources, out=out)
        finally:
            after = snapshot(trees, direct)
            changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
            save(out / "frozen_files_after.json", after)
            save(out / "frozen_verification.json", {"unchanged": not changed, "files_before": len(before),
                                                    "files_after": len(after), "changed_paths": changed})
            require(not changed, f"Protected files changed during the run: {changed}")
        status.update(result, elapsed_seconds=time.perf_counter()-start,
                      frozen_files_verified=len(before))


def check_inputs(args):
    refs = load_references(args.phase3d, args.phase3e)
    sources = load_sources(args, refs)
    print(json.dumps({"source_data": {k: {"sha256": v.digest, "n": len(v.labels)} for k, v in sources.items()}}, indent=2))
    with Results(args.phase3d) as legacy:
        for key, ref in refs.items():
            model, prepare, hashes = checked_model(legacy, args.checkpoints, ref, sources[key.direction], torch.device("cpu"))
            print(json.dumps({"run": key.suffix, "strict_loading": "PASS", **hashes, **frozen_state(model, prepare)}))
            del model, prepare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    env = subs.add_parser("env", help="Check imports, CUDA, and deterministic evaluation settings")
    env.add_argument("--gpu-index", type=int, default=0)
    for command in ("check", "smoke", "full"):
        parser = subs.add_parser(command)
        parser.add_argument("--phase3d", required=True, type=Path)
        parser.add_argument("--phase3e", required=True, type=Path)
        parser.add_argument("--checkpoints", required=True, type=Path)
        parser.add_argument("--watertank", required=True, type=Path)
        parser.add_argument("--turntable", required=True, type=Path)
        if command != "check":
            parser.add_argument("--gpu-index", type=int, default=0)
            parser.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    if args.command == "env":
        info = environment(torch.device("cuda", args.gpu_index))
        print(json.dumps(info, indent=2))
    elif args.command == "check":
        torch.set_num_threads(4)
        check_inputs(args)
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()

