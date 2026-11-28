"""Validate and summarize a successful full Phase 4H-3B run. No Torch required."""

import argparse
from collections import defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile, ZIP_DEFLATED

from .evidence import ARCHIVE_DIGESTS, DIRECTIONS, FOCUS, SEEDS, require

ARMS = ("A", "B", "C")
PAIRS = (("A", "C"), ("A", "B"), ("C", "B"))
METRICS = ("macro_f1", "accuracy")
SCOPES = {"all3": SEEDS, "without11": (22, 33)}
SIGN_EPS_PP = 1e-9
CLEAN = ("clean", 0)
PROTOCOL_ID = "phase4h3a-frozen-gate-v1"


def read(path):
    return json.loads(path.read_bytes())


def csv_write(out, name, rows):
    with (out / name).open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_write(out, name, obj):
    with (out / name).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def row_key(row):
    return row["direction"], row["seed"], row["corruption"], row["severity"]


def unique_index(rows, key):
    d = {}
    for row in rows:
        k = key(row)
        require(k not in d, f"Duplicate key: {k}")
        d[k] = row
    return d


def expected_run(config):
    spec = config["source_conditions"]
    spec_keys = [(c, s) for c, s, _ in spec]
    require(config.get("protocol_id") == PROTOCOL_ID and config.get("mode") == "full"
            and config.get("target_interventions") is False
            and config.get("batch_size") == 32
            and tuple(config["archive_sha256"][k] for k in ("phase3d", "phase3e")) == ARCHIVE_DIGESTS,
            "Full run configuration differs from the approved protocol")
    require(len(spec) == len(set(spec_keys)) == 16 and spec_keys[0] == CLEAN
            and set(spec_keys[1:]) == {(c, s) for c in ("speckle_like", "gaussian", "blur", "contrast", "gain")
                                      for s in (1, 2, 3)}, "Unexpected condition set")
    keys = [(d, s) for d in DIRECTIONS for s in SEEDS]
    require(config.get("run_keys") == [f"{d}/M1_s{s}" for d, s in keys], "Expected all six approved runs")
    return keys, spec


def validated_inputs(run):
    status = read(run / "status.json")
    require(status.get("status") == "SUCCESS" and status.get("mode") == "full",
            "Only a successful full run can be summarized")
    config = read(run / "run_config.json")
    keys, spec = expected_run(config)
    before = read(run / "frozen_files_before.json")
    after = read(run / "frozen_files_after.json")
    freeze = read(run / "frozen_verification.json")
    require(before == after and bool(before) and freeze["unchanged"] and not freeze["changed_paths"]
            and freeze["files_before"] == freeze["files_after"] == len(before),
            "Before/after frozen-file fingerprints differ")
    adaptive = read(run / "adaptive_stage.json")
    require(adaptive == {"status": "PASS", "runs": 6, "conditions": 96}, "Adaptive stage was incomplete")

    parity = unique_index((json.loads(line) for line in (run / "adaptive_parity.jsonl").read_bytes().splitlines()), row_key)
    expected = {(d, s, kind, level) for d, s in keys for kind, level, _ in spec}
    require(set(parity) == expected, "Adaptive parity records incomplete")
    scores = unique_index(read(run / "metrics.json"), lambda r: (*row_key(r), r["arm"]))
    required_scores = {(*key, "A") for key in expected if key[2:] == CLEAN}
    required_scores |= {(*key, arm) for key in expected if key[2:] != CLEAN for arm in ARMS}
    require(set(scores) == required_scores and status.get("metrics_rows") == len(scores) == 276,
            "Wrong full-run score coverage")
    flips = unique_index(read(run / "paired_correctness.json"), lambda r: (*row_key(r), r["contrast"]))
    contrasts = [f"{a}-{b}" for a, b in PAIRS]
    require(set(flips) == {(*key, c) for key in expected if key[2:] != CLEAN for c in contrasts}
            and status.get("paired_correctness_rows") == len(flips) == 270, "Wrong paired accuracy coverage")
    levels = {(kind, level): strength for kind, level, strength in spec}
    supports = dict(zip(DIRECTIONS, (222, 404)))
    for key, r in scores.items():
        require(r["strength"] == levels[key[2:4]] and r["n"] == supports[key[0]]
                and all(isfinite(r[m]) and 0 <= r[m] <= 1 for m in METRICS), f"Invalid score {key}")
    for key, row in parity.items():
        require(row["n"] == supports[key[0]] and row["arm"] == "A"
                and row["strength"] == levels[key[2:4]] and row["passed"]
                and row["all_realization_hashes_equal"] and row["logits_within_tolerance"]
                and row["max_bound_ratio"] <= 1 and row["max_abs_gate_error"] <= 1e-6
                and row["changed_argmax_count"] == 0 and row["confusion_equal"] and row["sample_count_equal"]
                and max(row["accuracy_abs_error"], row["macro_f1_abs_error"]) <= 1e-12,
                f"Adaptive evaluation did not match reference: {key}")

    verified_state = []
    for d, s in keys:
        tag = f"{d}/M1_s{s}"
        state = read(run / "internal" / tag / "state_checks.json")
        require(state["run"] == tag and set(state["arms"]) == set(ARMS)
                and all(state["controls"][k] for k in
                        ("clean_c_matches_a", "clean_b_unit_gate", "focus_a_replay_matches")),
                f"Intervention integrity controls missing: {tag}")
        a_state = state["arms"]["A"]["before"]
        for arm in ARMS:
            require(state["arms"][arm]["before"] == a_state == state["arms"][arm]["after"],
                    f"Frozen-state mismatch: {tag} {arm}")
        verified_state.append(state)
    return keys, spec, scores, flips, parity, verified_state, freeze


def pair_values(left, right):
    return {m + "_delta_pp": 100 * (left[m] - right[m]) for m in METRICS}


def condition_tables(keys, spec, scores, flips):
    basic, paired = [], []
    for d, seed in keys:
        for kind, level, strength in spec:
            key = d, seed, kind, level
            tag = dict(direction=d, seed=seed, corruption=kind, severity=level, strength=strength)
            for arm in (("A",) if (kind, level) == CLEAN else ARMS):
                row = scores[(*key, arm)]
                basic.append(dict(**tag, arm=arm, n=row["n"],
                                  **{m + "_pct": 100 * row[m] for m in METRICS}))
            if (kind, level) == CLEAN:
                continue
            for a, b in PAIRS:
                contrast = f"{a}-{b}"
                v = pair_values(scores[(*key, a)], scores[(*key, b)])
                f = flips[(*key, contrast)]
                n = f["n"]
                gain, loss = (f[k] for k in ("right_wrong_to_left_correct", "right_correct_to_left_wrong"))
                require(n == scores[(*key, a)]["n"] and 0 <= gain and 0 <= loss and gain+loss <= n
                        and isclose(v["accuracy_delta_pp"], 100*(gain-loss)/n, rel_tol=0, abs_tol=SIGN_EPS_PP),
                        f"Wrong paired correctness counts: {key} {contrast}")
                paired.append(dict(**tag, contrast=contrast, **v,
                                   n=n, right_wrong_to_left_correct=gain, right_correct_to_left_wrong=loss,
                                   recovery_pct=100*gain/n, loss_pct=100*loss/n))
    return basic, paired


def performance_tables(keys, spec, scores):
    levels = [(kind, level) for kind, level, _ in spec if (kind, level) != CLEAN]
    families = tuple(dict.fromkeys(kind for kind, _ in levels))
    groups = {"MC": levels, "WC": levels, **{name: [c for c in levels if c[0] == name] for name in families}}
    model_rows, paired = [], []
    for d, seed in keys:
        for group, selected in groups.items():
            results = {}
            for arm in ARMS:
                group_scores = [scores[(d, seed, *c, arm)] for c in selected]
                values = {}
                worst = {}
                for m in METRICS:
                    v = [r[m] for r in group_scores]
                    values[m] = min(v) if group == "WC" else mean(v)
                    worst[m] = ",".join(f"{k}/L{s}" for (k, s), x in zip(selected, v) if x == values[m]) if group == "WC" else ""
                results[arm] = values
                model_rows.append(dict(direction=d, seed=seed, group=group, arm=arm, conditions=len(selected),
                                       **{m + "_pct": 100 * values[m] for m in METRICS},
                                       **{m + "_worst_conditions": worst[m] for m in METRICS}))
            for a, b in PAIRS:
                paired.append(dict(direction=d, seed=seed, group=group, contrast=f"{a}-{b}",
                                   conditions=len(selected), **pair_values(results[a], results[b])))
    return model_rows, paired


def across_seeds(rows, keys, fields, paired):
    groups = defaultdict(dict)
    for row in rows:
        k = tuple(row[c] for c in keys)
        groups[k][row["seed"]] = row
    result = []
    for key, records in groups.items():
        require(set(records) == set(SEEDS), f"Missing seed for {key}")
        for scope, seeds in SCOPES.items():
            row = dict(zip(keys, key))
            row.update(scope=scope, n_seeds=len(seeds))
            for field in fields:
                values = [records[s][field] for s in seeds]
                row.update({field + "_mean": mean(values), field + "_sample_sd": stdev(values)})
                if paired:
                    pos = sum(x > SIGN_EPS_PP for x in values)
                    neg = sum(x < -SIGN_EPS_PP for x in values)
                    row.update({field + "_positive": pos, field + "_tie": len(seeds)-pos-neg, field + "_negative": neg})
            result.append(row)
    return result


def focus_markdown(rows):
    head = [
        "# Phase 4H-3B | Frozen-checkpoint gate intervention",
        "",
        "All six Adaptive evaluations passed the archived source-condition checks. All contrasts use percentage points.",
        "A-C is the primary contrast. A-B and C-B are supporting comparisons.",
        "",
        "| Source direction | Condition | Contrast | Scope | Macro-F1 mean ± sample SD (pp) | +/0/− | Accuracy mean ± sample SD (pp) | +/0/− |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    lookup = {(r["direction"], r["corruption"], r["severity"], r["contrast"], r["scope"]):r for r in rows}
    for d in DIRECTIONS:
        for k, level in FOCUS:
            for a, b in PAIRS:
                pair = f"{a}-{b}"
                for scope in SCOPES:
                    row = lookup[d, k, level, pair, scope]
                    cells = []
                    for metric in METRICS:
                        tag = metric + "_delta_pp"
                        cells += [f'{row[tag+"_mean"]:+.2f} ± {row[tag+"_sample_sd"]:.2f}',
                                  "/".join(str(row[tag+"_"+s]) for s in ("positive", "tie", "negative"))]
                    head.append("| " + " | ".join([d, f"{k} L{level}", pair, scope, *cells]) + " |")
    primary = [lookup[(d, *FOCUS[0], "A-C", "all3")] for d in DIRECTIONS]
    sensitivity = [lookup[(d, *FOCUS[0], "A-C", "without11")] for d in DIRECTIONS]
    meets = all(a["macro_f1_delta_pp_positive"] >= 2 and b["macro_f1_delta_pp_mean"] > SIGN_EPS_PP
                for a, b in zip(primary, sensitivity))
    head += [
        "", f"Prespecified descriptive speckle-like L3 A-C criterion (Macro-F1): **{'met' if meets else 'not met'}**.",
        "The criterion requires at least two positive seed differences per direction and a positive 22/33 mean in each direction.",
        "This records a descriptive pattern. The effect size and the other conditions remain relevant to interpretation.",
        "",
        "Clean accuracy and Macro-F1 use A. Clean B/C are first-batch integrity checks.",
        "MC and family scores average fixed conditions. WC uses each arm's own condition minimum.",
        "The three seeds share test images. Positive/zero/negative counts do not establish statistical significance.",
        "B may change the distribution seen by the trained backbone. C uses paired clean information and is a diagnostic control.",
    ]
    return "\n".join(head) + "\n"


def public_frozen_path(path):
    path = Path(path)
    root = Path(__file__).resolve().parents[1]
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    parts = path.parts
    if "train" in parts:
        return "checkpoint_input/" + "/".join(parts[parts.index("train"):])
    if "eval" in parts:
        return "checkpoint_input/" + "/".join(parts[parts.index("eval"):])
    return path.name


def summarize(run, out, bundle=None):
    run, out = run.resolve(), out.resolve()
    require(not out.exists() and not run in out.parents and not out in run.parents,
            "Choose a new summary directory separate from the run directory")
    keys, spec, scores, flips, parity, state, freeze = validated_inputs(run)
    frozen_paths = [Path(p).resolve() for p in read(run / "frozen_files_before.json")]
    protected_roots = [Path(p).resolve() for p in read(run / "protected_roots.json")]
    destinations = [out] if bundle is None else [out, bundle.resolve()]
    for path in destinations:
        require(not path.exists() and not run in path.parents and not path in run.parents and path != run,
                f"Output path overlaps the run or an existing file: {path}")
        require(not any(p == path or path in p.parents or p in path.parents for p in [*frozen_paths, *protected_roots]),
                f"Output path overlaps input directories: {path}")
    if bundle is not None:
        require(out not in bundle.resolve().parents, "Put the return ZIP beside the summary directory")

    basic, paired = condition_tables(keys, spec, scores, flips)
    model_by_seed, paired_by_seed = performance_tables(keys, spec, scores)
    arm_fields = [m + "_pct" for m in METRICS]
    contrast_fields = [m + "_delta_pp" for m in METRICS]
    pair_agg = across_seeds(paired, ("direction", "corruption", "severity", "strength", "contrast"),
                            contrast_fields, True)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (
        ("condition_metrics_by_seed.csv", basic),
        ("paired_condition_by_seed.csv", paired),
        ("condition_metrics_across_seeds.csv", across_seeds(basic, ("direction", "corruption", "severity", "strength", "arm"), arm_fields, False)),
        ("paired_condition_across_seeds.csv", pair_agg),
        ("performance_by_seed.csv", model_by_seed),
        ("paired_performance_by_seed.csv", paired_by_seed),
        ("performance_across_seeds.csv", across_seeds(model_by_seed, ("direction", "group", "arm"), arm_fields, False)),
        ("paired_performance_across_seeds.csv", across_seeds(paired_by_seed, ("direction", "group", "contrast"), contrast_fields, True)),
    ):
        csv_write(out, name, data)

    (out / "FOCUS_RESULTS.md").write_text(focus_markdown(pair_agg), encoding="utf-8")
    # Remove sample IDs and absolute paths. Precise per-sample parity remains on the server.
    sanitized_parity = [{k:v for k,v in row.items() if not k.endswith("_sample")} for row in parity.values()]
    json_write(out, "validation.json", {"adaptive": sanitized_parity, "state": state, "file_freeze": freeze,
                                        "source_status": read(run / "status.json"),
                                        "environment": read(run / "environment.json"),
                                        "run_config": read(run / "run_config.json")})
    json_write(out, "frozen_file_hashes.json", [
        {"file": public_frozen_path(path), "sha256_before": h, "sha256_after": h}
        for path, h in sorted(read(run / "frozen_files_before.json").items())
    ])
    if bundle is not None:
        bundle.parent.mkdir(parents=True, exist_ok=True)
        members = sorted(out.iterdir())
        with ZipFile(bundle, "x", compression=ZIP_DEFLATED) as z:
            for path in members:
                z.write(path, path.name)
        with ZipFile(bundle) as z:
            require(z.testzip() is None and z.namelist() == [p.name for p in members], "Invalid return ZIP")
    print(f"Summaries written: {out}" + (f"\nReturn ZIP: {bundle}" if bundle else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--bundle", type=Path, help="New aggregate-only server return ZIP")
    a = p.parse_args()
    summarize(a.run_dir, a.output_dir, a.bundle)


if __name__ == "__main__":
    main()

