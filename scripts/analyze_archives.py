"""Recompute Phase 4H-3A tables from the two formal ZIPs. Standard library only.

Usage: python -B scripts/analyze_archives.py --phase3d ZIP --phase3e ZIP --output NEW_DIRECTORY
The script reads ZIP members in memory and does not import any model code.
"""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import isclose, isfinite, log, sqrt
from pathlib import Path
from statistics import mean, median, stdev
from zipfile import ZipFile

DIRECTIONS = ("wt-to-tt", "tt-to-wt")
SEEDS = (11, 22, 33)
MODELS = ("B3", "B4", "B5", "B6", "B7", "M1")
BANDS = ("LL", "LH", "HL", "HH")
CLASSES = ("bottle", "can", "propeller", "tire", "valve")
CLEAN = ("clean", 0)
SCOPE = {"all3": SEEDS, "without11": (22, 33)}
EVERY_SCOPE = {**{f"seed{s}": (s,) for s in SEEDS}, **SCOPE}
PAIRS = [("M1", b) for b in MODELS[:-1]] + [
    ("B5", "B3"), ("B5", "B4"), ("B6", "B5"), ("B7", "B5")
]
EPS = 1e-9
PHASE3D = "PHASE3D_MULTISEED_REVIEW.zip"
PHASE3E = "PHASE3E_FINAL_REVIEW.zip"
ARCHIVE_HASHES = {
    PHASE3D: "2aa5bd99fd3e5a3819321d11911b54fe7c91d5315ba5cbce01c433a306d79604",
    PHASE3E: "063ef371f690b67d88760c6600b65c6ec393f4e04b2a2315e1d821548a2eabee",
}
FINAL = "phase3e_outputs/paper_with_latency/"
GATE = "phase3e_outputs/gates/"
LATENCY = "phase3e_outputs/latency/"


def digest(data):
    return sha256(data).hexdigest()


def close(actual, expected):
    assert isclose(actual, float(expected), rel_tol=0, abs_tol=EPS), (actual, expected)


def sign(value):
    return int(value > EPS) - int(value < -EPS)


def sign_counts(values, field):
    count = Counter(map(sign, values))
    return {field + "_positive": count[1], field + "_tie": count[0], field + "_negative": count[-1]}


def moments(values, field):
    return {field + "_mean": mean(values), field + "_sample_sd": stdev(values) if len(values) > 1 else ""}


def write_table(out, name, rows):
    with (out / name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Archive:
    def __init__(self, archive, ledger):
        self.archive = archive
        self.name = Path(archive.filename).name
        self.ledger = ledger

    def read(self, member):
        data = self.archive.read(member)
        self.ledger[self.name, member] = digest(data)
        return data

    def json(self, member):
        return json.loads(self.read(member))

    def csv(self, member):
        return list(csv.DictReader(io.StringIO(self.read(member).decode("utf-8-sig"), newline="")))


@dataclass
class Run:
    clean: float
    target: float
    scores: dict
    checkpoint: str
    realization: dict
    manifest: dict
    flips: dict

    @property
    def mc(self):
        return mean(self.scores.values())

    @property
    def wc(self):
        return min(self.scores.values())

    def values(self):
        return dict(source_clean_pct=self.clean,
                    mc_pct=self.mc, wc_pct=self.wc, target_clean_pct=self.target,
                    d_mc_pp=self.clean-self.mc, d_wc_pp=self.clean-self.wc)


def record_index(records, field):
    result = {record[field]: record for record in records}
    assert len(result) == len(records)
    return result


def read_predictions(archive, prefix, manifests, metrics, expected_real):
    by_score = defaultdict(dict)
    for line in archive.read(prefix + "predictions.jsonl").splitlines():
        p = json.loads(line)
        sample = p["sample_id"]
        role = p["role"]
        condition = (role, p["corruption"], p["severity"])
        original = manifests[role][sample]
        assert p["true_class"] == original["class_name"]
        assert p["original_raw_float32_sha256"] == original["original_raw_float32_sha256"]
        assert p["raw_float32_sha256"] == expected_real[(sample, *condition[1:])]
        logits = p["logits"]
        assert len(logits) == 5 and all(map(isfinite, logits))
        actual = CLASSES.index(p["true_class"])
        guess = max(range(5), key=logits.__getitem__)
        assert sample not in by_score[condition]
        by_score[condition][sample] = (actual, guess)

    assert set(by_score) == set(metrics)
    assert sum(map(len, by_score.values())) == len(expected_real)
    for key, predictions in by_score.items():
        metric = metrics[key]
        assert set(predictions) == set(manifests[key[0]]) and len(predictions) == metric["n"]
        cm = [[0] * 5 for _ in CLASSES]
        for true, pred in predictions.values():
            cm[true][pred] += 1
        assert cm == metric["confusion_matrix"]
        close(sum(cm[i][i] for i in range(5)) / metric["n"], metric["accuracy"])
        parts = []
        for i in range(5):
            denom = sum(cm[i]) + sum(row[i] for row in cm)
            parts.append(2*cm[i][i]/denom if denom else 0)
        close(mean(parts), metric["macro_f1"])

    clean = by_score[("source", *CLEAN)]
    n = len(clean)
    n_ok = sum(t == p for t, p in clean.values())
    flips = {}
    for (role, family, level), outcomes in by_score.items():
        if role != "source" or family == "clean":
            continue
        losses = gains = 0
        for sample, (t, pred) in outcomes.items():
            clean_true, clean_pred = clean[sample]
            assert clean_true == t
            losses += clean_pred == t and pred != t
            gains += clean_pred != t and pred == t
        close((losses-gains)/n, metrics[("source", *CLEAN)]["accuracy"]-metrics[role, family, level]["accuracy"])
        flips[family, level] = {
            "n_source": n, "n_clean_correct": n_ok, "n_clean_wrong": n-n_ok,
            "correct_to_wrong_n": losses, "wrong_to_correct_n": gains,
            "correct_to_wrong_pct_all": 100*losses/n, "wrong_to_correct_pct_all": 100*gains/n,
            "correct_to_wrong_pct_given_clean_correct": 100*losses/n_ok if n_ok else "",
            "wrong_to_correct_pct_given_clean_wrong": 100*gains/(n-n_ok) if n > n_ok else "",
        }
    return flips, sum(map(len, by_score.values()))


def load_runs(a3, a3e):
    provenance = a3e.json(FINAL + "table_provenance.json")
    recorded = record_index(provenance["evaluations"], "evaluation")
    raw_runs, domain_identity = {}, {}
    conditions = None
    rows_checked = 0
    for direction, model, seed in product(DIRECTIONS, MODELS, SEEDS):
        suffix = f"{direction}/{model}_s{seed}"
        e = "results_phase3/eval/" + suffix + "/"
        t = "results_phase3/train/" + suffix + "/"
        ref = recorded["eval/" + suffix]
        status = a3.json(e + "status.json")
        assert (status["status"], status["conditions"]) == ("SUCCESS", 17)
        p = a3.json(e + "provenance.json")
        cfg = a3.json(t + "config.json")
        a3.read(t + "split_manifest.json")
        assert (cfg["direction"], cfg["model"], cfg["seed"]) == (direction, model, seed)
        assert cfg == p["training_config"] and tuple(p["classes"]) == CLASSES
        assert p["target_corruptions"] is False and p["batch_size"] == 32
        assert p["hashes"]["checkpoint"] == ref["checkpoint"]
        assert {k:v["sha256"] for k,v in p["datasets"].items()} == ref["dataset_sha256"]
        for kind, member in (("training_config", "config.json"), ("training_manifest", "split_manifest.json")):
            assert a3.ledger[a3.name, t + member] == p["hashes"][kind] == ref[kind]

        spec = a3.json(e + "corruption_spec.json")
        assert spec["version"] == "benchmark-v2" and spec["seed"] == 1729
        assert a3.ledger[a3.name, e + "corruption_spec.json"] == p["spec_sha256"]
        expected = {(k, i):v for k, vv in spec["levels"].items() for i,v in enumerate(vv, 1)}
        assert len(expected) == 15 and len(spec["levels"]) == 5
        if conditions is None:
            conditions = expected
        assert conditions == expected
        ranges = cfg["augmentation"]["uniform_strength_ranges"]
        assert set(ranges) == set(spec["levels"])
        assert all(ranges[k][0] <= v <= ranges[k][1] for (k,i),v in expected.items())

        data = a3.json(e + "metrics.json")
        metrics = {(r["role"], r["corruption"], r["severity"]):r for r in data}
        assert len(data) == len(metrics) == 17
        assert set(metrics) == {("source", *k) for k in expected} | {("source", *CLEAN), ("target", *CLEAN)}
        assert all(metrics[("source", *key)]["strength"] == v for key,v in expected.items())
        assert a3.ledger[a3.name, e + "metrics.json"] == ref["metrics_sha256"]

        manifest = {role: record_index(a3.json(e + role + "_manifest.json"), "sample_id")
                    for role in ("source", "target")}
        raw = a3.json(e + "realizations.json")
        real = {(r["sample_id"], r["corruption"], r["severity"]):r["raw_float32_sha256"] for r in raw}
        assert len(real) == len(raw)
        pair_identity = (manifest, real)
        assert domain_identity.setdefault(direction, pair_identity) == pair_identity

        flips, n_rows = read_predictions(a3, e, manifest, metrics, real)
        rows_checked += n_rows
        run = Run(metrics[("source", *CLEAN)]["macro_f1"] * 100, metrics[("target", *CLEAN)]["macro_f1"] * 100,
                  {k:metrics[("source", *k)]["macro_f1"] * 100 for k in expected},
                  p["hashes"]["checkpoint"], real, manifest["source"], flips)
        summary = a3.json(e + "summary.json")
        close(run.mc, 100*summary["source"]["mean_corruption_macro_f1"])
        close(run.wc, 100*summary["source"]["worst_condition_macro_f1"])
        assert summary["source"]["clean"] == metrics[("source", *CLEAN)]
        assert summary["target"]["clean"] == metrics[("target", *CLEAN)]
        raw_runs[direction, model, seed] = run
    return raw_runs, conditions, rows_checked


def verify_public_tables(a3e, runs):
    columns = dict(source_clean_pct="source_clean", mc_pct="mean_corruption",
                   wc_pct="worst_corruption", target_clean_pct="target_clean")
    for row in a3e.csv(FINAL + "main_performance_table.csv"):
        d, m = row["direction"], row["model"]
        vals = [runs[d, m, s].values() for s in SEEDS]
        for field, key in columns.items():
            v = [entry[field] for entry in vals]
            close(mean(v), row[key + "_mean_pct"])
            close(stdev(v), row[key + "_sample_sd_pp"])
    for row in a3e.csv(FINAL + "paired_seed_differences.csv"):
        d, m, s = row["direction"], row["comparison"].split()[-1], int(row["seed"])
        for field, key in columns.items():
            close(runs[d, "M1", s].values()[field] - runs[d, m, s].values()[field], row[key + "_delta_pp"])
    for row in a3e.csv(FINAL + "corruption_conditions.csv"):
        d,m = row["direction"], row["model"]
        c = (row["corruption"], int(row["severity"]))
        v = [runs[d,m,s].scores[c] for s in SEEDS]
        close(mean(v), row["macro_f1_mean_pct"])
        close(stdev(v), row["macro_f1_sample_sd_pp"])
    times = defaultdict(dict)
    for row in a3e.csv(LATENCY + "latency_results.csv"):
        d,m,s = row["direction"], row["model"], int(row["seed"])
        key = (d,m,int(row["batch_size"]),row["path"])
        repeat = int(row["repeat"])
        assert s == 11 and row["checkpoint_sha256"] == runs[d,m,s].checkpoint
        assert repeat not in times[key]
        times[key][repeat] = float(row["ms_per_batch"])
    a3e.read(LATENCY + "latency_summary.json")
    for row in a3e.csv(FINAL + "efficiency_table.csv"):
        d,m,b = row["direction"], row["model"], int(row["batch_size"])
        for path in ("forward","end_to_end"):
            v = list(times[d,m,b,path].values())
            assert len(v) == 100
            close(median(v), row[path + "_median_ms_per_batch"])
    assert len(times) == 48
    return {key:median(v.values()) for key,v in times.items()}


def compute_gaps(runs, conditions, out):
    by_seed, summary, dk, decomposition = [], [], [], []
    for (d,m,s), run in runs.items():
        worst = ";".join(f"{k}/L{i}" for (k,i),v in run.scores.items() if sign(v-run.wc)==0)
        by_seed.append(dict(direction=d, model=m, seed=s, **run.values(), wc_conditions=worst))
        for (k,i),strength in conditions.items():
            f = run.scores[k,i]
            dk.append(dict(direction=d, model=m, seed=s, corruption=k, severity=i, strength=strength,
                           source_clean_pct=run.clean, corrupted_f1_pct=f, d_k_pp=run.clean-f,
                           **run.flips[k,i]))
    for d,m,(scope,seeds) in product(DIRECTIONS,MODELS,SCOPE.items()):
        v = [runs[d,m,s].values() for s in seeds]
        row = dict(direction=d, model=m, scope=scope, n_seeds=len(seeds))
        for field in v[0]:
            row.update(moments([r[field] for r in v], field))
        summary.append(row)
    for d,(m,b),(scope,seeds) in product(DIRECTIONS,PAIRS,EVERY_SCOPE.items()):
        for metric in ("mc","wc"):
            val = [(runs[d,m,s].values(),runs[d,b,s].values()) for s in seeds]
            clean = [a["source_clean_pct"]-b0["source_clean_pct"] for a,b0 in val]
            corrupt = [a[metric+"_pct"]-b0[metric+"_pct"] for a,b0 in val]
            improve = [b0[f"d_{metric}_pp"]-a[f"d_{metric}_pp"] for a,b0 in val]
            for v,c,delta in zip(improve,clean,corrupt):
                close(v,delta-c)
            row = dict(direction=d, model=m, comparator=b, scope=scope, n_seeds=len(seeds), metric=metric,
                       absolute_corruption_difference_pp=mean(corrupt), clean_difference_pp=mean(clean),
                       contribution_from_clean_pp=-mean(clean), gap_reduction_pp=mean(improve),
                       gap_reduction_sample_sd_pp=stdev(improve) if len(seeds)>1 else "")
            row.update(sign_counts(improve,"gap_reduction_seeds"))
            decomposition.append(row)
    write_table(out,"clean_to_corruption_gap_by_seed.csv",by_seed)
    write_table(out,"clean_to_corruption_gap_summary.csv",summary)
    write_table(out,"condition_gap_by_seed.csv",dk)
    write_table(out,"paired_gap_decomposition.csv",decomposition)


def condition_rows(runs, conditions, out):
    comparisons, families = [], []
    levels_by_family = {"all_conditions": tuple(conditions)}
    for c in conditions:
        levels_by_family.setdefault(c[0], [])
        levels_by_family[c[0]].append(c)

    for d,b,(scope,seeds),k in product(DIRECTIONS, MODELS[:-1], EVERY_SCOPE.items(), conditions):
        a = [runs[d,"M1",s] for s in seeds]
        bb = [runs[d,b,s] for s in seeds]
        af, bf = [r.scores[k] for r in a], [r.scores[k] for r in bb]
        absolute = [x-y for x,y in zip(af,bf)]
        clean = [x.clean-y.clean for x,y in zip(a,bb)]
        retention = [x-y for x,y in zip(absolute,clean)]
        aa, rr = sign(mean(absolute)), sign(mean(retention))
        comparisons.append(dict(direction=d, comparator=b, scope=scope, n_seeds=len(seeds),
                                corruption=k[0], severity=k[1], strength=conditions[k],
                                m1_f1_pct=mean(af), comparator_f1_pct=mean(bf),
                                absolute_delta_pp=mean(absolute), clean_delta_pp=mean(clean),
                                m1_gap_pp=mean([r.clean-r.scores[k] for r in a]),
                                comparator_gap_pp=mean([r.clean-r.scores[k] for r in bb]),
                                retention_delta_pp=mean(retention), absolute_sign=aa, retention_sign=rr,
                                strict_ranking_reversal=aa*rr==-1,
                                **sign_counts(absolute,"absolute_seeds"), **sign_counts(retention,"retention_seeds")))
    ix = {(r["direction"],r["comparator"],r["scope"],r["corruption"],r["severity"]):r for r in comparisons}
    for d,m,(scope,seeds),(family,levels) in product(DIRECTIONS, MODELS, EVERY_SCOPE.items(), levels_by_family.items()):
        v = [runs[d,m,s] for s in seeds]
        gaps = [mean(r.clean-r.scores[k] for r in v) for k in levels]
        scores = [mean(r.scores[k] for r in v) for k in levels]
        row = dict(direction=d,model=m,comparator="clean",scope=scope,n_seeds=len(seeds),family=family,
                   n_conditions=len(levels),model_f1_pct=mean(scores),reference_f1_pct=mean(r.clean for r in v),
                   model_gap_pp=mean(gaps),reference_gap_pp=0,absolute_delta_pp=-mean(gaps),
                   retention_delta_pp="",**sign_counts([-g for g in gaps],"conditions_absolute"),
                   **dict.fromkeys(sign_counts([], "conditions_retention"),""))
        families.append(row)
    for d,b,(scope,seeds),(family,levels) in product(DIRECTIONS, MODELS[:-1], EVERY_SCOPE.items(), levels_by_family.items()):
        v = [ix[(d,b,scope,*k)] for k in levels]
        a = [r["absolute_delta_pp"] for r in v]
        g = [r["retention_delta_pp"] for r in v]
        families.append(dict(direction=d,model="M1",comparator=b,scope=scope,n_seeds=len(seeds),family=family,
                             n_conditions=len(levels),model_f1_pct=mean(r["m1_f1_pct"] for r in v),
                             reference_f1_pct=mean(r["comparator_f1_pct"] for r in v),
                             model_gap_pp=mean(r["m1_gap_pp"] for r in v),reference_gap_pp=mean(r["comparator_gap_pp"] for r in v),
                             absolute_delta_pp=mean(a),retention_delta_pp=mean(g),
                             **sign_counts(a,"conditions_absolute"), **sign_counts(g,"conditions_retention")))
    write_table(out,"paired_condition_analysis.csv",comparisons)
    write_table(out,"corruption_family_summary.csv",families)


def gate_rows(a3e, runs, conditions, out):
    samples = defaultdict(dict)
    strengths = {CLEAN: 0, **conditions}
    for row in a3e.csv(GATE + "gate_responses.csv"):
        d,s,c,i = row["direction"],int(row["seed"]),row["corruption"],int(row["severity"])
        r = runs[d,"M1",s]
        sid = row["sample_id"]
        original = r.manifest[sid]
        assert row["class_name"] == original["class_name"] and row["split"] == original["split"]
        assert int(row["index"]) == original["index"]
        assert row["checkpoint_sha256"] == r.checkpoint
        assert row["original_raw_float32_sha256"] == original["original_raw_float32_sha256"]
        assert row["raw_float32_sha256"] == r.realization[sid,c,i]
        assert float(row["strength"]) == strengths[c,i] and sid not in samples[d,s,c,i]
        values = tuple(float(row[b]) for b in BANDS)
        assert all(0 < x < 2 for x in values)
        samples[d,s,c,i][sid] = values
    assert set(samples) == {(d,s,*k) for d,s,k in product(DIRECTIONS,SEEDS,strengths)}
    summary = a3e.csv(GATE + "gate_summary.csv")
    assert len(summary) == 384
    for row in summary:
        d,s,c,i,b = row["direction"],int(row["seed"]),row["corruption"],int(row["severity"]),row["subband"]
        v = [g[BANDS.index(b)] for g in samples[d,s,c,i].values()]
        assert len(v) == int(row["n_samples"])
        close(mean(v),row["mean_gate"])
        close(stdev(v),row["sample_sd_gate"])

    rows = []
    for d,s in product(DIRECTIONS,SEEDS):
        r = runs[d,"M1",s]
        g0 = samples[(d,s,*CLEAN)]
        assert set(g0) == set(r.manifest)
        group = []
        for k,strength in conditions.items():
            gk = samples[(d,s,*k)]
            assert set(gk) == set(g0)
            raw_delta = [tuple(y-x for x,y in zip(g0[sid],gk[sid])) for sid in g0]
            log_delta = [tuple(log(y)-log(x) for x,y in zip(g0[sid],gk[sid])) for sid in g0]
            common = list(map(mean,log_delta))
            centered = [tuple(z-u for z in v) for v,u in zip(log_delta,common)]
            ll_detail = [v[0]-mean(v[1:]) for v in log_delta]
            pos = sum(all(x>EPS for x in v) for v in raw_delta)
            neg = sum(all(x<-EPS for x in v) for v in raw_delta)
            x = dict(direction=d,seed=s,corruption=k[0],severity=k[1],strength=strength,n_source=len(g0),
                     abs_mean_log_common_shift=abs(mean(common)),mean_log_common_shift=mean(common),
                     mean_abs_log_common_shift=mean(map(abs,common)),
                     mean_relative_log_rms=mean(sqrt(mean(z*z for z in v)) for v in centered),
                     mean_ll_vs_geomean_detail_log_delta=mean(ll_detail),
                     all_four_up_pct=100*pos/len(g0),all_four_down_pct=100*neg/len(g0),
                     mixed_or_zero_pct=100*(len(g0)-pos-neg)/len(g0),
                     m1_f1_pct=r.scores[k],m1_corruption_minus_clean_pp=r.scores[k]-r.clean,
                     **{f"m1_minus_{b.lower()}_pp":r.scores[k]-runs[d,b,s].scores[k] for b in MODELS[:-1]})
            for j,b in enumerate(BANDS):
                x.update({f"{b}_clean_mean":mean(z[j] for z in g0.values()),
                          f"{b}_corrupt_mean":mean(z[j] for z in gk.values()),
                          f"{b}_mean_paired_raw_delta":mean(z[j] for z in raw_delta),
                          f"{b}_mean_centered_log_delta":mean(z[j] for z in centered)})
            group.append(x)
        ordered = sorted(x["mean_relative_log_rms"] for x in group)
        for x in group:
            effect = x["mean_relative_log_rms"]
            extreme = "lower4" if effect <= ordered[3] else "upper4" if effect >= ordered[-4] else "middle7"
            rows.append(dict(**x,relative_response_group=extreme))
    write_table(out,"gate_condition_response_summary.csv",rows)
    return sum(map(len,samples.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3d", required=True, type=Path, help="Official Phase 3D archive")
    parser.add_argument("--phase3e", required=True, type=Path, help="Official Phase 3E archive")
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    args = parser.parse_args()
    out = args.output.resolve()
    for path, name in ((args.phase3d, PHASE3D), (args.phase3e, PHASE3E)):
        if digest(path.read_bytes()) != ARCHIVE_HASHES[name]:
            parser.error(f"Unexpected archive SHA256 for {name}: {path.name}")
    ledger = {}
    with ZipFile(args.phase3d) as f3, ZipFile(args.phase3e) as f3e:
        a3, a3e = Archive(f3,ledger), Archive(f3e,ledger)
        runs, conditions, n_predictions = load_runs(a3,a3e)
        times = verify_public_tables(a3e,runs)
        assert len(runs) == 36 and n_predictions == 191556
        out.mkdir(parents=True, exist_ok=False)
        compute_gaps(runs,conditions,out)
        condition_rows(runs,conditions,out)
        ng = gate_rows(a3e,runs,conditions,out)
        assert ng == 30048
    write_table(out,"verified_archive_members.csv",[
        {"archive":a,"member":p,"sha256":h} for (a,p),h in sorted(ledger.items())
    ])
    print(f"Verified {n_predictions} archived predictions, {len(runs)*17} confusion matrices, "
          f"{ng} gate records, {len(times)} latency medians, {len(ledger)} member hashes.")
    for d in DIRECTIONS:
        print(d, "batch32 E2E ms/batch:", {m:times[d,m,32,"end_to_end"] for m in MODELS})


if __name__ == "__main__":
    main()

