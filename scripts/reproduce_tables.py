"""Read-only verification of published per-seed records; never run a model."""
import argparse
import csv
import io
import json
import math
import statistics as st
import zipfile
from pathlib import Path
from _common import ROOT,DIRECTIONS,MODELS,SEEDS,json_print

FIELDS=("source_clean","mean_corruption","worst_corruption","target_clean")
def aggregate(records):
    if len(records)!=36 or len({(r["direction"],r["model"],int(r["seed"])) for r in records})!=36:
        raise ValueError("Expected 36 distinct per-seed runs, not seed averages")
    result=[]
    for d in DIRECTIONS:
        for m in MODELS:
            group=[r for r in records if r["direction"]==d and r["model"]==m]
            if {int(r["seed"]) for r in group}!=set(SEEDS):raise ValueError("Missing seeds")
            row={"direction":d,"model":m,"n_seeds":3}
            for key in FIELDS:
                values=[100*float(r[key]) for r in group]
                if not all(math.isfinite(v) and 0<=v<=100 for v in values):raise ValueError("Invalid score")
                row[key+"_mean_pct"]=st.mean(values);row[key+"_sample_sd_pp"]=st.stdev(values)
            result.append(row)
    return result

def archived_records(path):
    archive=zipfile.ZipFile(path) if path.is_file() else None
    def read(rel):
        if archive:
            for name in ["results_phase3/"+rel,rel]:
                if name in archive.namelist():return json.loads(archive.read(name))
            raise FileNotFoundError("Missing formal result: "+rel)
        return json.loads((path/rel).read_bytes())
    records=[]
    spec=json.loads((ROOT/"configs/evaluation/protocol.json").read_text())
    try:
        for d in DIRECTIONS:
            for m in MODELS:
                for seed in SEEDS:
                    rows=read(f"eval/{d}/{m}_s{seed}/metrics.json")
                    expected=[("source","clean",0,0.)]+[("source",kind,i,t) for kind,levels in spec["levels"].items() for i,t in enumerate(levels,1)]+[("target","clean",0,0.)]
                    if [(r["role"],r["corruption"],r["severity"],r["strength"]) for r in rows]!=expected:
                        raise ValueError("Frozen evaluation conditions differ")
                    for r in rows:
                        domain = "watertank" if d=="wt-to-tt" else "turntable"
                        if r["role"]=="target":
                            domain = "turntable" if domain=="watertank" else "watertank"
                        if r["domain"]!=domain:raise ValueError("Source/target domain mismatch")
                        cm=r["confusion_matrix"]
                        if len(cm)!=5 or any(len(x)!=5 or any(type(v)!=int or v<0 for v in x) for x in cm):
                            raise ValueError("Invalid confusion matrix")
                        count=sum(map(sum,cm))
                        if count<=0:raise ValueError("Empty condition")
                        f1=st.mean(2*cm[i][i]/den if (den:=sum(cm[i])+sum(x[i] for x in cm)) else 0 for i in range(5))
                        if count!=r["n"] or not math.isclose(f1,r["macro_f1"],rel_tol=0,abs_tol=1e-12):
                            raise ValueError("Macro-F1 differs from confusion matrix")
                    records.append(dict(direction=d,model=m,seed=seed,source_clean=rows[0]["macro_f1"],
                        mean_corruption=st.mean(r["macro_f1"] for r in rows[1:-1]),
                        worst_corruption=min(r["macro_f1"] for r in rows[1:-1]),target_clean=rows[-1]["macro_f1"]))
    finally:
        if archive:archive.close()
    return records

def verify(records):
    actual=aggregate(records)
    with (ROOT/"results/published_summary/main_performance_table.csv").open(encoding="utf-8-sig",newline="") as f:expected=list(csv.DictReader(f))
    if len(expected)!=12:raise ValueError("Expected twelve published rows")
    lookup={(r["direction"],r["model"]):r for r in expected}
    for row in actual:
        target=lookup[row["direction"],row["model"]]
        for field in FIELDS:
            for tail in ["_mean_pct","_sample_sd_pp"]:
                if abs(row[field+tail]-float(target[field+tail]))>1e-9:raise ValueError("Published summary mismatch")
    return actual

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,help="Existing results_phase3 tree or formal ZIP (read-only)")
    p.add_argument("--format",choices=["json","csv"],default="json")
    a=p.parse_args()
    try:
        if a.results and not a.results.exists():raise FileNotFoundError("Missing results input")
        if a.results:records=archived_records(a.results)
        else:
            with (ROOT/"results/published_summary/per_seed_metrics.csv").open(encoding="utf-8",newline="") as f:records=list(csv.DictReader(f))
        rows=verify(records)
        if a.format=="json":json_print({"status":"PASS","rows":rows,"scope":"Existing records only; no training reproduction"})
        else:
            import sys
            w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    except (ValueError,FileNotFoundError,KeyError) as e:p.exit(2,str(e)+"\n")

if __name__=="__main__":main()
