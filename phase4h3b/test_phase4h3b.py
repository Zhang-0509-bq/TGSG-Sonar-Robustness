"""Synthetic, no-training tests for 4H-3B and the return bundle."""

import ast
from argparse import Namespace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from . import evidence, summarize

try:
    import h5py
    import numpy as np
    import torch
except ImportError:
    torch = None

if torch is not None:
    from phase3.evaluate import conditions
    from phase3.inputs import Preprocessor, fit_statistics, raw_hash, with_identity
    from phase3.legacy import benchmark
    from phase3.nets import Classifier
    from phase3.runtime import BATCH_SIZE, predict as official_predict
    from . import intervention, runner


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class ContractTests(unittest.TestCase):
    def test_python39_source_syntax(self):
        for p in Path(__file__).parent.glob("*.py"):
            ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p), feature_version=(3, 9))

    def test_return_summary_and_package_with_negative_and_zero_deltas(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            run = home / "run"
            spec = [["clean", 0, 0.0]] + [[k, l, float(l)] for k in
                    ("speckle_like", "contrast", "blur", "gain", "gaussian") for l in (1, 2, 3)]
            keys = [(d, s) for d in evidence.DIRECTIONS for s in evidence.SEEDS]
            config = dict(protocol_id=summarize.PROTOCOL_ID, mode="full", batch_size=32, target_interventions=False,
                          archive_sha256=dict(zip(("phase3d", "phase3e"), evidence.ARCHIVE_DIGESTS)),
                          run_keys=[f"{d}/M1_s{s}" for d, s in keys], source_conditions=spec)
            write_json(run/"run_config.json", config)
            write_json(run/"status.json", {"status":"SUCCESS","mode":"full","metrics_rows":276,"paired_correctness_rows":270})
            # A report can be a new sibling of an input file; it cannot overlap a protected tree.
            original = home / "archive.zip"
            before = {str(original): "a"*64}
            for stage in ("before", "after"):
                write_json(run/f"frozen_files_{stage}.json", before)
            write_json(run/"protected_roots.json", [str(home/"historical")])
            write_json(run/"frozen_verification.json", dict(unchanged=True, changed_paths=[], files_before=1, files_after=1))
            write_json(run/"adaptive_stage.json", dict(status="PASS",runs=6,conditions=96))
            write_json(run/"environment.json", {"fixture": True})
            metrics, flips, checks = [], [], []
            for d, s in keys:
                state = dict(model_and_buffers_sha256="b"*64, normalization_sha256="c"*64)
                write_json(run/"internal"/d/f"M1_s{s}"/"state_checks.json", dict(
                    run=f"{d}/M1_s{s}", arms={a:dict(before=state,after=state) for a in ("A","B","C")},
                    controls=dict(clean_c_matches_a=True,clean_b_unit_gate=True,focus_a_replay_matches=True)))
                n = 222 if d == "wt-to-tt" else 404
                for k, l, t in spec:
                    tag = dict(direction=d,seed=s,corruption=k,severity=l,strength=t,n=n)
                    hits = {"A":n//2+l, "B":n//2+1, "C":n//2+l+({11:0,22:1,33:-1}[s])}
                    for arm in (("A",) if l == 0 else ("A","B","C")):
                        val = hits[arm]/n
                        metrics.append(dict(**tag,arm=arm,accuracy=val,macro_f1=val))
                    checks.append(dict(**tag,arm="A",passed=True,all_realization_hashes_equal=True,
                                       logits_within_tolerance=True,max_bound_ratio=0,max_abs_gate_error=0,
                                       changed_argmax_count=0,confusion_equal=True,sample_count_equal=True,
                                       accuracy_abs_error=0,macro_f1_abs_error=0,max_abs_logit_sample="fixture/private"))
                    if l:
                        for a,b in summarize.PAIRS:
                            diff = hits[a]-hits[b]
                            flips.append(dict(**tag,contrast=f"{a}-{b}",right_wrong_to_left_correct=max(diff,0),
                                              right_correct_to_left_wrong=max(-diff,0)))
            write_json(run/"metrics.json",metrics)
            write_json(run/"paired_correctness.json",flips)
            (run/"adaptive_parity.jsonl").write_text("\n".join(json.dumps(x) for x in checks),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"overlaps input"):
                summarize.summarize(run, home/"historical"/"summary")
            report = home/"summary"
            archive = home/"return.zip"
            summarize.summarize(run, report, archive)
            with (report/"paired_condition_across_seeds.csv").open(encoding="utf-8-sig",newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),180)
            row = next(r for r in rows if r["direction"]=="wt-to-tt" and r["corruption"]=="speckle_like"
                       and r["severity"]=="3" and r["contrast"]=="A-C" and r["scope"]=="all3")
            self.assertEqual([row[f"macro_f1_delta_pp_{x}"] for x in ("positive","tie","negative")],["1","1","1"])
            self.assertAlmostEqual(float(row["macro_f1_delta_pp_mean"]),0)
            self.assertIn("**not met**",(report/"FOCUS_RESULTS.md").read_text(encoding="utf-8"))
            with ZipFile(archive) as z:
                self.assertEqual(len(z.namelist()),11)
                self.assertNotIn(b"fixture/private",z.read("validation.json"))
                self.assertTrue(all(x.endswith((".csv",".json",".md")) for x in z.namelist()))
            (run/"adaptive_stage.json").write_text("{}",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Adaptive stage"):
                summarize.summarize(run, home/"rejected")
            self.assertFalse((home/"rejected").exists())


@unittest.skipIf(torch is None, "Local Torch/HDF5 dependencies unavailable")
class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        torch.use_deterministic_algorithms(True)

    def test_clean_cache_is_keyed_and_read_only(self):
        values = np.array([[.5,.6,.7,.8],[1.1,1.2,1.3,1.4]],dtype=np.float32)
        cached = intervention.CleanGates.capture(("WT",22,"weights","hdf5"), ("image-1","image-2"), values)
        select = cached.select(cached.identity, ("image-2","image-1"))
        np.testing.assert_array_equal(select, values[::-1])
        self.assertFalse(cached.values["image-1"].flags.writeable)
        with self.assertRaisesRegex(ValueError,"different checkpoint"):
            cached.select(("WT",33,"weights","hdf5"), ("image-1",))
        with self.assertRaisesRegex(ValueError,"Missing clean gate"):
            cached.select(cached.identity, ("image-3",))
        with self.assertRaisesRegex(ValueError,"Duplicate sample"):
            cached.select(cached.identity, ("image-1","image-1"))

    def test_forward_restores_patch_and_checks_only_broadcast_gate(self):
        model = Classifier("M1").requires_grad_(False).eval()
        with torch.no_grad():
            model.gate[-1].bias.copy_(torch.tensor([.11,-.12,.13,-.14]))
            source = (torch.randn(3,4,51,51),torch.randn(3,16))
            reference, observed = intervention.controlled_forward(model, source)
            torch.testing.assert_close(reference, model(*source), rtol=0, atol=0)
            torch.testing.assert_close(observed, model.gates(*source), rtol=0, atol=0)
            self.assertFalse(torch.equal(observed, torch.ones_like(observed)))
            actual,_ = intervention.controlled_forward(model, source, torch.ones(3,4))
            torch.testing.assert_close(actual,model.backbone(source[0]),rtol=0,atol=0)
            with self.assertRaisesRegex(ValueError,"Wrong final gate"):
                intervention.controlled_forward(model, source, torch.ones(3,5))
            self.assertNotIn("gates", vars(model))
            self.assertEqual(len(model.backbone._forward_pre_hooks),0)

    def synthetic_reference(self, base):
        key = runner.SMOKE_KEY
        fixture = base/"source.hdf5"
        rng = np.random.default_rng(190)
        pixels = rng.random((35,96,96,1),dtype=np.float32)
        with h5py.File(fixture,"w") as f:
            f["x_test"] = pixels
            f["y_test"] = np.arange(len(pixels))%5
            f["class_names"] = np.array(evidence.CLASSES,dtype="S")
        images,labels,ids,digest = benchmark.load_test(fixture)
        manifest = with_identity(ids,images,digest)
        norm, descriptor = fit_statistics(images,"M1")
        prepare = Preprocessor("M1",norm,descriptor)
        root = base/"official_fixture"
        train_path = root/"train"/key.suffix
        ev = root/"eval"/key.suffix
        config = dict(phase=3,model="M1",direction=key.direction,seed=key.seed,classes=list(evidence.CLASSES),
                      normalization=norm,descriptor_statistics=descriptor)
        write_json(train_path/"config.json",config)
        split = dict(sha256=digest,classes=list(evidence.CLASSES))
        write_json(train_path/"split_manifest.json",split)
        model = Classifier("M1").requires_grad_(False).eval()
        with torch.no_grad():
            model.gate[-1].weight.normal_(0,.03)
            model.gate[-1].bias.copy_(torch.tensor([.10,-.12,.15,-.20]))
        ck = train_path/"best.pt"
        torch.save(dict(model=model.state_dict(),config=config,source_sha256=digest,
                        split_manifest_sha256=evidence.file_sha256(train_path/"split_manifest.json")),ck)
        fingerprints = dict(checkpoint=evidence.file_sha256(ck),
                            training_config=evidence.file_sha256(train_path/"config.json"),
                            training_manifest=evidence.file_sha256(train_path/"split_manifest.json"))
        provenance = dict(direction=key.direction,model="M1",target_corruptions=False,
                          training_config=config,datasets={"watertank":{"sha256":digest}},hashes=fingerprints,
                          versions={"fixture":True})
        write_json(ev/"status.json",{"status":"SUCCESS","conditions":17})
        write_json(ev/"provenance.json",provenance)
        write_json(ev/"corruption_spec.json",benchmark.SPEC)
        write_json(ev/"source_manifest.json",manifest)
        conds = tuple(conditions("source"))
        metrics,realization,logits,gates = {},{},{},{}
        for kind,level,strength in conds:
            if (kind,level) not in (runner.CLEAN,evidence.FOCUS[0]):
                continue
            raw = benchmark.perturb(images,manifest,kind,strength)
            for r,image in zip(manifest,raw):
                realization[kind,level,r["sample_id"]] = raw_hash(image)
            prepared = prepare(raw)
            values = official_predict(model,prepared,"cpu",BATCH_SIZE)
            with torch.no_grad():
                direct = [model.gates(*(t[i:i+BATCH_SIZE] for t in prepared)).numpy()
                          for i in range(0,len(images),BATCH_SIZE)]
            logits[kind,level],gates[kind,level] = values,np.concatenate(direct)
            metrics[kind,level] = benchmark.metrics(values,labels)
        ref = evidence.Reference(key,benchmark.SPEC,provenance,manifest,conds,metrics,realization,logits,gates)
        return (Namespace(command="smoke",phase3d=root,checkpoints=root),
                {key:ref},{key.direction:runner.Source(images,labels,manifest,digest)},
                {p:evidence.file_sha256(p) for p in [fixture,ck,train_path/"config.json",train_path/"split_manifest.json"]})

    def test_smoke_with_real_m1_and_failure_before_intervention(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            args, refs, sources, frozen = self.synthetic_reference(home)
            out = home/"smoke"
            out.mkdir()
            counts = runner.evaluate(args,refs,torch.device("cpu"),sources=sources,out=out)
            self.assertEqual(counts,dict(checkpoint_runs=1,metrics_rows=4,paired_correctness_rows=3))
            log = [json.loads(l) for l in (out/"adaptive_parity.jsonl").read_bytes().splitlines()]
            self.assertEqual(len(log),2)
            self.assertTrue(all(r["passed"] and r["bitwise_logits_equal"] for r in log))
            results = out/"internal"/runner.SMOKE_KEY.suffix
            _, saved_b = runner.load_forward(results/"B",evidence.FOCUS[0])
            _, saved_c = runner.load_forward(results/"C",evidence.FOCUS[0])
            _, saved_a_clean = runner.load_forward(results/"A",runner.CLEAN)
            np.testing.assert_array_equal(saved_b,1)
            np.testing.assert_array_equal(saved_c,saved_a_clean)
            for p,h in frozen.items():
                self.assertEqual(evidence.file_sha256(p),h)

            # Changing A's reference logits must prevent any B/C call.
            ref = refs[runner.SMOKE_KEY]
            ref.logits[evidence.FOCUS[0]][0,0] += .5
            fail = home/"bad_parity"
            fail.mkdir()
            with patch.object(runner,"intervention_arm",side_effect=AssertionError("B/C started")):
                with self.assertRaisesRegex(ValueError,"Adaptive parity failed"):
                    runner.evaluate(args,refs,torch.device("cpu"),sources=sources,out=fail)
            self.assertFalse((fail/"adaptive_stage.json").exists())
            self.assertIn(b'"passed": false',(fail/"adaptive_parity.jsonl").read_bytes())
            self.assertFalse((fail/"metrics.json").exists())
            ref.logits[evidence.FOCUS[0]][0,0] -= .5

            # A mismatched raw-hash reference must be caught before forwarding the corrupted image.
            realization = (*evidence.FOCUS[0], ref.sample_ids[0])
            ref.realizations[realization] = "0"*64
            invalid_hash = home/"bad_realization"
            invalid_hash.mkdir()
            with patch.object(runner,"intervention_arm",side_effect=AssertionError("B/C started")):
                with self.assertRaisesRegex(ValueError,"Realization SHA256 mismatch"):
                    runner.evaluate(args,refs,torch.device("cpu"),sources=sources,out=invalid_hash)
            self.assertFalse((invalid_hash/"adaptive_stage.json").exists())

            # A damaged original config sidecar must also fail strict loading.
            cfg = args.checkpoints/"train"/runner.SMOKE_KEY.suffix/"config.json"
            cfg.write_text("{}",encoding="utf-8")
            invalid = home/"bad_checkpoint"
            invalid.mkdir()
            with self.assertRaisesRegex(ValueError,"Checkpoint/config sidecar"):
                runner.evaluate(args,refs,torch.device("cpu"),sources=sources,out=invalid)
            self.assertFalse((invalid/"adaptive_stage.json").exists())

    def test_output_guard_preserves_formal_directories(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            inputs = base/"history"
            inputs.mkdir()
            self.assertEqual(runner.guard_output(base/"new",[inputs],set()),(base/"new").resolve())
            with self.assertRaisesRegex(ValueError,"overlaps"):
                runner.guard_output(inputs/"new",[inputs],set())
            with self.assertRaisesRegex(ValueError,"exists"):
                runner.guard_output(inputs,[],set())


if __name__ == "__main__":
    unittest.main(verbosity=2)

