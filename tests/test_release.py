import ast
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT)]
import _common
import reproduce_tables as tables

class LocalTests(unittest.TestCase):
    def test_01_python39_syntax(self):
        for p in ROOT.rglob("*.py"):
            ast.parse(p.read_text(encoding="utf-8"),feature_version=(3,9))
    def test_02_source_identity(self):
        for name,digest in json.loads((ROOT/"docs/source_hashes.json").read_text()).items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest)
    def test_03_config(self):
        c=_common.configuration("training")
        self.assertEqual((c["epochs"],c["batch_size"],c["patience"]),(100,32,15))
        self.assertEqual(c["optimizer"],{"name":"AdamW","lr":.001,"weight_decay":.0001})
        self.assertEqual(sum(map(len,_common.configuration("evaluation")["levels"].values())),15)
    def test_04_dwt_shape_order_numeric(self):
        import numpy as np
        import pywt
        from phase2.data import representation
        x=np.random.default_rng(7).random((2,1,96,96),dtype=np.float32)
        a=representation(x,"dwt");self.assertEqual(a.shape,(2,4,51,51))
        for i in range(2):
            ll,(hl,lh,hh)=pywt.dwt2(x[i,0],"sym4",mode="symmetric",axes=(0,1))
            np.testing.assert_array_equal(a[i],np.stack([ll,lh,hl,hh]))
    def test_05_corruptions_reproducible(self):
        import numpy as np
        from phase1b.corruptions import corrupt
        x=np.full((96,96),.4,dtype=np.float32)
        for kind,t in [("speckle_like",.1),("gaussian",.03),("blur",.8),("contrast",.25),("gain",.15)]:
            a,_=corrupt(x,kind,t,sample_id="synthetic/test/0",bounds=(0,1))
            b,_=corrupt(x,kind,t,sample_id="synthetic/test/0",bounds=(0,1))
            np.testing.assert_array_equal(a,b)
            self.assertTrue(np.isfinite(a).all() and a.min()>=0 and a.max()<=1)
    def test_06_five_class_split(self):
        import h5py
        import numpy as np
        from phase2.data import source_data,CLASSES
        with tempfile.TemporaryDirectory() as tmp:
            for domain in ["watertank","turntable"]:
                with h5py.File(Path(tmp)/("synthetic-"+domain+"-classification.hdf5"),"w") as f:
                    names=list(reversed(CLASSES));f["class_names"]=np.array(names,dtype="S")
                    for split in ["train","val"]:
                        f["y_"+split]=np.repeat(np.arange(5),5)
                        f["x_"+split]=np.zeros((25,96,96,1),dtype=np.float32)
            a=source_data(tmp,"tt-to-wt");b=source_data(tmp,"tt-to-wt")
            self.assertEqual(a[-1],b[-1]);self.assertEqual(a[-1]["classes"],CLASSES)
            train={r["index"] for r in a[-1]["train"]};val={r["index"] for r in a[-1]["val"]}
            self.assertFalse(train&val);self.assertEqual((len(train),len(val)),(20,5))
            self.assertEqual(set(a[1]),set(range(5)))
    def test_07_missing_data(self):
        from verify_dataset import verify
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError,"Missing dataset file"):verify(Path(tmp))
    def test_08_help(self):
        for name in ["check_environment","verify_dataset","run_training","run_evaluation","reproduce_tables"]:
            p=subprocess.run([sys.executable,"-B",str(ROOT/"scripts"/(name+".py")),"--help"],capture_output=True,text=True,cwd=ROOT)
            self.assertEqual(p.returncode,0,p.stderr)
    def test_09_training_plan_no_execution(self):
        from run_training import main
        for direction in _common.DIRECTIONS:
            for model in _common.MODELS:
                for seed in _common.SEEDS:
                    with contextlib.redirect_stdout(io.StringIO()) as out:
                        main(["--direction",direction,"--model",model,"--seed",str(seed),
                              "--output-dir",str(ROOT/"runs"/"not_created")])
                    self.assertEqual(json.loads(out.getvalue())["action"],"PLAN ONLY")
        self.assertFalse((ROOT/"runs"/"not_created").exists())
    def test_10_published_aggregation(self):
        with (ROOT/"results/published_summary/per_seed_metrics.csv").open(newline="") as f:r=list(csv.DictReader(f))
        self.assertEqual(len(tables.verify(r)),12)
        with self.assertRaises(ValueError):tables.aggregate(r[:12])
    def test_11_existing_output_protected(self):
        with self.assertRaises(ValueError):_common.output_path(ROOT/"results"/"published_summary"/"new")
    def test_12_config_deviation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"config.json";p.write_text("{}")
            with self.assertRaises(ValueError):_common.configuration("training",p)

TORCH=importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
@unittest.skipUnless(TORCH,"NOT TESTED: torch/torchvision unavailable")
class TensorTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
    def test_13_import_closure(self):
        import importlib
        for name in ["phase3.train","phase3.evaluate","phase3e.paper","phase3e.gates","phase3e.latency"]:
            importlib.import_module(name)
    def test_14_six_models_five_logits(self):
        import torch
        from phase3.nets import Classifier
        for variant in _common.MODELS:
            model=Classifier(variant).eval()
            shape=(1,96,96) if variant=="B3" else (1,51,51) if variant=="B4" else (4,51,51)
            with torch.no_grad():out=model(torch.zeros((2,*shape)),torch.zeros((2,16)) if variant=="M1" else None)
            self.assertEqual(tuple(out.shape),(2,5))
    def test_15_initial_gates_and_equivalence(self):
        import torch
        from phase3.nets import Classifier
        base=Classifier("B5").eval();x=torch.randn(2,4,51,51);d=torch.randn(2,16)
        for name in ["B6","B7","M1"]:
            model=Classifier(name).eval();model.backbone.load_state_dict(base.backbone.state_dict())
            self.assertTrue(torch.equal(model.gates(x,d),torch.ones(2,4)))
            with torch.no_grad():torch.testing.assert_close(model(x,d),base(x),rtol=0,atol=0)
    def test_16_statistics_frozen(self):
        import numpy as np
        from phase3.inputs import fit_statistics,Preprocessor
        train=np.random.default_rng(1).random((4,1,96,96),dtype=np.float32)
        n,d=fit_statistics(train,"M1");snapshot=json.dumps([n,d],sort_keys=True)
        prepare=Preprocessor("M1",n,d);prepare(np.ones((2,1,96,96),dtype=np.float32))
        self.assertEqual(snapshot,json.dumps([n,d],sort_keys=True))
        self.assertEqual(len(d["mean"]),16)
    def test_17_augmentation_plan(self):
        from phase3.augmentation import epoch_plan
        records=[{"sample_id":str(i)} for i in range(20)]
        plans=[epoch_plan(records,1,s)[1] for s in _common.SEEDS]
        self.assertEqual(len(set(plans)),3)
        for s in _common.SEEDS:
            self.assertEqual(len({epoch_plan(records,1,s)[1] for _ in _common.MODELS}),1)
    def test_18_forward_backward_finite(self):
        import torch
        from phase3.nets import Classifier
        m=Classifier("M1");loss=m(torch.randn(2,4,51,51),torch.randn(2,16)).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(m.gate[-1].weight.grad.abs().sum().item(),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
    def test_19_checkpoint_strict_load(self):
        import torch
        import numpy as np
        from phase3.nets import Classifier
        from phase3.inputs import fit_statistics
        from phase3.evaluate import load_checkpoint
        from phase3.legacy import benchmark
        from phase2.data import CLASSES
        n,d=fit_statistics(np.zeros((2,1,96,96),dtype=np.float32),"M1")
        config={"phase":3,"model":"M1","direction":"wt-to-tt","seed":11,"classes":CLASSES,"normalization":n,"descriptor_statistics":d}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);benchmark.save(p/"config.json",config)
            benchmark.save(p/"split_manifest.json",{"sha256":"synthetic","classes":CLASSES})
            torch.save({"model":Classifier("M1").state_dict(),"config":config,"source_sha256":"synthetic",
                "split_manifest_sha256":benchmark.sha(p/"split_manifest.json")},p/"best.pt")
            model,prepare,_,_=load_checkpoint(p/"best.pt","wt-to-tt","synthetic")
            with torch.no_grad():self.assertEqual(tuple(model(*prepare(np.zeros((1,1,96,96),dtype=np.float32))).shape),(1,5))

if __name__=="__main__":unittest.main(verbosity=2)
