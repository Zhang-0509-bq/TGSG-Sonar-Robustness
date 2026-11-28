"""Read-only validation against official MD5 and formal training SHA256."""
import argparse
import hashlib
from pathlib import Path
from _common import ROOT, DATASETS, json_print

def verify(directory):
    paths = {k:Path(directory)/v[0] for k,v in DATASETS.items()}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError("Missing dataset file: "+path.name)
    result = {}
    for key,path in paths.items():
        md5, sha = hashlib.md5(), hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda:stream.read(1024*1024), b""):
                md5.update(block); sha.update(block)
        if (md5.hexdigest(), sha.hexdigest()) != DATASETS[key][1:]:
            raise ValueError("Official MD5/formal SHA256 mismatch: "+path.name)
        result[key] = {"file":path.name, "md5":md5.hexdigest(), "sha256":sha.hexdigest()}
    import h5py
    import numpy as np
    from phase2.data import source_data, CLASSES
    for key,direction,counts in [("WT","wt-to-tt",(1034,236,222)),("TT","tt-to-wt",(728,184,404))]:
        train,y,val,vy,manifest = source_data(directory,direction)
        reference = __import__("json").loads((ROOT/"configs/splits"/(direction+".json")).read_text(encoding="utf-8"))
        for split in ["train","val"]:
            if manifest[split] != reference[split]:
                raise ValueError("Formal split indices differ: "+direction+"/"+split)
        if set((r["split"],r["index"]) for r in manifest["train"]) & set((r["split"],r["index"]) for r in manifest["val"]):
            raise ValueError("Training/validation overlap")
        with h5py.File(paths[key],"r") as f:
            names=[v.decode() if isinstance(v,bytes) else str(v) for v in f["class_names"][()]]
            labels=np.asarray(f["y_test"]); x=f["x_test"]
            if len(names)!=len(set(names)) or labels.ndim!=1 or not np.issubdtype(labels.dtype,np.integer):
                raise ValueError("Invalid classes or test labels")
            if np.any(labels<0) or np.any(labels>=len(names)):
                raise ValueError("Invalid test class indices")
            selected=np.flatnonzero(np.isin(labels,[names.index(c) for c in CLASSES]))
            if x.shape!=(len(labels),96,96,1) or x.dtype!=np.float32:
                raise ValueError("Test shape/dtype mismatch")
            images=np.asarray(x[selected])
            if not np.isfinite(images).all() or images.min()<0 or images.max()>1:
                raise ValueError("Invalid test pixels")
            if set(names[int(labels[i])] for i in selected)!=set(CLASSES):
                raise ValueError("Missing test classes")
        if (len(train),len(val),len(selected))!=counts:
            raise ValueError("Five-class sample counts differ")
        result[key]["five_class_counts"] = list(counts)
        result[key]["classes"] = CLASSES
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=ROOT/"data")
    a=p.parse_args()
    try: json_print({"status":"PASS","datasets":verify(a.data_dir)})
    except (FileNotFoundError,ValueError) as e:p.exit(2,str(e)+"\n")

if __name__=="__main__":main()
