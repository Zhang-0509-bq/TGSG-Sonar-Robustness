"""Plan checkpoint evaluation; inference requires explicit --execute."""
import argparse
import json
from pathlib import Path
from _common import ROOT, DATASETS, DIRECTIONS, MODELS, SEEDS, configuration, output_path, json_print

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path)
    p.add_argument("--data-dir",type=Path,default=ROOT/"data")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--direction",choices=DIRECTIONS,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--seed",choices=SEEDS,type=int,default=11)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args();c=configuration("evaluation",a.config);out=output_path(a.output_dir)
    if not a.execute:
        json_print({"action":"PLAN ONLY","model":a.model,"direction":a.direction,"seed":a.seed,"protocol":c})
        return
    if not a.checkpoint.is_file():p.exit(2,"Missing checkpoint: "+a.checkpoint.name+"\n")
    sidecar=a.checkpoint.with_name("config.json")
    if not sidecar.is_file():p.exit(2,"Missing original config.json sidecar\n")
    saved=json.loads(sidecar.read_bytes())
    if (saved["model"],saved["seed"],saved["direction"])!=(a.model,a.seed,a.direction):
        p.exit(2,"Requested model/seed/direction differs from checkpoint config\n")
    from verify_dataset import verify
    try:verify(a.data_dir)
    except (FileNotFoundError,ValueError) as e:p.exit(2,"Dataset verification failed: "+str(e)+"\n")
    try:from phase3.evaluate import evaluate
    except ImportError as e:p.exit(2,"Missing runtime dependency: "+e.name+"\n")
    evaluate(argparse.Namespace(watertank=a.data_dir/DATASETS["WT"][0],turntable=a.data_dir/DATASETS["TT"][0],
        checkpoint=a.checkpoint,output_dir=out,direction=a.direction,device=a.device,threads=4))

if __name__=="__main__":main()
