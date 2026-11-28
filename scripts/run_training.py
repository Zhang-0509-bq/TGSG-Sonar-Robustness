"""Plan a formal run; training requires the explicit --execute switch."""
import argparse
from pathlib import Path
from _common import ROOT, DIRECTIONS, MODELS, SEEDS, configuration, output_path, json_print

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path)
    p.add_argument("--data-dir",type=Path,default=ROOT/"data")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--direction",choices=DIRECTIONS,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,default=11)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args(argv);c=configuration("training",a.config)
    out=output_path(a.output_dir)
    if not a.execute:
        json_print({"action":"PLAN ONLY","model":a.model,"direction":a.direction,"seed":a.seed,"protocol":c})
        return
    from verify_dataset import verify
    try:verify(a.data_dir)
    except (FileNotFoundError,ValueError) as e:p.exit(2,"Dataset verification failed: "+str(e)+"\n")
    try:from phase3.train import train
    except ImportError as e:p.exit(2,"Missing runtime dependency: "+e.name+"\n")
    train(argparse.Namespace(seed=a.seed,data_dir=a.data_dir,output_dir=out,direction=a.direction,
        model=a.model,device=a.device,threads=4,epochs=c["epochs"]))

if __name__=="__main__":main()
