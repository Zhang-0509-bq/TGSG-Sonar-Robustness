"""Frozen source/target test evaluation. Load only trusted local checkpoints."""
import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import h5py
import numpy as np
import pywt
import scipy
import torch
import torchvision
from data import CLASSES, representation
from models import build_model
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'phase1b'))
from corruptions import corrupt

SPEC = {'version':'benchmark-v2', 'seed':1729, 'bounds':[0,1], 'dtype':'float32',
        'levels':{'speckle_like':[.05,.10,.20], 'contrast':[.10,.25,.40],
                  'blur':[.50,.80,1.20], 'gain':[.05,.15,.25], 'gaussian':[.01,.03,.06]}}

INPUT_SHAPES = {'gray': [1, 96, 96], 'gray51': [1, 51, 51], 'dwt': [4, 51, 51]}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576), b''): h.update(block)
    return h.hexdigest()

def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')

def load_test(path):
    digest=sha(path)
    with h5py.File(path,'r') as f:
        names=[v.decode() if isinstance(v,bytes) else str(v) for v in np.asarray(f['class_names']).reshape(-1)]
        if len(names)!=len(set(names)) or not set(CLASSES).issubset(names):
            raise ValueError('Invalid class names')
        y=np.asarray(f['y_test']); images=f['x_test']
        if y.ndim!=1 or images.shape!=(len(y),96,96,1) or images.dtype!=np.float32:
            raise ValueError('Unexpected test schema/dtype')
        if not np.issubdtype(y.dtype,np.integer) or np.any(y<0) or np.any(y>=len(names)):
            raise ValueError('Invalid labels')
        ix=np.flatnonzero(np.isin(y,[names.index(c) for c in CLASSES]))
        x=np.asarray(images[ix]).transpose(0,3,1,2)
        labels=np.array([CLASSES.index(names[int(y[i])]) for i in ix])
    if set(labels)!=set(range(5)) or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('Missing test classes or invalid pixel bounds')
    manifest=[{'sample_id':digest+'/test/'+str(i),'split':'test','index':int(i),'class_name':CLASSES[int(c)]} for i,c in zip(ix,labels)]
    return x,labels,manifest,digest

def prepare(x, kind, normalization):
    expected = INPUT_SHAPES[kind]
    if normalization['shape']!=expected: raise ValueError('Normalization shape mismatch')
    mean=np.asarray(normalization['mean'],dtype=np.float32)
    std=np.asarray(normalization['std'],dtype=np.float32)
    if mean.shape!=(expected[0],) or std.shape!=mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
        raise ValueError('Invalid checkpoint normalization')
    return (representation(x,kind)-mean[None,:,None,None])/std[None,:,None,None]

def load_model(path, direction, source_hash):
    options={'map_location':'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters: options['weights_only']=False
    ck=torch.load(path,**options)
    config=ck['config']
    if config['direction']!=direction or config['model'] not in INPUT_SHAPES or config['seed']!=11 or ck['source_sha256']!=source_hash:
        raise ValueError('Checkpoint direction/model/seed/source hash mismatch')
    # Historical checkpoints store class order in the accompanying training manifest.
    manifest_path=Path(path).with_name('split_manifest.json')
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['sha256']!=source_hash or manifest['classes']!=CLASSES or config.get('classes',CLASSES)!=CLASSES:
        raise ValueError('Training class mapping/source mismatch')
    config_path=Path(path).with_name('config.json')
    if json.loads(config_path.read_text(encoding='utf8'))!=config: raise ValueError('Checkpoint/config sidecar mismatch')
    prepare(np.zeros((1,1,96,96),dtype=np.float32),config['model'],config['normalization'])
    model=build_model(config['model']); model.load_state_dict(ck['model'],strict=True)
    model.requires_grad_(False); model.eval()
    return model,config,{'checkpoint':sha(path),'training_manifest':sha(manifest_path),'training_config':sha(config_path)}

def metrics(logits, labels):
    z=torch.as_tensor(logits,dtype=torch.float64)
    if not torch.isfinite(z).all(): raise ValueError('Nonfinite logits')
    logp=torch.log_softmax(z,dim=1); p=logp.exp().numpy()
    pred=p.argmax(1); confidence=p.max(1); correct=pred==labels
    cm=np.zeros((5,5),dtype=int); np.add.at(cm,(labels,pred),1)
    tp=np.diag(cm); denom=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*tp,denom,out=np.zeros(5),where=denom!=0)
    recall=np.divide(tp,cm.sum(1),out=np.zeros(5),where=cm.sum(1)!=0)
    bins=np.minimum((confidence*15).astype(int),14)
    ece=sum(np.mean(bins==b)*abs(correct[bins==b].mean()-confidence[bins==b].mean()) for b in range(15) if np.any(bins==b))
    return {'n':len(labels),'accuracy':float(correct.mean()),'macro_f1':float(f1.mean()),
            'per_class_recall':dict(zip(CLASSES,recall.tolist())),'confusion_matrix':cm.tolist(),
            'nll':float(-logp[np.arange(len(labels)),labels].mean()),'ece':float(ece)}

def perturb(x, manifest, kind, strength):
    if kind=='clean': return x.copy()
    return np.stack([corrupt(im[0],kind,strength,sample_id=r['sample_id'],seed=1729,bounds=(0,1))[0][None] for im,r in zip(x,manifest)])

def infer(model,x,config,device,batch):
    result=[]
    with torch.no_grad():
        for start in range(0,len(x),batch):
            inputs=prepare(x[start:start+batch],config['model'],config['normalization'])
            result.append(model(torch.from_numpy(inputs).to(device)).cpu().numpy())
    return np.concatenate(result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watertank',type=Path,required=True); p.add_argument('--turntable',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--direction',choices=['wt-to-tt','tt-to-wt'],required=True)
    p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--target-corruptions',action='store_true')
    p.add_argument('--spec',type=Path,help='Optional exact copy of the frozen benchmark-v2 spec; deviations rejected')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if min(a.batch_size,a.threads)<1: p.error('Positive batch size/threads required')
    if a.spec and json.loads(a.spec.read_text(encoding='utf8'))!=SPEC: raise ValueError('Spec mismatch: benchmark v2 is frozen')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    save(a.output_dir/'status.json',{'status':'RUNNING'})
    try:
        torch.set_num_threads(a.threads); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
        paths={'watertank':a.watertank,'turntable':a.turntable}
        source='watertank' if a.direction=='wt-to-tt' else 'turntable'; target='turntable' if source=='watertank' else 'watertank'
        datasets={key:load_test(path) for key,path in paths.items()}
        if datasets[source][3]==datasets[target][3]: raise ValueError('Source and target must be different data files')
        model,config,hashes=load_model(a.checkpoint,a.direction,datasets[source][3]); model.to(a.device)
        save(a.output_dir/'corruption_spec.json',SPEC)
        records=[]; summaries={}; realizations=[]
        with (a.output_dir/'predictions.jsonl').open('w',encoding='utf8') as stream:
            for role,domain in [('source',source),('target',target)]:
                x,y,manifest,digest=datasets[domain]
                save(a.output_dir/(role+'_manifest.json'),manifest)
                conditions=[('clean',0,0.)]
                if role=='source' or a.target_corruptions:
                    conditions += [(kind,level,strength) for kind,levels in SPEC['levels'].items() for level,strength in enumerate(levels,1)]
                domain_records=[]
                for kind,level,strength in conditions:
                    raw=perturb(x,manifest,kind,strength)
                    logits=infer(model,raw,config,a.device,a.batch_size)
                    row=dict(domain=domain,role=role,corruption=kind,severity=level,strength=strength,**metrics(logits,y))
                    records.append(row); domain_records.append(row)
                    for r,im,logit in zip(manifest,raw,logits):
                        identity=dict(sample_id=r['sample_id'],corruption=kind,severity=level)
                        realizations.append(dict(identity,raw_float32_sha256=hashlib.sha256(im.astype('<f4').tobytes()).hexdigest()))
                        stream.write(json.dumps(dict(identity,role=role,true_class=r['class_name'],logits=logit.tolist()))+'\n')
                clean=domain_records[0]; corrupted=domain_records[1:]
                if corrupted:
                    ma=float(np.mean([r['accuracy'] for r in corrupted])); mf=float(np.mean([r['macro_f1'] for r in corrupted]))
                    summaries[role]={'mean_corruption_accuracy':ma,'mean_corruption_macro_f1':mf,
                        'worst_condition_accuracy':min(r['accuracy'] for r in corrupted),
                        'clean_to_corrupted_accuracy_drop':clean['accuracy']-ma,'clean_to_corrupted_macro_f1_drop':clean['macro_f1']-mf}
                    for r in corrupted:
                        r['clean_accuracy_drop']=clean['accuracy']-r['accuracy']; r['clean_macro_f1_drop']=clean['macro_f1']-r['macro_f1']
        save(a.output_dir/'metrics.json',records); save(a.output_dir/'summary.json',summaries)
        save(a.output_dir/'realizations.json',realizations)
        code=[Path(__file__),Path(__file__).with_name('data.py'),Path(__file__).with_name('models.py'),Path(__file__).resolve().parents[1]/'phase1b/corruptions.py']
        save(a.output_dir/'provenance.json',{'direction':a.direction,'training_config':config,'classes':CLASSES,'hashes':hashes,
            'datasets':{d:{'path':str(paths[d].resolve()),'sha256':datasets[d][3]} for d in datasets},
            'code_sha256':{str(f.name):sha(f) for f in code},'spec_sha256':sha(a.output_dir/'corruption_spec.json'),
            'versions':{'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'numpy':np.__version__,'scipy':scipy.__version__,'pywavelets':pywt.__version__,'h5py':h5py.__version__},
            'ece':'15 equal-width confidence bins [b/15,(b+1)/15), final includes 1; sum bin frequency * abs(accuracy-confidence)',
            'aggregation':'Equal mean of 15 nonzero conditions; paired samples, not independent replicates; worst excludes clean',
            'device':a.device,'batch_size':a.batch_size,'target_corruptions':a.target_corruptions,
            'limitations':'Single training seed 11; no significance inference; acquisition identity UNKNOWN; not object-held-out'})
        save(a.output_dir/'status.json',{'status':'SUCCESS','conditions':len(records)})
    except Exception as exc:
        save(a.output_dir/'status.json',{'status':'FAILED','error':str(exc)}); raise

if __name__=='__main__': main()
