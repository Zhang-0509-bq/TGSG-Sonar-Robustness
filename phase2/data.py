"""Source-only five-class clean data. No target or official test arrays read."""
import hashlib
from pathlib import Path
import h5py
import numpy as np
import pywt

CLASSES = ['bottle','can','propeller','tire','valve']

def source_data(directory, direction):
    domain = 'watertank' if direction == 'wt-to-tt' else 'turntable'
    files = list(Path(directory).glob('*'+domain+'-classification*.hdf5'))
    if len(files) != 1:
        raise ValueError('Expected exactly one source HDF5')
    path = files[0]
    with h5py.File(path,'r') as f:
        names = [v.decode() if isinstance(v,bytes) else str(v) for v in f['class_names'][()]]
        if len(set(names)) != len(names) or not set(CLASSES).issubset(names):
            raise ValueError('Five unique shared class names required')
        def read(split):
            labels = np.asarray(f['y_'+split])
            x = f['x_'+split]
            if x.shape != (len(labels),96,96,1) or labels.ndim != 1:
                raise ValueError('Unexpected source schema')
            selected = np.flatnonzero(np.isin(labels,[names.index(c) for c in CLASSES]))
            images = np.asarray(x[selected],dtype=np.float32).transpose(0,3,1,2)
            y = np.array([CLASSES.index(names[int(labels[i])]) for i in selected],dtype=np.int64)
            if not np.isfinite(images).all() or images.min()<0 or images.max()>1:
                raise ValueError('Source pixels must be finite in [0,1]')
            ids = [{'split':split,'index':int(i),'class_name':CLASSES[int(label)]} for i,label in zip(selected,y)]
            return images,y,ids
        x,y,ids = read('train')
        if direction == 'wt-to-tt':
            v,vy,vids = read('val')
        else:
            rng = np.random.default_rng(42)
            vi=[]
            for label in range(5):
                choices=np.flatnonzero(y==label)
                if len(choices)<2: raise ValueError('At least two training examples per class required')
                vi.extend(rng.permutation(choices)[:int(np.ceil(.2*len(choices)))].tolist())
            vi=np.array(sorted(vi)); ti=np.setdiff1d(np.arange(len(y)),vi)
            v,vy,vids=x[vi],y[vi],[ids[i] for i in vi]
            x,y,ids=x[ti],y[ti],[ids[i] for i in ti]
        if set(y)!=set(range(5)) or set(vy)!=set(range(5)):
            raise ValueError('Train and validation must cover all five classes')
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    return x,y,v,vy,{'source':str(path.resolve()),'sha256':digest.hexdigest(),'classes':CLASSES,'train':ids,'val':vids,'split_seed':42}

def representation(images, model):
    if model=='gray': return images.copy()
    if model=='gray51':
        import torch
        return torch.nn.functional.interpolate(torch.from_numpy(images), size=(51,51), mode='bilinear', align_corners=False, antialias=True).numpy()
    output=[]
    for image in images[:,0]:
        ll,(hl,lh,hh)=pywt.dwt2(image,'sym4',mode='symmetric',axes=(0,1))
        output.append(np.stack([ll,lh,hl,hh]))
    return np.asarray(output,dtype=np.float32)

def preprocess(train, val, model):
    train,val=representation(train,model),representation(val,model)
    mean=train.mean(axis=(0,2,3),keepdims=True,dtype=np.float64).astype('float32')
    std=train.std(axis=(0,2,3),keepdims=True,dtype=np.float64).astype('float32')
    std=np.maximum(std,1e-6)
    return (train-mean)/std,(val-mean)/std,{'mean':mean.flatten().tolist(),'std':std.flatten().tolist(),'shape':list(train.shape[1:])}
