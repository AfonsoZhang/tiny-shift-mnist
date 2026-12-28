"""Combine EMNIST ByClass with all GB2312 level-1 handwritten characters."""
import os,sys,time,json
from pathlib import Path
import numpy as np
import emnist
from render import CHARS,DATA,ROOT,sha
from spectrum import shortphase,spectra
from concurrent.futures import ThreadPoolExecutor
from features import feats,phase
ABC=emnist.ABC+CHARS
C=len(ABC)
assert C==3817 and len(set(ABC))==C
MODELS=ROOT/'models'
OUT=ROOT/'run'
CACHE=ROOT/'cache'
for q in [MODELS,OUT,CACHE]:q.mkdir(exist_ok=True)
if not (DATA/'emnist-byclass-train-images-idx3-ubyte.gz').exists():
    emnist.DATA=ROOT.parent/'EMNIST-ByClass'/'data'
def labels(split):
    y=np.load(DATA/f'{split}_y.npy')
    return np.concatenate([emnist.read(split,False).astype('u2'),y])
def load(split):
    x=np.load(DATA/f'{split}_x.npy',mmap_mode='r')
    y=labels(split)
    if split=='test':
        assert not set(np.load(DATA/'test_writer.npy')).intersection(np.load(DATA/'train_writer.npy'))
    return np.concatenate((emnist.read(split,True),x)),y
def calc(x):
    v=np.ascontiguousarray(x,dtype='d')
    _,b,m=spectra(v)
    g=shortphase(v).astype('f')
    g/=m.clip(min=1)[:,None]
    return b,g
def extract(split):
    start=time.monotonic()
    x,y=load(split)
    print(split,len(y),np.bincount(y).min(),np.bincount(y).max(),flush=True)
    b=np.lib.format.open_memmap(CACHE/f'{split}_b.npy','w+','f',shape=(len(x),632))
    g=np.lib.format.open_memmap(CACHE/f'{split}_g.npy','w+','f',shape=(len(x),180))
    def worker(i):
        a=x[i:i+192]
        b[i:i+192],g[i:i+192]=calc(a)
    with ThreadPoolExecutor(6) as pool:
        for k,_ in enumerate(pool.map(worker,range(0,len(x),192))):
            if k%1200==0:print(split,k*192,round(time.monotonic()-start,1),flush=True)
    ids=np.random.default_rng(2231).choice(len(y),512,replace=False)
    assert np.allclose(b[ids],feats(x[ids],4),rtol=1e-6,atol=1e-7)
    assert np.allclose(g[ids],phase(x[ids])/x[ids].sum((1,2))[:,None],rtol=1e-5,atol=1e-5)
    for a in (b,g):
        a.flush()
        for j in range(0,len(y),8192):
            assert np.isfinite(a[j:j+8192]).all()
    print(split,'features ready',round(time.monotonic()-start,1),flush=True)
def cache(split,name):
    return np.load(CACHE/f'{split}_{name}.npy',mmap_mode='r')
if __name__=='__main__':
    for split in sys.argv[1:] or ['train','test']:extract(split)
