"""Train the 62-class INT8 heads using only train, with no augmentation."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from data_io import *
from features import feats,phase,amplitude,q8
from linear import fit
from concurrent.futures import ThreadPoolExecutor
import time
def extract(x,method):
    start=time.perf_counter()
    def one(i):
        part=x[i:i+512]
        if method=='bispectrum':return feats(part,4)
        return np.column_stack((phase(part),amplitude(part))).astype('f')
    n=632 if method=='bispectrum' else 252
    f=np.empty((len(x),n),np.float32)
    # Fill directly so temporary buffers stay small.
    def assign(i):
        f[i:i+512]=one(i)
    with ThreadPoolExecutor(3) as pool:
        for j,_ in enumerate(pool.map(assign,range(0,len(x),512))):
            if j%240==0:print(method,j*512,'of',len(x),round(time.perf_counter()-start,1),flush=True)
    if not np.isfinite(f).all():raise ValueError('invalid input features')
    return f

def train(method):
    start=time.perf_counter()
    MODELS.mkdir(exist_ok=True)
    x,y=load('train')
    f=extract(x,method)
    del x
    if method=='phase':
        # The compressed classifiers are positively scale invariant at inference.
        # Normalize by ink mass for the separate affine-head comparison.
        np.save(ROOT/'compact_train.npy',f)
        x=read('train',True)
        mass=x.sum((1,2)).clip(min=1)
        del x
        f=np.ascontiguousarray(f[:,:180])
        f/=mass[:,None]
    print('fitting',method,f.shape,flush=True)
    w,b=fit(f,y)
    q,s,bias=q8(w,b)
    path=MODELS/(method+'.bin')
    path.write_bytes(q.tobytes()+s.astype('<f4').tobytes()+bias.astype('<f4').tobytes())
    print(method,'saved',path.stat().st_size,digest(path),'elapsed',time.perf_counter()-start,flush=True)
if __name__=='__main__':
    for method in sys.argv[1:] or ('phase','bispectrum'):
        train(method)
