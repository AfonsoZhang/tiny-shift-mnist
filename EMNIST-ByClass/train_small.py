"""Refit the 153/299/358-byte models. Uses only the training split."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import time
from search import LAYOUT,solve,opt2
from data_io import *
SEL={'mag153':slice(180,252),'phase299':slice(60,180),'phase358':slice(0,180)}
def train_one(name):
    t0=time.perf_counter()
    y=read('train',False)
    x=np.load(ROOT/'compact_train.npy',mmap_mode='r')[:,SEL[name]].copy()
    if x.shape!=(len(y),SEL[name].stop-SEL[name].start):raise ValueError('cache shape')
    for i in range(0,len(y),4096):
        z=x[i:i+4096]
        z/=np.linalg.norm(z,axis=1,keepdims=True).clip(min=1.e-10)
    print('search',name,x.shape,flush=True)
    if name=='mag153':
        code,w,acc=solve(x,y,num=128,epochs=14,pairs=7)
    else:
        code,w,acc=solve(x,y,seed=44,num=64,epochs=14,pairs=5)
    print(name,'initial training accuracy',acc,'elapsed',time.perf_counter()-t0,flush=True)
    passes=[(416,320)] if name=='mag153' else [(416,260),(13,490)]
    for seed,r in passes:
        code,w,acc=opt2(x,y,code,seed=seed,rounds=r)
        print(name,'rounds',r,'training screen',acc,'elapsed',time.perf_counter()-t0,flush=True)
    pre,post=LAYOUT[name]
    program=pre+code+post
    if len(program)!=int(name[-3:]) or not program.isascii():raise ValueError('byte budget')
    compile(program,name+'.py','exec')
    MODELS.mkdir(exist_ok=True)
    p=MODELS/(name+'.py')
    p.write_bytes(program)
    print(name,len(program),digest(p),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ('phase358','phase299','mag153'):
        train_one(name)
