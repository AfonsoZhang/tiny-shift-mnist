"""Train printable one-byte-per-feature codebooks on training data only."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from pathlib import Path
CHARS=np.array([v for v in range(32,127) if v not in (39,92)],np.int64)
def book(exp):
    b=CHARS[:,None]**np.arange(exp,exp+10)[None,:]/2.**63
    return b-b.mean(1,keepdims=True)

def solve(x,y,exp=11,seed=42,num=64,epochs=11,pairs=3):
    # Optimize scores jointly over a grid of scales and strengths for the mean penalty.
    rng=np.random.default_rng(seed)
    n,d=x.shape
    t=np.eye(10)[y]-.1
    x=x.astype('d')
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    mu=x.mean(0)
    u=x-mu
    h=u.T@u/n
    outer=np.outer(mu,mu)
    g=u.T@t/n
    corr=np.sqrt(h.trace())
    b=book(exp)
    sq=(b*b).sum(1)
    ids=rng.integers(len(b),size=(num,d))
    scales=corr*np.geomspace(.36,5,num)
    weights=b[ids].copy()
    def descent(jitter,meanweight):
        H=h+outer*meanweight
        E=H@weights-scales[:,None,None]*g
        for j in rng.permutation(d):
            p=E[:,j]-H[j,j]*weights[:,j]
            vals=p@b.T+.5*H[j,j]*sq
            if jitter: vals+=jitter*H[j,j]*rng.standard_normal(vals.shape)
            idx=vals.argmin(1)
            diff=b[idx]-weights[:,j]
            E+=H[None,:,j,None]*diff[:,None,:]
            weights[:,j]=b[idx]
            ids[:,j]=idx
    for epoch in range(epochs):
        descent(.21*(1-epoch/epochs)**2,min(1,.005*3**epoch))
    H=h+outer
    def pairpass(selected):
        # Exact best pair update for the quadratic surrogate; unaries and inner product.
        rnd=rng.permutation(d)
        for i,j in zip(rnd[0::2],rnd[1::2]):
            p=H[[i,j]]@weights[selected]-scales[selected,None,None]*g[[i,j]]
            p-=H[[i,j]][:,[i,j]]@weights[selected][:,[i,j]]
            t=p@b.T+.5*H.diagonal()[None,[i,j],None]*sq
            costs=t[:,0,:,None]+t[:,1,None,:]+H[i,j]*(b@b.T)
            z=costs.reshape(len(selected),-1).argmin(1)
            for a,idx in ((i,z//len(b)),(j,z%len(b))):
                weights[selected,a]=b[idx]
                ids[selected,a]=idx
    def ranking():
        subset=np.arange(0,n,max(1,n//3000))
        acc=np.mean((x[subset]@weights).argmax(2)==y[subset],axis=1)
        return np.argsort(-acc)
    best=ranking()[:min(12,num)]
    for _ in range(pairs):
        pairpass(best)
        descent(0,1.)
    order=ranking()[:6]
    preds=np.stack([(x@weights[i]).argmax(1) for i in order])
    acc=np.mean(preds==y,axis=1)
    chosen=order[acc.argmax()]
    return bytes(CHARS[ids[chosen]].astype('u1')),weights[chosen],float(acc.max())
