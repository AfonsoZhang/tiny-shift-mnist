"""Train printable one-byte-per-feature codebooks on training data only."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from pathlib import Path
CHARS=np.array([v for v in range(32,127) if v not in (39,92)],np.int64)
def book(exp):
    b=CHARS[:,None]**np.arange(exp,exp+62)[None,:]/2.**63
    return b-b.mean(1,keepdims=True)

def solve(x,y,exp=11,seed=42,num=64,epochs=11,pairs=3):
    # Optimize scores jointly over a grid of scales and strengths for the mean penalty.
    rng=np.random.default_rng(seed)
    n,d=x.shape

    # Feature rows have been L2-normalized by the driver.
    sx=np.zeros(d)
    xx=np.zeros((d,d))
    xy=np.zeros((d,62))
    for i in range(0,n,8192):
        f=x[i:i+8192].astype('d')
        sx+=f.sum(0)
        xx+=f.T@f
        xy+=f.T@np.eye(62)[y[i:i+8192]]
    mu=sx/n
    h=xx/n-np.outer(mu,mu)
    outer=np.outer(mu,mu)
    g=xy/n-np.outer(mu,np.bincount(y,minlength=62)/n)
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
    acc=np.zeros(len(order))
    for i in range(0,n,4096):
        acc+=((x[i:i+4096]@weights[order].astype('f')).argmax(2)==y[i:i+4096]).sum(1)
    acc/=n
    chosen=order[acc.argmax()]
    return bytes(CHARS[ids[chosen]].astype('u1')),weights[chosen],float(acc.max())


def opt2(z,y,initial,exp=11,seed=416,rounds=80):
    # Cyclic search with second-order pair proposals and batched exact loss selection.
    rng=np.random.default_rng(seed)
    n,d=z.shape
    X=z
    b=book(exp).astype('f')
    ids=np.searchsorted(CHARS,np.frombuffer(initial,'u1'))
    weights=b[ids].copy()
    sq=(b*b).sum(1)
    inner=b@b.T
    iv=np.eye(62,dtype='f')
    # A fixed soft-margin target based on the training distribution.
    screen=np.arange(0,n,max(1,n//50000))
    scores=X[screen]@weights
    lab=iv[y[screen]]
    margin=np.median((scores*lab).sum(1)-(scores-1e4*lab).max(1))
    temp=max(abs(margin)*.28,.12)
    def loss(scores,y):
        a=(scores-np.take_along_axis(scores,y[:,None],axis=1))/temp
        return np.log(np.exp(a.clip(-55,55)).sum(1))
    best,bc=float(np.mean(scores.argmax(1)==y[screen])),ids.copy()
    for ep in range(rounds):
        num=min(n,1024 if ep<rounds*.5 else 2048)
        idx=rng.choice(n,num,replace=False)
        f=X[idx]
        s=f@weights
        yy=y[idx]
        tt=iv[yy]
        a=(s-s.max(1,keepdims=True))/temp
        p=np.exp(a)
        p/=p.sum(1,keepdims=True)
        g=f.T@(p-tt)
        h=f.T@((.01+1.-(p*p).sum(1))[:,None]*f)/(61*temp)
        count=32
        ii=rng.integers(d,size=count)
        jj=(ii+rng.integers(1,d,size=count))%d
        u=h[ii,ii];v=h[jj,jj];t=h[ii,jj]
        fac=np.exp(rng.uniform(-1.5,.35,(count,1))).astype('f')
        wi,wj=weights[ii],weights[jj]
        c1=(g[ii]*fac-u[:,None]*wi-t[:,None]*wj)@b.T+u[:,None]*sq*.5
        c2=(g[jj]*fac-v[:,None]*wj-t[:,None]*wi)@b.T+v[:,None]*sq*.5
        delta=c1[:,:,None]+c2[:,None,:]+t[:,None,None]*inner[None]
        k=delta.reshape(count,-1).argmin(1)
        ai,aj=k//len(sq),k%len(sq)
        good=(ai!=ids[ii])|(aj!=ids[jj])
        if not good.any(): continue
        # Evaluate shortlisted updates against the current minibatch.
        # Keep the six proposals with the best predicted loss for exact re-scoring.
        old=delta[np.arange(count),ids[ii],ids[jj]]
        change=delta[np.arange(count),ai,aj]-old
        sel=np.flatnonzero(good)[np.argsort(change[good])[:6]]
        ii,jj,ai,aj=[a[sel] for a in (ii,jj,ai,aj)]
        s0=loss(s,yy).mean()
        new=s[None,:,:]+f[:,ii].T[:,:,None]*(b[ai]-weights[ii])[:,None,:]+f[:,jj].T[:,:,None]*(b[aj]-weights[jj])[:,None,:]
        s1=loss(new.reshape(-1,62),np.tile(yy,len(new))).reshape(len(new),-1).mean(1)
        q=s1.argmin()
        if s1[q]<s0+.004*(1-ep/rounds):
            ids[ii[q]]=ai[q]
            ids[jj[q]]=aj[q]
            weights=b[ids].copy()
        if ep%12==0 or ep==rounds-1:
            score=float(np.mean((X[screen]@weights).argmax(1)==y[screen]))
            if score>best: best,bc=score,ids.copy()
    return bytes(CHARS[bc].astype('u1')),b[bc],best

LAYOUT={'mag153': (b"from numpy import*\np=argmax([*b'", b"']**c_[11:73]@abs(fft.fft2(X))[:6,r_[-6:6]].flat)"), 'phase299': (b"from numpy import*\nX=pad(X,2)\nf=fft.fftn\nd=gradient\na,b=sign(f(X)[[0,1],[1,0]])\nj,i=mgrid[-2:3,:3]\np=argmax([*b'", b"']**c_[11:73]@(f(X*d(d(X)))[1:,:,j,i]/a**i/b**j).ravel().view('d'))"), 'phase358': (b"from numpy import*\nX=pad(X,2)\nf=fft.fftn\nd=gradient\na,b=sign(f(X)[[0,1],[1,0]])\nj,i=mgrid[-2:3,:3]\np=argmax([*b'", b"']**c_[11:73]@(f(X*d(d(X)))[:,:,j,i]/a**i/b**j).ravel().view('d'))")}
