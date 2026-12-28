from solve import *
def opt2(z,y,initial,exp=11,seed=416,rounds=80):
    # Cyclic search with second-order pair proposals and batched exact loss selection.
    rng=np.random.default_rng(seed)
    n,d=z.shape
    X=z.astype('f')
    X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-8)
    b=book(exp).astype('f')
    ids=np.searchsorted(CHARS,np.frombuffer(initial,'u1'))
    weights=b[ids].copy()
    sq=(b*b).sum(1)
    inner=b@b.T
    iv=np.eye(10,dtype='f')[y]
    # A fixed soft-margin target based on the training distribution.
    scores=X@weights
    margin=np.median((scores*iv).sum(1)-(scores-1e4*iv).max(1))
    temp=max(margin*.28,.022)
    def loss(scores,y):
        a=(scores-np.take_along_axis(scores,y[:,None],axis=1))/temp
        return np.log(np.exp(a.clip(-55,55)).sum(1))
    best,bc=0,ids.copy()
    for ep in range(rounds):
        num=min(n,2048 if ep<rounds*.5 else 4096)
        idx=rng.choice(n,num,replace=False)
        f=X[idx]
        s=f@weights
        yy=y[idx]
        tt=iv[idx]
        a=(s-s.max(1,keepdims=True))/temp
        p=np.exp(a)
        p/=p.sum(1,keepdims=True)
        g=f.T@(p-tt)
        h=f.T@((.01+1.-(p*p).sum(1))[:,None]*f)/(9*temp)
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
        ii,jj,ai,aj=[a[good] for a in (ii,jj,ai,aj)]
        s0=loss(s,yy).mean()
        new=s[None,:,:]+f[:,ii].T[:,:,None]*(b[ai]-weights[ii])[:,None,:]+f[:,jj].T[:,:,None]*(b[aj]-weights[jj])[:,None,:]
        s1=loss(new.reshape(-1,10),np.tile(yy,len(new))).reshape(len(new),-1).mean(1)
        q=s1.argmin()
        if s1[q]<s0+.004*(1-ep/rounds):
            ids[ii[q]]=ai[q]
            ids[jj[q]]=aj[q]
            weights=b[ids].copy()
        if ep%12==0 or ep==rounds-1:
            score=float(np.mean((X@weights).argmax(1)==y))
            if score>best: best,bc=score,ids.copy()
    return bytes(CHARS[bc].astype('u1')),b[bc],best
