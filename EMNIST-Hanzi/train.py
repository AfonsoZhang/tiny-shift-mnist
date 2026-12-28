"""Refit the original Fourier features and INT8 linear heads for 3,817 joint labels."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from dataset import *
from features import q8

def fit(name,epochs=14,seed=19):
    t=time.monotonic()
    y=labels('train')
    F=cache('train',name)
    assert len(y)==len(F) and len(y)==1596505
    n,d=F.shape
    # Compute train-only moments in bounded memory.
    mu=np.zeros(d)
    sec=np.zeros(d)
    for j in range(0,n,4096):
        q=F[j:j+4096].astype('d')
        mu+=q.sum(0)
        sec+=(q*q).sum(0)
    mu/=n
    sd=np.sqrt((sec/n-mu*mu).clip(min=1e-14))
    # Epoch-wise random blocks of Hanzi, each with all 62 EMNIST classes.
    # Every training image is used exactly once per epoch. EMNIST images are
    # distributed over blocks. Use the corresponding sampling offset to
    # recover joint scores at inference; no subsetting at inference time.
    rng=np.random.default_rng(seed)
    blocks=60
    mono=np.flatnonzero(y<62)
    counts=np.bincount(y,minlength=C)
    ar=np.argsort(y,kind='stable')
    index=np.split(ar,counts.cumsum()[:-1])
    W=np.zeros((C,d+1),'f')
    M=np.zeros_like(W)
    V=np.zeros_like(W)
    steps=np.zeros(C,'i')
    loc=np.zeros(C,'i')
    mul=(1/sd).astype('f')
    mean=mu.astype('f')
    print('start',name,n,d,round(time.monotonic()-t,2),flush=True)
    for ep in range(epochs):
        lr=np.float32(.012*(.08+.92*(1+np.cos(ep*np.pi/epochs))/2))
        latin=np.array_split(rng.permutation(mono),blocks)
        hanzi=np.array_split(rng.permutation(np.arange(62,C)),blocks)
        seen=hit=0
        for l,h in zip(latin,hanzi):
            c=np.r_[np.arange(62),h]
            loc[c]=np.arange(len(c))
            w,m,v,step=W[c].T.copy(),M[c].T.copy(),V[c].T.copy(),steps[c].copy()
            ids=np.concatenate([l]+[index[i] for i in h])
            rng.shuffle(ids)
            prior=np.zeros(len(c),'f')
            prior[:62]=-np.log(blocks)
            reg=np.full(len(c),.0003*62/C*blocks,'f')
            reg[:62]=.0003*62/C
            z=np.empty((len(ids),d+1),'f')
            z[:,-1]=1.
            z[:,:d]=(F[ids]-mean)*mul
            target=loc[y[ids]]
            for j in range(0,len(ids),768):
                f=z[j:j+768]
                yy=target[j:j+768]
                scores=f@w
                scores+=prior
                seen+=len(f)
                hit+=(scores.argmax(1)==yy).sum()
                scores-=scores.max(1,keepdims=True)
                np.exp(scores,out=scores)
                scores/=scores.sum(1,keepdims=True)
                scores[np.arange(len(f)),yy]-=1
                g=f.T@scores
                g/=len(f)
                g+=reg*w
                step+=1
                m*=.9
                m+=.1*g
                v*=.999
                v+=.001*g*g
                rates=(lr*np.sqrt(1-.999**step)/(1-.9**step)).astype('f')
                w-=rates*m/(np.sqrt(v)+1.e-8)
            W[c],M[c],V[c],steps[c]=w.T,m.T,v.T,step
        assert seen==n
        print(name,ep+1,round(time.monotonic()-t,1),'sampled train top1',round(hit/seen,4),flush=True)
    w=W.T.copy()
    w-=w.mean(1,keepdims=True)
    raw=w[:-1]/sd[:,None]
    bias=w[-1]-mu@raw
    q,s,b=q8(raw,bias)
    if not np.isfinite(s+b).all():raise ValueError('nonfinite head')
    path=MODELS/(name+'.bin')
    path.write_bytes(q.tobytes()+s.astype('<f4').tobytes()+b.astype('<f4').tobytes())
    print('saved',path.name,path.stat().st_size,sha(path),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ['g','b']:fit(name)
