"""Printable-code weight search. Full train moments, then approximate pair updates on training batches."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from dataset import *
from features import amplitude
CH=np.array([v for v in range(32,127) if v not in (39,92)],np.int64)
LAYOUT={
 'mag154':(b"from numpy import*\np=argmax([*b'",b"']**c_[9:3826]@abs(fft.fft2(X))[:6,r_[-6:6]].flat)",9),
 'phase301':(b"from numpy import*\nX=pad(X,2)\nf=fft.fftn\nd=gradient\na,b=sign(f(X)[[0,1],[1,0]])\nj,i=mgrid[-2:3,:3]\np=argmax([*b'",b"']**c_[11:3828]@(f(X*d(d(X)))[1:,:,j,i]/a**i/b**j).ravel().view('d'))",11),
 'phase360':(b"from numpy import*\nX=pad(X,2)\nf=fft.fftn\nd=gradient\na,b=sign(f(X)[[0,1],[1,0]])\nj,i=mgrid[-2:3,:3]\np=argmax([*b'",b"']**c_[11:3828]@(f(X*d(d(X)))[:,:,j,i]/a**i/b**j).ravel().view('d'))",11)}
def mag(split):
    x,_=load(split)
    dest=np.lib.format.open_memmap(CACHE/(split+'_a.npy'),'w+','f',shape=(len(x),72))
    def block(i):
        u=x[i:i+512]
        dest[i:i+512]=amplitude(u)
    with ThreadPoolExecutor(4) as pool:list(pool.map(block,range(0,len(x),512)))
    dest.flush()
def train(name):
    t=time.monotonic()
    prefix,suffix,exp=LAYOUT[name]
    y=labels('train')
    if name=='mag154':f=cache('train','a')
    else:f=cache('train','g')[:,60 if name=='phase301' else 0:]
    n,d=f.shape
    rng=np.random.default_rng(620+exp+d)
    book=(CH[:,None]**np.arange(exp,exp+C))/2.**63
    book-=book.mean(1,keepdims=True)
    gram=book@book.T
    sq=np.diag(gram)
    # Project the quadratic loss onto the 93 allowed code vectors. This is
    # algebraically equivalent to working in 3817 dimensions for each coordinate.
    sx=np.zeros(d)
    xx=np.zeros((d,d))
    xy=np.zeros((d,len(book)))
    sb=np.zeros(len(book))
    def norm(a):
        return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-10)
    for j in range(0,n,8192):
        x=norm(f[j:j+8192].astype('d'))
        v=book.T[y[j:j+8192]]
        sx+=x.sum(0)
        sb+=v.sum(0)
        xx+=x.T@x
        xy+=x.T@v
    outer=np.outer(sx/n,sx/n)
    G=xy/n-np.outer(sx/n,sb/n)
    H=xx/n
    runs=28
    scale=np.sqrt((H-outer).trace())*np.geomspace(1,500,runs)
    ids=rng.integers(len(book),size=(runs,d))
    for epoch in range(18):
        h=H-outer*(1-min(1,.005*3**epoch))
        err=h@gram[ids]-scale[:,None,None]*G
        for j in rng.permutation(d):
            old=ids[:,j]
            val=err[:,j]-h[j,j]*gram[old]+.5*h[j,j]*sq
            if epoch<13:val+=.21*(1-epoch/13)**2*h[j,j]*np.sqrt(C/10)*rng.standard_normal(val.shape)
            new=val.argmin(1)
            err+=h[None,:,j,None]*(gram[new]-gram[old])[:,None]
            ids[:,j]=new
    screen=rng.choice(n,4096,replace=False)
    X=norm(f[screen])
    Y=y[screen]
    b=book.astype('f')
    def accuracy(k):
        a=X@b[k]
        return float((a.argmax(1)==Y).mean())
    acc=[accuracy(k) for k in ids]
    k=ids[np.argmax(acc)].copy()
    best=max(acc)
    saved=k.copy()
    print(name,'initial screen',best,round(time.monotonic()-t,1),flush=True)
    # Joint proposals for two coefficients. Use exact log loss for the two
    # leading second-order proposals per minibatch, with all classes present.
    temp=np.float32(.18)
    tb=gram.astype('f')
    for it in range(240):
        sample=rng.choice(n,320,replace=False)
        x=norm(f[sample])
        target=y[sample]
        sc=x@b[k]
        def loss(s):
            a=(s-s[np.arange(len(x)),target,None])/temp
            return np.log(np.exp(a.clip(-60,60)).sum(1)).mean()
        p=(sc-sc.max(1,keepdims=True))/temp
        np.exp(p,out=p)
        p/=p.sum(1,keepdims=True)
        h=x.T@((.01+1-(p*p).sum(1))[:,None]*x)/((C-1)*temp)
        p[np.arange(len(x)),target]-=1
        g=x.T@(p@b.T)
        i=rng.integers(0,d,32)
        j=(i+rng.integers(1,d,32))%d
        fac=np.exp(rng.uniform(-2,.15,(32,1))).astype('f')
        u,v,w=h[i,i,None],h[j,j,None],h[i,j,None]
        c1=g[i]*fac-u*tb[k[i]]-w*tb[k[j]]+.5*u*sq
        c2=g[j]*fac-v*tb[k[j]]-w*tb[k[i]]+.5*v*sq
        costs=c1[:,:,None]+c2[:,None,:]+w[:,:,None]*tb
        ai,aj=np.divmod(costs.reshape(32,-1).argmin(1),len(CH))
        diff=costs[np.arange(32),ai,aj]-costs[np.arange(32),k[i],k[j]]
        base=loss(sc)
        proposal=None
        for r in diff.argsort()[:2]:
            if diff[r]>=0:continue
            z=loss(sc+x[:,i[r],None]*(b[ai[r]]-b[k[i[r]]])+x[:,j[r],None]*(b[aj[r]]-b[k[j[r]]]))
            if z<base:
                base=z
                proposal=r
        if proposal is not None:
            r=proposal
            k[i[r]],k[j[r]]=ai[r],aj[r]
        if it%16==15:
            a=accuracy(k)
            if a>best:best=a;saved=k.copy()
    source=prefix+bytes(CH[saved].astype('u1'))+suffix
    assert len(source)==int(name[-3:]),len(source)
    compile(source,name,'exec')
    (MODELS/(name+'.py')).write_bytes(source)
    print(name,len(source),'final screen',best,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ['mag','mag154','phase301','phase360']:
        if name=='mag':mag('train')
        else:train(name)
