from data_io import *
from features import q8
import time
start=time.perf_counter()
def fit(F,y,epochs=14,seed=19):
    mu=F.mean(axis=0,dtype=np.float64)
    # In-place miniblock normalization reduces peak memory on the larger training set.
    sd=np.zeros(F.shape[1],np.float64)
    for j in range(0,len(F),4096):
        sd+=((F[j:j+4096]-mu)**2).sum(axis=0)
    sd=np.sqrt(sd/len(F)).clip(min=1e-7)
    for j in range(0,len(F),4096):
        F[j:j+4096]=(F[j:j+4096]-mu)/sd
    Z=F
    t=np.eye(62,dtype=np.float32)[y]
    rng=np.random.default_rng(seed)
    w=np.zeros((Z.shape[1]+1,62),np.float32)
    m=np.zeros_like(w)
    v=np.zeros_like(w)
    step=0
    for e in range(epochs):
        lr=.012*(.08+.92*(1+np.cos(e*np.pi/epochs))/2)
        order=rng.permutation(len(Z))
        for j in range(0,len(Z),512):
            ids=order[j:j+512]
            f=np.column_stack((Z[ids],np.ones(len(ids),np.float32)))
            scores=f@w
            scores-=scores.max(1,keepdims=True)
            prob=np.exp(scores)
            g=f.T@(prob/prob.sum(1,keepdims=True)-t[ids])/len(f)+np.float32(.0003)*w
            step+=1
            m*=.9
            m+=.1*g
            v*=.999
            v+=.001*g*g
            w-=lr*(m/(1-.9**step))/((v/(1-.999**step))**.5+1.e-8)
        if e%2==1: print("epoch",e+1,round(time.perf_counter()-start,2),flush=True)
    w-=w.mean(1,keepdims=True)
    raw=w[:-1]/sd[:,None]
    bias=w[-1]-mu@raw
    return raw,bias
