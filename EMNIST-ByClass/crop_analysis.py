"""Stratify by lost grayscale mass without feeding this information into any model."""
from data_io import *
from evaluate import export
def analyze():
    x,y=load('test')
    with np.load(OUT/'predictions.npz',allow_pickle=False) as z:
        assert np.array_equal(z['labels'],y)
        p,valid,names=z['predictions'],z['intact'],z['models'].tolist()
    # Integral image bounds are exact integer sums. A window contains up to 784*255.
    sums=np.pad(x.cumsum(1,dtype=np.int32).cumsum(2,dtype=np.int32),((0,0),(1,0),(1,0)))
    mass=sums[:,-1,-1]
    if (mass<=0).any():raise ValueError('Zero ink')
    clean=p[:,4,4]
    correct=clean==y
    bands=['none','(0,1%]','(1%,3%]','(3%,5%]','(5%,10%]','>10%']
    stats=np.zeros((len(names),len(bands),6),dtype=np.int64)
    coords=[]
    for i,j in np.ndindex(9,9):
        if i==4 and j==4:continue
        dy,dx=i-4,j-4
        a,b=max(-dy,0),max(-dx,0)
        c,d=28-max(dy,0),28-max(dx,0)
        ink=sums[:,c,d]-sums[:,a,d]-sums[:,c,b]+sums[:,a,b]
        lost=mass-ink
        assert np.array_equal(lost==0,valid[i,j])
        group=np.searchsorted([0,1,3,5,10],100*lost/mass,side='left')
        coords.append(dict(dy=dy,dx=dx,intact=int((lost==0).sum()),
                           mean_lost_pct=float((lost/mass).mean()*100),over_1pct=int((group>=2).sum())))
        for k in range(len(names)):
            pred=p[k,i,j]
            ok=pred==y
            for l,flags in enumerate([np.ones(len(y),bool),correct[k],ok,pred!=clean[k],
                                      correct[k]&~ok,ok&~correct[k]]):
                stats[k,:,l]+=np.bincount(group[flags],minlength=len(bands))
    export('ink_by_position.csv',coords)
    rows=[]
    for k,name in enumerate(names):
        assert stats[k,:,0].sum()==len(y)*80
        for b,band in enumerate(bands):
            n,before,after,flips,degraded,recovered=stats[k,b]
            assert before-after==degraded-recovered
            rows.append(dict(model=name,ink_lost=band,count=n,original_correct=before,shifted_correct=after,
                             original_pct=round(100*before/n,5),shifted_pct=round(100*after/n,5),flips=flips,
                             flip_pct=round(100*flips/n,5),correct_to_wrong=degraded,wrong_to_correct=recovered))
            if name=='bispectrum':print(rows[-1])
    export('ink_effects.csv',rows)
if __name__=='__main__':analyze()
