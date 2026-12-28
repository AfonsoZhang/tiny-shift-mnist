"""Offline audit. Check the labels, hashes, unchanged-ink flags, every summary, and sample predictions."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from data_io import *
from inference import get_models,reference,NAMES
from features import shift
import json,csv
def verify():
    if not __debug__:
        raise RuntimeError("Verification needs assertions. Run Python without -O.")
    with np.load(OUT/'predictions.npz',allow_pickle=False) as z:
        y=z['labels']
        p=z['predictions']
        valid=z['intact']
        assert z['models'].tolist()==NAMES
    x,truth=load('test')
    assert len(y)==116323 and np.array_equal(y,truth)
    assert p.shape==(5,9,9,len(y)) and p.dtype==np.uint8 and p.max()<62
    assert valid.shape==(9,9,len(y)) and valid.dtype==bool
    stats=json.loads((OUT/'summary.json').read_text())
    assert stats['labels']==ABC and stats['intact_pairs']==int(valid.sum()-len(y))
    assert stats['intact_pairs']==3373167
    rows=list(csv.DictReader((OUT/'positions.csv').open()))
    assert len(rows)==81*5
    row={(r['model'],int(r['dy']),int(r['dx'])):r for r in rows}
    m=get_models()
    r=x.max(2)>0
    c=x.max(1)>0
    top,bot,left,right=r.argmax(1),r[:,::-1].argmax(1),c.argmax(1),c[:,::-1].argmax(1)
    rng=np.random.default_rng(233)
    for i,j in np.ndindex(9,9):
        dy,dx=i-4,j-4
        ok=(top+dy>=0)&(bot>=dy)&(left+dx>=0)&(right>=dx)
        assert np.array_equal(valid[i,j],ok)
        ids=rng.choice(len(y),size=96,replace=False)
        q=reference(shift(x[ids],dy,dx),m)
        assert np.array_equal(q,p[:,i,j,ids])
        for k,name in enumerate(NAMES):
            entry=row[name,dy,dx]
            assert int(entry['correct'])==int((p[k,i,j]==y).sum())
            assert int(entry['intact'])==int(ok.sum())
            assert int(entry['intact_flips'])==int(((p[k,i,j]!=p[k,4,4])&ok).sum())
    for k,name in enumerate(NAMES):
        s=stats['models'][name]
        h=MODELS/(name+('.py' if k<3 else '.bin'))
        assert digest(h)==s['sha256'] and h.stat().st_size==s['bytes']
        corr=(p[k]==y)
        assert corr[4,4].sum()==s['clean_correct']
        for field,val in [('clean_pct',corr[4,4].mean()),('mean_81_pct',corr.mean()),('worst_pct',corr.mean(2).min()),
                          ('all_positions_correct_pct',corr.all((0,1)).mean())]:
            assert abs(val*100-s[field])<1e-6
        assert ((p[k]!=p[k,4,4])&valid).sum()==s['intact_flips']
        cm=np.loadtxt(OUT/(name+'_confusion.csv'),delimiter=',',dtype=int)
        assert cm.sum()==len(y) and cm.trace()==s['clean_correct']
        assert np.array_equal(cm.sum(1),np.bincount(y))
        assert abs(100*np.mean(cm.diagonal()/cm.sum(1))-s['macro_recall_pct'])<1e-6
        print(name,'verified',s['clean_correct'],s['mean_81_pct'],s['intact_flips'])
    print('PASS',p.size,'stored predictions,',81*96*len(m),'independently recomputed.')
if __name__=='__main__':
    verify()
