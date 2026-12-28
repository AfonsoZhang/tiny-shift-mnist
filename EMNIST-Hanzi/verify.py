"""Recheck the official archives, split, labels, direct model outputs and shift statistics."""
from evaluate import *
import zipfile
def verify():
    if not __debug__:
        raise RuntimeError("Verification needs assertions. Run Python without -O.")
    for name,hash0,span in [('Train','5edd96404f2e954a1384ecdd1ae98f6b5753ce5918fecbf9f821fe538c1291ec',(1001,1241)),
                            ('Test','3cb08e36dc862b7f811fe16c4bb9bcf2e211b826484071ae14e6eb67ecf59103',(1241,1301))]:
        f=DATA/f'Pot1.1{name}.zip'
        assert sha(f)==hash0
        with zipfile.ZipFile(f) as z:
            assert sorted(z.namelist())==[f'{i}.pot' for i in range(*span)]
            assert z.testzip() is None
        assert np.array_equal(np.unique(np.load(DATA/(name.lower()+'_writer.npy'))),np.arange(*span))
    x,y=load('test')
    with np.load(OUT/'clean.npz',allow_pickle=False) as z:
        assert np.array_equal(z['labels'],y) and list(z['models'])==NAMES
        o=z['pred']
    with np.load(OUT/'panel.npz',allow_pickle=False) as z:
        p,keep,ids=z['pred'],z['keep'],z['ids']
    assert np.array_equal(ids,sample(y)) and len(np.unique(ids))==len(ids)==17078
    assert np.all(np.bincount(y[ids])[62:]==3)
    assert np.array_equal(o[:,ids],p[:,4,4])
    assert p.shape==(5,9,9,len(ids)) and p.max()<C and o.max()<C and len(y)==340882
    metrics=json.loads((OUT/'summary.json').read_text(encoding='utf8'))
    k=x[ids]
    r=k.max(2)>0
    c=k.max(1)>0
    t,b,l,rt=r.argmax(1),r[:,::-1].argmax(1),c.argmax(1),c[:,::-1].argmax(1)
    all_models=[read_model(n) for n in NAMES]
    rng=np.random.default_rng(2501)
    for i,j in np.ndindex(9,9):
        dy,dx=i-4,j-4
        assert np.array_equal(keep[i,j],(t>=-dy)&(b>=dy)&(l>=-dx)&(rt>=dx))
        sel=rng.choice(len(k),24,replace=False)
        pred=classify(shift(k[sel],dy,dx),all_models,True)
        assert np.array_equal(pred,p[:,i,j,sel]),(i,j)
    diag={}
    for m,name in enumerate(NAMES):
        stats=metrics['models'][name]
        assert stats['sha256']==sha(model_path(name))
        for group,(lo,hi) in GROUPS.items():
            fil=(lo<=y)&(y<hi)
            a=stats['groups'][group]
            assert a['correct']==(o[m,fil]==y[fil]).sum()
            z=fil[ids]
            a1=p[m][:,:,z]
            assert a['intact_flips']==int(((a1!=a1[4,4])&keep[:,:,z]).sum())
            assert a['mean81_pct']==pct((a1==y[ids][z]).mean())
            assert a['worst_pct']==pct((a1==y[ids][z]).mean(2).min())
        if name in LAYOUT:
            path=model_path(name)
            code=compile(path.read_bytes(),name,'exec')
            ns={}
            pick=np.r_[rng.choice(np.flatnonzero(y>=62),300,replace=False),rng.choice(np.flatnonzero(y<62),100,replace=False)]
            for j in pick:
                ns['X']=x[j]
                exec(code,ns)
                assert ns['p']==o[m,j],(name,j)
            pre,suf,e=LAYOUT[name]
            key=np.frombuffer(path.read_bytes()[len(pre):-len(suf)],'u1')
            zero=(all_models[m][:,62:]==0).all(1)
            assert np.array_equal(zero,key%2==0)
            diag[name]={'features':len(key),'zero_on_every_hanzi':int(zero.sum()),
                    'smallest_hanzi_exponent':e+62,'hanzi_predictions_across_all_images':int((o[m]>=62).sum()),
                    'hanzi_predictions_on_hanzi':int((o[m,y>=62]>=62).sum()),'unique_predictions':int(len(np.unique(o[m])))}
    (OUT/'compact_diagnostics.json').write_text(json.dumps(diag,indent=2))
    print('verified',len(y),len(ids),int(keep.sum()-len(ids)),diag)
if __name__=='__main__':verify()
