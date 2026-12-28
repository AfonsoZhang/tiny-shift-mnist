"""Evaluate all 81 locations independently. Run with --summary for saved predictions only."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from data_io import *
from inference import NAMES,batch,reference,get_models
from features import shift
from concurrent.futures import ThreadPoolExecutor
import json,csv,time,platform
def pct(x):
    return round(float(x)*100,6)
def export(filename,rows):
    with (OUT/filename).open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
def summarize(pred,keep,y):
    results=dict(test=len(y),train=COUNT['train'],python=platform.python_version(),numpy=np.__version__,
                 platform=platform.platform(),labels=ABC,
                 position_count=81,nontrivial_pair_count=80*len(y),intact_pairs=int(keep.sum()-len(y)),
                 all_positions_intact_images=int(keep.all((0,1)).sum()),models={})
    grid,classes=[],[]
    for name,p in zip(NAMES,pred):
        o=p[4,4]
        hit=p==y
        scores=hit.mean(2)
        worst=np.unravel_index(scores.argmin(),scores.shape)
        changes=(p!=o)
        intact_flips=(changes&keep)
        intact=keep.copy()
        intact[4,4]=False
        cm=np.bincount(y.astype('i')*62+o,minlength=62*62).reshape(62,62)
        np.savetxt(OUT/(name+'_confusion.csv'),cm,fmt='%d',delimiter=',')
        acc=cm.diagonal()/cm.sum(1)
        wrong=cm.copy()
        np.fill_diagonal(wrong,0)
        vs=np.argsort(-wrong.ravel())[:15]
        numbers=[(str(ABC[a]),str(ABC[b]),int(wrong[a,b])) for a,b in zip(*np.unravel_index(vs,wrong.shape))]
        groups={}
        for group,lo,hi in [('digits',0,10),('upper',10,36),('lower',36,62),('letters',10,62)]:
            m=(lo<=y)&(y<hi)
            groups[group]=dict(n=int(m.sum()),correct=int((o[m]==y[m]).sum()),accuracy_pct=pct((o[m]==y[m]).mean()))
        casefold=np.array([ord(k.lower()) for k in ABC])
        clean=o==y
        path=MODELS/(name+('.py' if name in NAMES[:3] else '.bin'))
        stats=dict(bytes=path.stat().st_size,sha256=digest(path),clean_correct=int(clean.sum()),
                   clean_pct=pct(clean.mean()),macro_recall_pct=pct(acc.mean()),
                   right2_pct=pct(scores[4,6]),down3_pct=pct(scores[7,4]),mean_81_pct=pct(hit.mean()),
                   worst_pct=pct(scores[worst]),worst_dy_dx=[int(a)-4 for a in worst],
                   all_positions_correct_pct=pct(hit.all((0,1)).mean()),
                   intact_flips=int(intact_flips.sum()),intact_consistency_pct=pct(1-intact_flips.sum()/intact.sum()),
                   intact_accuracy_pct=pct(hit[intact].mean()),cropped_accuracy_pct=pct(hit[~keep].mean()),
                   original_accuracy_on_cropped_pairs_pct=pct(np.broadcast_to(clean,keep.shape)[~keep].mean()),
                   all_flips=int(changes.sum()),groups=groups,
                   clean_case_only_errors=int(((casefold[o]==casefold[y])&~clean).sum()),
                   clean_casefold_rescore_pct=pct((casefold[o]==casefold[y]).mean()),top_errors=numbers)
        results['models'][name]=stats
        print(name,{k:v for k,v in stats.items() if k not in ('sha256','top_errors')},numbers[:5],flush=True)
        for i,c in enumerate(ABC):
            j=wrong[i].argmax()
            classes.append(dict(model=name,index=i,character=c,n=cm[i].sum(),correct=cm[i,i],
                                recall_pct=pct(acc[i]),top_error=ABC[j],top_error_count=wrong[i,j]))
        for i,j in np.ndindex((9,9)):
            grid.append(dict(model=name,dy=i-4,dx=j-4,n=len(y),correct=hit[i,j].sum(),accuracy_pct=pct(scores[i,j]),
                             intact=keep[i,j].sum(),intact_flips=intact_flips[i,j].sum(),
                             intact_correct=(keep[i,j]&hit[i,j]).sum(),all_flips=changes[i,j].sum()))
    export('positions.csv',grid)
    export('classes.csv',classes)
    (OUT/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf8')
def evaluate(workers=7):
    OUT.mkdir(exist_ok=True)
    m=get_models()
    x,y=load('test')
    x=np.ascontiguousarray(x)
    mass=x.sum((1,2))
    pred=np.zeros((len(NAMES),9,9,len(y)),np.uint8)
    keep=np.zeros((9,9,len(y)),bool)
    positions=sorted(np.ndindex((9,9)),key=lambda t:({(4,4):0,(4,6):1,(7,4):2,(0,0):3}.get(t,4),max(abs(t[0]-4),abs(t[1]-4))))
    rng=np.random.default_rng(6219)
    sample=rng.choice(len(y),64,replace=False)
    programs=[compile((MODELS/(name+'.py')).read_bytes(),name+'.py','exec') for name in NAMES[:3]]
    def runchunk(i):
        b=xx[i:i+128]
        pp[:,i:i+len(b)]=batch(b,m)
    def check():
        small=xx[sample]
        ref=reference(small,m)
        if not np.array_equal(ref,pp[:,sample]):raise AssertionError(('reference',i,j,np.where(ref!=pp[:,sample])))
        for k,program in enumerate(programs):
            env={}
            for ix,image in enumerate(small[:12]):
                env['X']=image
                exec(program,env)
                if env['p']!=ref[k,ix]:raise AssertionError(('literal',k,i,j,ix))
    begin=time.perf_counter()
    checkpoints=ROOT/'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    signature=''.join(digest(p) for p in sorted(MODELS.iterdir()) if p.is_file())
    with ThreadPoolExecutor(workers) as pool:
        for step,(i,j) in enumerate(positions,1):
            cp=checkpoints/f'p{i}{j}.npz'
            pp=pred[:,i,j]
            if cp.exists():
                with np.load(cp,allow_pickle=False) as z:
                    if str(z['signature'])==signature:
                        pp[:]=z['pred']
                        keep[i,j]=z['keep']
                        continue
            xx=shift(x,i-4,j-4)
            keep[i,j]=xx.sum((1,2))==mass
            list(pool.map(runchunk,range(0,len(y),128)))
            check()
            np.savez(cp,signature=signature,pred=pp,keep=keep[i,j])
            if step<=4 or step%4==0 or step==81:
                print(step,'/81',i-4,j-4,'correct',(pp==y).sum(1),'intact',keep[i,j].sum(),
                      'flips',((pp!=pred[:,4,4])&keep[i,j]).sum(1),'seconds',round(time.perf_counter()-begin,1),flush=True)
    np.savez_compressed(OUT/'predictions.npz',labels=y,predictions=pred,intact=keep,models=NAMES)
    summarize(pred,keep,y)
if __name__=='__main__':
    if '--summary' in sys.argv:
        with np.load(OUT/'predictions.npz',allow_pickle=False) as z:
            summarize(z['predictions'],z['intact'],z['labels'])
    else:evaluate(int(sys.argv[1]) if len(sys.argv)>1 else 7)
