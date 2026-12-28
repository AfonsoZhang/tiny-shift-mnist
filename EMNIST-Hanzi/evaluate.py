"""Full clean test and a pre-specified stratified 9x9 robustness panel."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from dataset import *
from compact import LAYOUT
from features import shift,amplitude
from collections import Counter
import csv,platform
NAMES=['mag154','phase301','phase360','g','b']
GROUPS={'all':(0,C),'hanzi':(62,C),'emnist':(0,62),'digits':(0,10),'uppercase':(10,36),'lowercase':(36,62)}
def read_model(name):
    if name in LAYOUT:
        code=(MODELS/(name+'.py')).read_bytes()
        p,s,e=LAYOUT[name]
        assert code.startswith(p) and code.endswith(s) and len(code)==int(name[-3:])
        key=code[len(p):-len(s)]
        assert all(32<=v<127 and v not in (39,92) for v in key)
        return (np.array(list(key),'i8')[:,None]**np.arange(e,e+C)).astype('d')
    d={'g':180,'b':632}[name]
    data=(MODELS/(name+'.bin')).read_bytes()
    assert len(data)==(d+8)*C
    w=np.frombuffer(data,dtype='i1',count=d*C).reshape(d,C).astype('f')
    s,b=np.frombuffer(data,dtype='<f4',offset=d*C).reshape(2,C)
    return w,s,b
def model_path(n):
    return MODELS/(n+('.py' if n in LAYOUT else '.bin'))
def sample(y):
    rng=np.random.default_rng(3817)
    cells=np.split(np.argsort(y,kind='stable'),np.bincount(y).cumsum()[:-1])
    # Select three per Chinese character and about 5 percent per Latin/digit label.
    return np.sort(np.concatenate([rng.choice(v,3 if i>=62 else round(len(v)*.05),replace=False) for i,v in enumerate(cells)]))
def qpred(f,m):
    w,s,b=m
    t=f@w
    t*=s
    t+=b
    return t.argmax(1)
def classify(x,models,slow=False):
    t=x.astype('d',order='C')
    if slow:
        a=amplitude(t)
        b=feats(t,4)
        g=phase(t)
        mass=t.sum((1,2))
    else:
        a,b,mass=spectra(t)
        g=shortphase(t)
    m=mass.clip(min=1)
    f=g.astype('f')
    f/=m[:,None]
    return np.array([(a@models[0]).argmax(1),(g[:,60:]@models[1]).argmax(1),
                     (g@models[2]).argmax(1),qpred(f,models[3]),qpred(b,models[4])],dtype='u2')
def predict(x,models,pool):
    out=np.empty((len(NAMES),len(x)),dtype='u2')
    def task(i):
        q=classify(x[i:i+384],models)
        out[:,i:i+q.shape[1]]=q
    list(pool.map(task,range(0,len(x),384)))
    return out
def pct(a):
    return round(float(a)*100,6)
def to_csv(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def byclass(y,q,name):
    count=np.bincount(y,minlength=C)
    good=np.bincount(y[q==y],minlength=C)
    errors=[Counter() for _ in ABC]
    for a,b in zip(y[q!=y],q[q!=y]):errors[a][int(b)]+=1
    rows=[]
    for i,c in enumerate(ABC):
        j,n=errors[i].most_common(1)[0] if errors[i] else (i,0)
        rows.append(dict(model=name,id=i,label=c,n=count[i],correct=good[i],recall=pct(good[i]/count[i]),
                         top_mistake=ABC[j] if n else '',mistakes=n))
    return rows
def summarize(y,clean,ids,grid,keep):
    ky=y[ids]
    ok=keep.copy()
    ok[4,4]=False
    summary={'classes':len(ABC),'train':len(labels('train')),'test':len(y),'panel':len(ids),
             'intact_pairs':int(ok.sum()),'python':platform.python_version(),'numpy':np.__version__,
             'seed':3817,'models':{}}
    classes=[]
    positions=[]
    for name,o,p in zip(NAMES,clean,grid):
        assert np.array_equal(o[ids],p[4,4])
        classes+=byclass(y,o,name)
        path=model_path(name)
        md=dict(bytes=path.stat().st_size,sha256=sha(path),groups={})
        for grp,(lo,hi) in GROUPS.items():
            ii=(lo<=y)&(y<hi)
            m=(lo<=ky)&(ky<hi)
            cleanhit=(y[ii]==o[ii])
            total=np.bincount(y[ii]-lo,minlength=hi-lo)
            right=np.bincount(y[ii][cleanhit]-lo,minlength=hi-lo)
            sub=p[:,:,m]
            valid=ok[:,:,m]
            match=sub==ky[m]
            flips=sub!=sub[4,4]
            rate=match.mean(2)
            worst=[int(i)-4 for i in np.unravel_index(rate.argmin(),rate.shape)]
            a=dict(n=int(ii.sum()),correct=int(cleanhit.sum()),clean_pct=pct(cleanhit.mean()),
               macro_pct=pct((right/total).mean()),zero_recall=int((right==0).sum()),
               panel=int(m.sum()),panel_clean_pct=pct(rate[4,4]),mean81_pct=pct(rate.mean()),
               worst_pct=pct(rate.min()),worst_dy_dx=worst,intact_pairs=int(valid.sum()),
               intact_flips=int((flips&valid).sum()),all_flips=int(flips.sum()),all_correct_pct=pct(match.all((0,1)).mean()))
            md['groups'][grp]=a
            if grp in ('all','hanzi','emnist'):
                for i,j in np.ndindex((9,9)):
                    positions.append(dict(model=name,group=grp,dy=i-4,dx=j-4,n=m.sum(),correct=match[i,j].sum(),
                                      accuracy_pct=pct(rate[i,j]),intact=keep[i,j,m].sum(),
                                      changed_intact=(valid[i,j]&flips[i,j]).sum(),changed=flips[i,j].sum()))
        md['hanzi_as_emnist']=int(((y>=62)&(o<62)).sum())
        md['emnist_as_hanzi']=int(((y<62)&(o>=62)).sum())
        pairs=Counter((ABC[i],ABC[j]) for i,j in zip(y,o) if i>=62 and j!=i)
        md['top_hanzi_confusions']=[(a,b,n) for (a,b),n in pairs.most_common(10)]
        print(name,md['groups']['all'],md['groups']['hanzi'],flush=True)
        summary['models'][name]=md
    to_csv('positions',positions)
    to_csv('classes',classes)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
def run():
    t=time.monotonic()
    x,y=load('test')
    assert len(x)==340882 and len(y)==len(x)
    ids=sample(y)
    np.save(OUT/'sample_ids.npy',ids)
    models=[read_model(name) for name in NAMES]
    programs=[compile(model_path(n).read_bytes(),n,'exec') for n in NAMES[:3]]
    with ThreadPoolExecutor(6) as pool:
        clean=predict(x,models,pool)
        print('clean',len(y),'panel',len(ids),'correct',(clean==y).sum(1),
              'hanzi',(clean[:,y>=62]==y[y>=62]).sum(1),'elapsed',round(time.monotonic()-t,1),flush=True)
        np.savez_compressed(OUT/'clean.npz',labels=y,pred=clean,models=NAMES)
        x=x[ids]
        mass=x.sum((1,2))
        keep=np.empty((9,9,len(x)),bool)
        grid=np.empty((len(NAMES),9,9,len(x)),'u2')
        order=sorted(np.ndindex((9,9)),key=lambda x:(max(abs(x[0]-4),abs(x[1]-4)),x))
        rng=np.random.default_rng(928)
        for step,(i,j) in enumerate(order,1):
            xx=shift(x,i-4,j-4)
            keep[i,j]=xx.sum((1,2))==mass
            pp=predict(xx,models,pool)
            grid[:,i,j]=pp
            check=rng.choice(len(x),32,replace=False)
            assert np.array_equal(classify(xx[check],models,True),pp[:,check]),(i,j,'reference')
            for k,program in enumerate(programs):
                env={}
                for ix in check[:3]:
                    env['X']=xx[ix]
                    exec(program,env)
                    assert env['p']==pp[k,ix],(i,j,k,ix,env['p'],pp[k,ix])
            if step==1 or step%8==0 or step==81:
                print(step,'/81',round(time.monotonic()-t,1),'intact changes',
                      ((pp!=clean[:,ids])&keep[i,j]).sum(1),flush=True)
    np.savez_compressed(OUT/'panel.npz',pred=grid,keep=keep,ids=ids)
    summarize(y,clean,ids,grid,keep)
if __name__=='__main__':run()
