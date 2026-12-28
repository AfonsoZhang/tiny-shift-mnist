from audit import *

def main():
    start=time.perf_counter()
    x,y=dataset()
    OUT.mkdir(exist_ok=True)
    total=x.sum((1,2))
    subset=np.random.default_rng(818).choice(len(y),16,replace=False)
    def one(pos):
        dy,dx=pos
        m=shift(x,dy,dx)
        keep=m.sum((1,2))==total
        p=batch(m)
        for i in range(len(FILES)):
            if not np.array_equal(literal(i,m[subset]),p[i,subset]):
                raise ValueError((pos,i,'Literal and batch disagree'))
        return dy,dx,p,keep

    pos=sorted(((y,x) for y in range(-4,5) for x in range(-4,5)),
               key=lambda t:max(map(abs,t)))
    preds=np.empty((len(FILES),9,9,len(y)),np.uint8)
    keeps=np.empty((9,9,len(y)),bool)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for tick,(dy,dx,p,keep) in enumerate(pool.map(one,pos)):
            preds[:,dy+4,dx+4]=p
            keeps[dy+4,dx+4]=keep
            if tick%10==0:print(tick+1,dy,dx,(p==y).sum(1),round(time.perf_counter()-start,2),flush=True)
    np.savez_compressed(OUT/'grid.npz',models=list(FILES),labels=y,predictions=preds,intact=keeps)
    summarize(preds,keeps,y)

def summarize(preds,keeps,y):
    out={'numpy':np.__version__,'python':platform.python_version(),'n':len(y),'models':{}}
    mask=keeps.copy()
    mask[4,4]=False
    with (OUT/'positions.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['file','dy','dx','correct','total','no_foreground_lost','prediction_changes_when_intact'])
        for m,name in enumerate(FILES):
            p=preds[m]
            good=(p==y)
            scores=good.sum(2)
            origin=p[4,4]
            changes=((p!=origin)&mask).sum(2)
            worst=np.unravel_index(scores.argmin(),scores.shape)
            data={'bytes':(ROOT/(name+'.py')).stat().st_size,'key_bytes':keys[m],'sha256':FILES[name],
                  'clean_correct':int(scores[4,4]),'right2':int(scores[4,6]),'down3':int(scores[7,4]),
                  'mean_pct':round(float(good.mean()*100),5),'worst_correct':int(scores.min()),
                  'worst_dy_dx':[int(i)-4 for i in worst],'correct_at_all':int(good.all((0,1)).sum()),
                  'intact_pairs':int(mask.sum()),'intact_changes':int(changes.sum())}
            out['models'][name]=data
            print(name,data,flush=True)
            for i in range(9):
                for j in range(9):
                    wr.writerow([name+'.py',i-4,j-4,scores[i,j],len(y),keeps[i,j].sum(),changes[i,j]])
    (OUT/'metrics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')

if __name__=='__main__':main()
