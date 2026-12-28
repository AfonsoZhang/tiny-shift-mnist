from audit import *
def do(task):
    name,list_idx=task
    p=literal(list_idx,x)
    print(name,'source accuracy',int((p==y).sum()),'of',len(y),'sec',round(time.time()-start,1),flush=True)
    return p
if __name__=="__main__":
    start=time.time()
    x,y=dataset()
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        ans=np.asarray(list(pool.map(do,zip(FILES,range(len(FILES))))))
    assert np.array_equal(ans,batch(x))
    np.save(OUT/'literal.npy',ans,allow_pickle=False)
    print('All literal test predictions match.',flush=True)
