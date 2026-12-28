"""Run the complete embedded-weight programs, one image at a time, on the original test split."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from data_io import *
from inference import NAMES,get_models
import time,json
def check():
    get_models()  # validate the byte templates and keys before executing
    x,y=load('test')
    x=np.ascontiguousarray(x)
    if (OUT/'predictions.npz').exists():
        with np.load(OUT/'predictions.npz',allow_pickle=False) as z:
            expected=z['predictions'][:3,4,4]
    else:
        with np.load(ROOT/'checkpoints'/'p44.npz',allow_pickle=False) as z:
            expected=z['pred'][:3]
    result={}
    raw=np.empty_like(expected)
    for j,name in enumerate(NAMES[:3]):
        start=time.perf_counter()
        path=MODELS/(name+'.py')
        code=compile(path.read_bytes(),name+'.py','exec')
        env={}
        for i,image in enumerate(x):
            env['X']=image
            exec(code,env)
            raw[j,i]=env['p']
        mismatches=int((raw[j]!=expected[j]).sum())
        result[name]=dict(checked=len(y),correct=int((raw[j]==y).sum()),disagreements=mismatches,sha256=digest(path))
        print(name,result[name],time.perf_counter()-start,flush=True)
        if mismatches: raise ValueError('Inconsistent predictions')
    np.save(OUT/'literal.npy',raw)
    (OUT/'literal.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':check()
