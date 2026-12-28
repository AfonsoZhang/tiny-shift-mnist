"""Optional refitting of the frozen architectures. Does not read test images or labels."""
from audit import ROOT, dataset, FILES, np, sha256
from solve import solve
from refine import opt2
import argparse

def features(x,names):
    columns={key:[] for key in names}
    for i in range(0,len(x),320):
        X=x[i:i+320]
        if 'mag153' in names:
            z=np.abs(np.fft.fft2(X))[:,:,np.arange(-7,8)].astype('f')[:,:6,1:13]
            columns['mag153'].append(z.reshape(len(X),-1).copy())
        if not any(k.startswith('phase') for k in names):continue
        im=np.pad(X.astype('f')/255,((0,0),(2,2),(2,2)))
        mass=im.sum((1,2))[:,None,None]
        d=np.stack(np.gradient(im,axis=(1,2)),axis=1)
        h=np.stack(np.gradient(d,axis=(1,2,3)),axis=1)*im[:,None,None]
        a=np.fft.fftn(h,axes=(1,2,3,4)).transpose(0,4,3,1,2)[:,:6,np.arange(-4,5)]
        A=(a/mass[...,None,None]).astype('F')
        B=(np.fft.fft2(im).transpose(0,2,1)[:,:6,np.arange(-4,5)]/mass).astype('F')
        for name in names:
            if name=='mag153':continue
            k=4 if name=='phase339' else 3
            off=1 if name in ('phase299','phase339') else 0
            u,v=np.arange(k)[:,None],np.arange(-2,3)
            phase=np.sign(B[:,1,4,None,None].conj())**u*np.sign(B[:,0,5,None,None].conj())**v
            z=(A[:,u,4+v]*phase[...,None,None])[:,:,:,off:,:]
            z=z.transpose(0,3,4,2,1).reshape(len(X),-1).astype('F')
            columns[name].append(z.real.copy() if name=='phase260' else np.ascontiguousarray(z).view('f'))
    return {k:np.concatenate(v) for k,v in columns.items()}

def train(names):
    x,y=dataset(train=True)
    dest=ROOT/'refit'
    dest.mkdir(exist_ok=True)
    all_f=features(x,names)
    for name,z in all_f.items():
        u,t=z[:50000],y[:50000]
        if name=='mag153':
            code=solve(u,t,num=128,epochs=14,pairs=7)[0]
            code,w,acc=opt2(u,t,code,rounds=320)
        else:
            code=solve(u,t,exp=11,seed=44,num=64,epochs=14,pairs=5)[0]
            code=opt2(u,t,code,rounds=260)[0]
            code,w,acc=opt2(u,t,code,seed=13,rounds=490)
        val=np.mean((z[50000:]@w).argmax(1)==y[50000:])
        # Use only the layout of the frozen script. The previous key is removed.
        prefix,tail=(ROOT/(name+'.py')).read_bytes().split(b"[*b'")
        suffix=tail.split(b"'",1)[1]
        out=prefix+b"[*b'"+code+b"'"+suffix
        (dest/(name+'.py')).write_bytes(out)
        print(name,'train',round(acc,5),'validation',val,'same bytes',sha256(out).hexdigest()==FILES[name],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='*')
    models=p.parse_args().models or list(FILES)
    if set(models)-set(FILES):p.error('Choose from '+str(list(FILES)))
    train(models)
