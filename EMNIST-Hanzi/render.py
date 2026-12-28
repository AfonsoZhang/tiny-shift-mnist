"""CASIA-OLHWDB1.1 POT trajectories -> static handwriting. Remove pen order before learning."""
from pathlib import Path
import struct,zipfile,sys,hashlib,time,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from PIL import Image,ImageDraw
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def charset():
    cs=[i*256+j for i in range(0xb0,0xd8) for j in range(0xa1,0xff) if i*256+j<=0xd7f9]
    assert len(cs)==3755
    return cs
CODES=charset()
CHARS=''.join(k.to_bytes(2,'big').decode('gb2312') for k in CODES)
INDEX={k:i for i,k in enumerate(CODES)}
def one_writer(arg):
    fn,name=arg
    with zipfile.ZipFile(fn) as z:
        data=z.read(name)
    scores=[]
    out=bytearray()
    offset=0
    while offset<len(data):
        n,code,s=struct.unpack_from('<HIH',data,offset)
        end=offset+n
        if n<16 or n%4 or end>len(data) or data[end-4:end]!=b'\xff'*4:
            raise ValueError((name,offset,n))
        if code in INDEX:
            pts=np.frombuffer(data,'<i2',count=(n-12)//2,offset=offset+8).reshape(-1,2)
            stops=np.flatnonzero(pts[:,0]==-1)
            if len(stops)!=s or stops[-1]!=len(pts)-1 or np.any(pts[stops,1]!=0):
                raise ValueError((name,offset,'stroke markers'))
            body=pts[pts[:,0]!=-1]
            if not len(body): raise ValueError('empty trajectory')
            # Original coordinates are on a full page. Use an isotropic scale with fixed
            # top/left padding. Do not center by mass, stretch axes independently or deskew.
            lo=body.min(0)
            span=max(1,int((body.max(0)-lo).max()))
            pt=np.rint((pts.astype('d')-lo)*(63./span)+10.).astype(np.int32).ravel().tolist()
            canvas=Image.new('L',(84,84))
            draw=ImageDraw.Draw(canvas)
            a=0
            for b in stops.tolist():
                if b-a>1:draw.line(pt[2*a:2*b],fill=255,width=4)
                elif b-a==1:
                    u,v=pt[a*2:a*2+2]
                    draw.ellipse((u-1,v-1,u+2,v+2),fill=255)
                a=b+1
            out.extend(canvas.resize((28,28),Image.Resampling.BOX).tobytes())
            scores.append(INDEX[code]+62)
        offset=end
    assert offset==len(data)
    return np.frombuffer(out,'u1').reshape(-1,28,28),np.array(scores,'u2'),int(Path(name).stem)
def run(split):
    fn=DATA/('Pot1.1'+split.title()+'.zip')
    t=time.monotonic()
    with zipfile.ZipFile(fn) as z:
        names=sorted([a for a in z.namelist() if a.endswith('.pot')])
    assert len(names)=={'train':240,'test':60}[split]
    assert len(set(Path(n).stem for n in names))==len(names)
    expected={'train':898573,'test':224559}[split]
    xa=np.lib.format.open_memmap(DATA/(split+'_x.npy'),mode='w+',dtype='u1',shape=(expected,28,28))
    ya=np.zeros(expected,'u2')
    writers=np.zeros(expected,'u2')
    pos=0
    with ProcessPoolExecutor(5) as pool:
        for i,(x,y,w) in enumerate(pool.map(one_writer,[(fn,n) for n in names])):
            if np.any(x.max((1,2))==0):raise ValueError(('blank',w))
            k=pos+len(y)
            xa[pos:k],ya[pos:k],writers[pos:k]=x,y,w
            pos=k
            if i%30==0: print(split,i+1,pos,round(time.monotonic()-t,1),flush=True)
    assert pos==expected and np.array_equal(np.unique(ya),np.arange(62,3817))
    xa.flush()
    np.save(DATA/(split+'_writer.npy'),writers)
    np.save(DATA/(split+'_y.npy'),ya)
    print('completed',split,pos,writers.min(),writers.max(),sha(fn),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    for split in sys.argv[1:] or ('train','test'):run(split)
