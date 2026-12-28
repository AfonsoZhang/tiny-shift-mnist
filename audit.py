"""Offline checks of complete ASCII programs. Python 3.12, 64-bit NumPy 2.x."""
from pathlib import Path
from download import CHECKSUMS
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
import csv, json, gzip, sys, platform, time
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'run'
REFERENCE=ROOT/'results'
FILES={
 'mag153':'5381346127c6873f4145f8b771a57ab586c05d1bef08e0c48a3287f6c92433e7',
 'phase260':'1246c5730b621a38e27a59f506cd1128da2ca35b8cc5a9b5ae61ebe196793a71',
 'phase299':'8ac6aa24ba4c247a33e3b89325b5b1b09dcbd8f30b245f3f8b7e3e39c8a15708',
 'phase339':'212ab64dbded03f55a78dc6a84b4eacd6ce5f5b445818626b1a49fa8108eef5f',
 'phase358':'0b54643433bf42dcdebb04acf0c3b0d0cb2ee922249c3fb4d9910f956073b707'}
def dataset(train=False):
    prefix = "train-" if train else "t10k-"
    def get(s, offset):
        name = prefix + s + "-ubyte.gz"
        z = (ROOT / "data" / name).read_bytes()
        if sha256(z).hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"MNIST hash mismatch for {name}")
        return np.frombuffer(gzip.decompress(z), np.uint8, offset=offset)
    return get("images-idx3", 16).reshape(-1,28,28), get("labels-idx1", 8)

sources=[]
weights=[]
keys=[]
for name,digest in FILES.items():
    s=(ROOT/(name+'.py')).read_bytes()
    if sha256(s).hexdigest()!=digest or not s.isascii():
        raise ValueError('Source changed: '+name)
    key=s.split(b"[*b'")[1].split(b"'")[0]
    keys.append(len(key))
    weights.append(([*key]**np.c_[11:21]).T.astype('d'))
    sources.append(compile(s,name+'.py','exec'))

def literal(which,x):
    code=sources[which]
    y=np.zeros(len(x),np.uint8)
    ns={}
    for i,m in enumerate(x):
        ns['X']=m
        exec(code,ns)
        y[i]=ns['p']
    return y

def shift(x,dy,dx):
    y=np.zeros_like(x)
    y[:,max(dy,0):28+min(dy,0),max(dx,0):28+min(dx,0)]=x[:,max(-dy,0):28-max(dy,0),max(-dx,0):28-max(dx,0)]
    return y

# Evaluate just the 5 x 4 spatial DFT bins actually used for the phase models.
Y,X=np.indices((28,28)).reshape(2,-1)+2
J,I=np.mgrid[-2:3,:4]
waves=np.exp((-2j*np.pi/32)*(X[:,None]*I.ravel()+Y[:,None]*J.ravel()))
waves=np.ascontiguousarray(waves).view('d')
def phase_features(img):
    # At nonzero pixels, two zeros of padding make both nested derivatives central.
    x=img.astype('d')
    xp=np.pad(x,((0,0),(2,2),(2,2)))
    def r(i,j):return xp[:,2+i:30+i,2+j:30+j]
    delta=(r(0,1)-r(0,-1)-r(1,0)+r(-1,0))*.5
    yy=(r(2,0)+r(-2,0)-2*x)*.25
    xx=(r(0,2)+r(0,-2)-2*x)*.25
    xy=(r(1,1)-r(-1,1)-r(1,-1)+r(-1,-1))*.25
    planes=np.stack((delta*x,yy*x,xx*x,xy*x,x),1)
    spec=(planes.reshape(-1,784)@waves).view('D').reshape(-1,5,5,4)
    a,b=np.sign(spec[:,4,2,1]),np.sign(spec[:,4,3,0])
    if not np.all(np.isfinite(a*b)&(abs(a*b)>.99)):
        raise ValueError('Degenerate phase reference')
    s=spec[:,[0,0,1,3,3,2]].reshape(-1,3,2,5,4)
    z=np.fft.fftn(s,axes=(1,2))/(a[:,None,None]**I*b[:,None,None]**J)[:,None,None]
    return z

def batch(x):
    ans=np.empty((len(FILES),len(x)),np.uint8)
    for i in range(0,len(x),192):
        m=x[i:i+192]
        z=phase_features(m)
        def flat(t):return np.ascontiguousarray(t).reshape(len(m),-1)
        f0=np.abs(np.fft.fft2(m))[:,:6,np.arange(-6,6)]
        feats=[flat(f0),flat(z[:,:,:,:,:3].real),flat(z[:,1:,:,:,:3]).view('d'),
               flat(z[:,1:]).view('d'),flat(z[:,:,:,:,:3]).view('d')]
        for a,(f,w) in enumerate(zip(feats,weights)):
            ans[a,i:i+len(m)]=(f@w).argmax(1)
    return ans
