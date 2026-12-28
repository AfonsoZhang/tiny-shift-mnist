"""Batched evaluation using only the spatial frequencies needed by the five models."""
import numpy as np
from data_io import MODELS
from features import design,phase,amplitude,feats
from search import LAYOUT

NAMES=['mag153','phase299','phase358','phase','bispectrum']
def compact(name):
    source=(MODELS/(name+'.py')).read_bytes()
    pre,suf=LAYOUT[name]
    if not (source.startswith(pre) and source.endswith(suf) and len(source)==int(name[-3:])):
        raise ValueError('Invalid model program')
    code=source[len(pre):-len(suf)]
    if not all(32<=v<127 and v not in (39,92) for v in code):raise ValueError('Invalid key')
    return (np.array(list(code),dtype=np.int64)[:,None]**np.arange(11,73)).astype('d')
def head(name,n):
    buf=(MODELS/(name+'.bin')).read_bytes()
    if len(buf)!=n*62+496:raise ValueError('Bad head')
    w=np.frombuffer(buf,np.int8,count=n*62).astype('f').reshape(n,62)
    s,b=np.frombuffer(buf,'<f4',offset=n*62).reshape(2,62)
    return w,s,b
def get_models():
    return [compact(x) for x in NAMES[:3]]+[head('phase',180),head('bispectrum',632)]
def qpred(f,model):
    w,s,b=model
    return ((f@w)*s+b).argmax(1)
def classify(m,g,a,b,mass):
    g2=g.astype('f')
    g2/=mass.clip(min=1)[:,None]
    return np.array([(a@m[0]).argmax(1),(g[:,60:]@m[1]).argmax(1),(g@m[2]).argmax(1),
                     qpred(g2,m[3]),qpred(b,m[4])],dtype='u1')

# Only a 5 x 3 subset of the 32 x 32 spatial frequencies enters phase358 and phase299.
yy,xx=np.indices((28,28)).reshape(2,-1)+2
J,I=np.mgrid[-2:3,:3]
WAV=np.ascontiguousarray(np.exp((-2j*np.pi/32)*(xx[:,None]*I.ravel()+yy[:,None]*J.ravel()))).view('d')
def shortphase(x):
    n=len(x)
    xp=np.pad(x,((0,0),(2,2),(2,2)))
    def r(i,j):return xp[:,2+i:30+i,2+j:30+j]
    # Equivalent to the five planes in phase_features, processed separately to fit CPU cache.
    spec=np.empty((n,5,5,3),dtype='D')
    def project(k,q):
        spec[:,k]=(q.reshape(n,784)@WAV).view('D').reshape(n,5,3)
    project(0,(r(0,1)-r(0,-1)-r(1,0)+r(-1,0))*(x*.5))
    project(1,(r(2,0)+r(-2,0)-2*x)*(x*.25))
    project(2,(r(0,2)+r(0,-2)-2*x)*(x*.25))
    project(3,(r(1,1)-r(-1,1)-r(1,-1)+r(-1,-1))*(x*.25))
    project(4,x)
    a,b=np.sign(spec[:,4,2,1]),np.sign(spec[:,4,3,0])
    if not np.all(abs(a*b)>.99):raise ValueError('Degenerate phase reference')
    s=spec[:,[0,0,1,3,3,2]].reshape(-1,3,2,5,3)
    z=np.fft.fftn(s,axes=(1,2))/(a[:,None,None]**I*b[:,None,None]**J)[:,None,None]
    return np.ascontiguousarray(z).reshape(n,90).view('d')

POS,TRI=design(4)
MID=np.arange(-6,6)
def spectra(x):
    f=np.fft.fft2(x)
    m=f[:,0,0].real.copy()
    a=np.abs(f[:,:6,MID]).reshape(len(x),72)
    t=f[:,np.arange(-4,5)[:,None],np.arange(-4,5)].transpose(1,2,0).copy()
    t/=np.maximum(m,1.)
    amp=np.abs(t[POS[:,0]+4,POS[:,1]+4])
    y0,y1,y2=TRI[:,:,0].T+4
    x0,x1,x2=TRI[:,:,1].T+4
    b=t[y0,x0]*t[y1,x1]*t[y2,x2]
    b*=np.maximum(1e-15,np.abs(b))**(.65-1)
    v=np.empty((len(x),632),'f')
    v[:,:40]=amp.T
    v[:,:40]*=.1
    v[:,40:336]=b.real.T
    v[:,336:]=b.imag.T
    return a,v,m
def batch(x,m):
    t=x.astype('d',order='C')
    a,b,mass=spectra(t)
    return classify(m,shortphase(t),a,b,mass)
def reference(x,m):
    return classify(m,phase(x),amplitude(x),feats(x,4),x.sum((1,2)))
