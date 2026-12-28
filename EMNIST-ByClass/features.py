"""Feature maps from MNIST-Shift/experiment.py and MNIST-ByteBudget/audit.py."""
import numpy as np
import itertools
def design(k):
    """One unordered zero-sum triple per conjugate pair, excluding DC."""
    grid=list(itertools.product(range(-k,k+1), repeat=2))
    pos=[a for a in grid if a>(0,0)]
    active=set(grid)-{(0,0)}
    triples=[]
    for a,b in itertools.combinations_with_replacement(sorted(active),2):
        c=(-a[0]-b[0], -a[1]-b[1])
        if c not in active or c<b: continue
        if (a,b,c)<tuple((-x,-y) for x,y in (c,b,a)):
            triples.append((a,b,c))
    return np.array(pos),np.array(triples)
def feats(x,k=3,power=.65):
    pos,tri=design(k)
    n=len(pos)+2*len(tri)
    out=np.empty((len(x),n),np.float32)
    for i in range(0,len(x),512):
        f=np.fft.fft2(x[i:i+512].astype(np.float64))
        f/=np.maximum(f[:,0:1,0:1].real.copy(),1.0)
        amp=np.abs(f[:,pos[:,0],pos[:,1]])
        b=np.prod(f[:,tri[:,:,0],tri[:,:,1]],axis=-1)
        b*=np.maximum(1e-15,np.abs(b))**(power-1)
        out[i:i+len(f)]=np.column_stack((amp,b.real,b.imag))
    out[:,:len(pos)]*=.1
    return out

def q8(w,b):
    scale=np.max(np.abs(w),axis=0)/127
    q=np.rint(w/scale).astype(np.int8)
    return q,scale.astype('float32'),b.astype('float32')


def shift(x,dy,dx):
    # Positive dy is down, positive dx is right. Padding is zero. No wrapping.
    ys,xs=max(0,-dy),max(0,-dx)
    yd,xd=max(0,dy),max(0,dx)
    h,w=28-abs(dy),28-abs(dx)
    out=np.zeros_like(x)
    out[:,yd:yd+h,xd:xd+w]=x[:,ys:ys+h,xs:xs+w]
    return out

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


def phase(x):
    z=phase_features(x)[:,:,:,:,:3]
    return np.ascontiguousarray(z).reshape(len(x),-1).view('d')

def amplitude(x):
    return np.abs(np.fft.fft2(x))[:,:6,np.arange(-6,6)].copy().reshape(len(x),72)
