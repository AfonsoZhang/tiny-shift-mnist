"""Validate and unpack the original NIST EMNIST ByClass split. No network access needed."""
from pathlib import Path
import gzip,struct,hashlib,zipfile,sys,shutil,string
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
MODELS=ROOT/'models'
OUT=ROOT/'run'
ABC=string.digits+string.ascii_uppercase+string.ascii_lowercase
NCLASS=len(ABC)
PRE='emnist-byclass-'
CHECK={
 'train-images-idx3-ubyte.gz':'9e21987f03a6eb8b870187e785883ddad96947299587908f1a7ec2ca0f4be5f0',
 'train-labels-idx1-ubyte.gz':'f7ef403d48dc18a89dae0d83d11ee69cecb6e1c12c3a961d03712e495c02a8fa',
 'test-images-idx3-ubyte.gz':'5ec835bd5d5b1a66378a132e727fef20fe994b3cc666899befcca5ac766f50cd',
 'test-labels-idx1-ubyte.gz':'501e305eeeacb093b162592d80e8a2632040872360fa6d85cfcb2200d91ca92a'}
COUNT={'train':697932,'test':116323}

def digest(p):
    with p.open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()

def unpack(file):
    DATA.mkdir(exist_ok=True)
    with zipfile.ZipFile(file) as z:
        for suffix in [*CHECK,'mapping.txt']:
            name=PRE+suffix
            info=z.getinfo('gzip/'+name)
            if not (0<info.file_size<180_000_000): raise ValueError(name)
            path=DATA/name
            if not path.exists():
                with z.open(info) as src, path.open('xb') as dst:
                    shutil.copyfileobj(src,dst)
            print(name,path.stat().st_size,digest(path),flush=True)
            if suffix in CHECK and digest(path)!=CHECK[suffix]:raise ValueError(name)
    if (DATA/(PRE+'mapping.txt')).read_text().split()!=[str(x) for i,c in enumerate(ABC) for x in (i,ord(c))]:
        raise ValueError('Incorrect mapping')

def read(split,images):
    n=COUNT[split]
    suffix=split+('-images-idx3-ubyte.gz' if images else '-labels-idx1-ubyte.gz')
    path=DATA/(PRE+suffix)
    if digest(path)!=CHECK[suffix]:raise ValueError('SHA256 mismatch '+suffix)
    size=(n,28,28) if images else (n,)
    hdr=struct.pack('>'+'I'*(len(size)+1),2048+len(size),*size)
    x=np.empty(size,np.uint8)
    with gzip.open(path,'rb') as src:
        if src.read(len(hdr))!=hdr: raise ValueError('IDX header '+suffix)
        for i in range(0,n,8192):
            block=x[i:i+8192]
            if src.readinto(block)!=block.nbytes:raise ValueError('Truncated '+suffix)
        if src.read(1): raise ValueError('Trailing data '+suffix)
    if not images and not np.array_equal(np.unique(x),np.arange(NCLASS)):raise ValueError('Labels')
    # EMNIST stores transposed images. This restores upright orientation, with no recentering.
    return x.transpose(0,2,1) if images else x
def load(split):
    return read(split,True),read(split,False)
if __name__=='__main__':
    if len(sys.argv)>1:unpack(Path(sys.argv[1]))
    for split in COUNT:
        x,y=load(split)
        print(split,x.shape,y.shape,np.bincount(y),flush=True)
        del x,y
