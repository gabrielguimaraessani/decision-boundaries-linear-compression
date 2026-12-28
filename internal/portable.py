"""Evaluate a refined model using NumPy. No teacher weights, lookup table or compiler."""
from pathlib import Path
import numpy as np
MODEL_DIR=Path(__file__).resolve().parent/'refined'
def load_weights(path):
    buf=np.fromfile(path,dtype='<f4')
    if buf.nbytes!=75912 or not np.isfinite(buf).all():
        raise ValueError('Expected 18,978 finite little-endian binary32 coefficients.')
    shapes=((64,128),(128,),(128,24),(24,),(24,128),(24,128),(128,),(128,10),(10,))
    parts=np.split(buf,np.cumsum([int(np.prod(s)) for s in shapes])[:-1])
    return tuple(x.reshape(s) for s,x in zip(shapes,parts))
def predict(x,params):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim==1:x=x[None]
    if x.ndim!=2 or x.shape[1]!=64 or not np.isfinite(x).all() or (x<0).any() or (x>1).any():
        raise ValueError('Expected n by 64 finite normalized pixel inputs from 0 to 1.')
    W,b,P,q,U,C,c,V,d=params
    h=np.maximum(x@W+b,0)
    z=h@P+q
    t=z@U+(z*z)@C+c
    return (np.maximum(t,0)@V+d).argmax(1)
def demo():
    from sklearn.datasets import load_digits
    ds=load_digits()
    ids=np.load(MODEL_DIR/'test.npy',allow_pickle=False)
    x=ds.data[ids]/16
    count=0
    models=sorted(MODEL_DIR.glob('net*.bin'))
    for path in models:
        pred=predict(x,load_weights(path))
        correct=int(sum(pred==ds.target[ids]));count+=correct
        print(path.stem,correct,'/',len(ids))
    print('Correct predictions across models',count,'/',len(ids)*len(models))
    return count,len(ids)*len(models)
if __name__=='__main__':demo()
