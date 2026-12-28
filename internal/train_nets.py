"""Train new ReLU multilayer networks on a split unused by any student fit."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from concurrent.futures import ProcessPoolExecutor
import warnings
from sklearn.exceptions import ConvergenceWarning
import time
root=Path(__file__).resolve().parent
def dataset():
    d=load_digits()
    return np.ascontiguousarray(d.data/16,dtype='float32'),d.target
def split():
    x,y=dataset()
    a,te=train_test_split(np.arange(len(y)),test_size=360,stratify=y,random_state=31109)
    tr,va=train_test_split(a,test_size=360,stratify=y[a],random_state=31110)
    assert np.array_equal(np.sort(np.r_[tr,va,te]),np.arange(len(y)))
    return x,y,tr,va,te
def act(x):return np.maximum(x,0)
def loadnet(file):
    with np.load(file) as p:return [p[k] for k in 'w1 b1 w2 b2 w3 b3 w4 b4'.split()]
def layers(x,net):
    w,b,u,c,v,d,a,f=net
    h=act(x@w+b);target=act(h@u+c)@v+d
    return h,target,act(target)@a+f
def fit(t):
    width,seed=t
    x,y,tr,va,te=split()
    name='net_%04d_%d'%(width,seed)
    model=MLPClassifier(hidden_layer_sizes=(128,width,128),activation='relu',solver='adam',alpha=.001,
        batch_size=96,learning_rate_init=.002,max_iter=50,n_iter_no_change=100,random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        model.fit(x[tr],y[tr])
    assert model.n_iter_==50
    data={}
    for i,(a,b) in enumerate(zip(model.coefs_,model.intercepts_),1):
        data['w'+str(i)]=a.astype('float32');data['b'+str(i)]=b.astype('float32')
    f=root/'teachers'/(name+'.npz');np.savez(f,**data)
    h,Y,z=layers(x[va],loadnet(f))
    assert np.array_equal(model.predict(x[va]),z.argmax(1))
    print(name, 'val',sum(z.argmax(1)==y[va]),'of',len(va),flush=True)
if __name__=='__main__':
    _,_,tr,va,te=split()
    (root/'teachers').mkdir(exist_ok=True)
    np.savez(root/'split.npz',fit=tr,validation=va,test=te)
    ts=[(w,s) for w in [256,512,1024] for s in [11,29,47,71,97]]
    with ProcessPoolExecutor(3) as pool:list(pool.map(fit,ts))
