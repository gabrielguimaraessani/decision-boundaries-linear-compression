"""Find real dual direction candidates. Only verify.py establishes a claim."""
from pathlib import Path
import numpy as np, scipy.optimize as so, sys
BASE=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else BASE.parent/'residual'
def propose(f):
    A=np.load(f)['W'].astype(float)
    n=A.shape[1]
    mult=np.full(n,2**24,dtype=np.int64)
    for iteration in range(8):
        W=A*mult/(2**24)
        out=[]
        if n<=64: D=np.linalg.pinv(W);out=[0]*n
        else:
            D=[]
            for i in range(n):
                vec=W[:,i]
                b=np.delete(W,i,axis=1).T
                opt=so.linprog([0.]*64+[1.],np.column_stack([np.r_[b,-b],-np.ones(2*(n-1))]),np.zeros(2*(n-1)),np.array([np.r_[vec,0]]),[1.],bounds=(None,None),method='highs')
                assert opt.success
                out.append(opt.fun);D.append(opt.x[:-1])
        print(f.stem,iteration,max(out),flush=True)
        if max(out)<0.19999:
            return f.stem,mult,np.rint(np.asarray(D)*2**32).astype(np.int64)
        mult=np.rint(mult*np.maximum(np.array(out),.05)/np.mean(out)).astype(np.int64)
    raise ValueError(f)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    result={}
    with ProcessPoolExecutor(4) as p:
        for tag,mu,D in p.map(propose,sorted((src/'arrays').glob('base_*.npz'))):
            result[tag+'_mult']=mu;result[tag+'_dual']=D
    np.savez_compressed(BASE/'dual.npz',**result)
