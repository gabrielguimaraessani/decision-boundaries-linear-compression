"""Find two midpoint violations in each mixed box. All solver outputs are proposals only."""
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from sklearn.datasets import load_digits
from concurrent.futures import ProcessPoolExecutor
import argparse,csv
HERE=Path(__file__).resolve().parent
cost=np.r_[np.zeros(128),-1.]
sign=np.array([1.,1.,-1.])
def solve(z,lo,hi,a,b,seed,starts,other,initial):
    w,bias,q,v,d=z
    h=v[:,a]-v[:,b];g0=d[a]-d[b]
    center=(hi+lo)/2;radius=(hi-lo)/2
    W=w*radius[:,None];B=center@w+bias
    labels=[a,a,b]
    if other:
        pair=[(k,e) for k in labels for e in range(10) if e!=k]
        vh=np.array([v[:,k]-v[:,e] for k,e in pair])
        vd=np.array([d[k]-d[e] for k,e in pair])
    def ev(X):
        t=np.vstack((X,X.mean(axis=0)))@W+B
        f=q[:,7];p=0
        for i in range(6,-1,-1):p=p*t+f;f=f*t+q[:,i]
        D=1+t*t
        if other:
            fv=np.repeat(f/D**4,9,axis=0)
            df=np.repeat(p/D**4-8*t*f/D**5,9,axis=0)
            return np.sum(fv*vh,axis=1)+vd,(df*vh)@W.T
        y=(f/D**4)@h+g0
        return y*sign, ((p/D**4-8*t*f/D**5)*h)@W.T*sign[:,None]
    rng=np.random.default_rng(seed)
    best=-np.inf;Y=None
    n=9 if other else 1
    A=np.zeros((3*n,129));A[:,-1]=1.
    t=B;f=q[:,7];p=0;r=0
    for i in range(6,-1,-1):r=r*t+2*p;p=p*t+f;f=f*t+q[:,i]
    D=1+t*t
    H=(W*((r/D**4-(16*p*t+8*f)/D**5+80*t*t*f/D**6)*h))@W.T
    g=((p/D**4-8*t*f/D**5)*h)@W.T
    P=np.eye(64)-np.outer(g,g)/(g@g)
    _,vec=np.linalg.eigh(P@H@P)
    for j in range(starts):
        if j==0:X=(initial-center)/radius
        else:
            u=np.sign(vec[:,-1]) if j==1 else np.sign(rng.normal(size=64))
            X=np.array([u,-u])*.4
        for it,trust in enumerate([1.,1.,.6,.32,.16,.08,.04,.015,.005,.001,.0002,.00004,.000005,0.]):
            s,G=ev(X)
            if s.min()>best: best=float(s.min());Y=X.copy()
            if trust==0:break
            A[:n,:64]=-G[:n]
            A[n:2*n,64:128]=-G[n:2*n]
            A[2*n:,:64]=A[2*n:,64:128]=-.5*G[2*n:]
            ub=s+A[:,:128]@X.ravel()
            bd=np.vstack((np.column_stack((np.maximum(-1,X.ravel()-trust),np.minimum(1,X.ravel()+trust))),[-100,100]))
            sol=linprog(cost,A,ub,bounds=bd,method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            if not sol.success:break
            X=sol.x[:-1].reshape(2,64)
    return np.rint((center+radius*Y)*(1<<38)).astype('int64'),best
def candidate(args):
    j,row,src,u,initial,starts=args
    with np.load(src/'arrays'/(row['model']+'.npz')) as f:
        w,b,q,v,d=[f[k].astype(float) for k in ('W','b','Q','V','d')]
    z=(w/2,b/2,q,v,d)
    r=1/int(row['den'])
    lo,hi=np.maximum(0,u-r),np.minimum(1,u+r)
    first=int(row['first']);second=int(row['second'])
    pts=[];margins=[]
    for k,(a,other) in enumerate(((first,second),(second,first))):
        p,m=solve(z,lo,hi,a,other,7384+j,starts,False,initial[2*k:2*k+2])
        X=np.vstack([p,p.mean(axis=0)])/(1<<38)
        t=X@z[0]+z[1];f=np.polynomial.polynomial.polyval(t,q.T,tensor=False)/(1+t*t)**4@v+d
        if list(f.argmax(1))!=[a,a,other] or (np.sort(f,axis=1)[:,-1]-np.sort(f,axis=1)[:,-2]).min()<m-1e-8:
            p,m=solve(z,lo,hi,a,other,7384+j,starts,True,initial[2*k:2*k+2])
        pts.extend(p);margins.append(m)
    return j,np.array(pts),margins
def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--starts',type=int,default=2);p.add_argument('--workers',type=int,default=3);p.add_argument('--out',type=Path,default=HERE);args=p.parse_args()
    src=args.source;out=args.out;out.mkdir(exist_ok=True,parents=True)
    rows=list(csv.DictReader((src/'results'/'crossings.csv').open()))
    x=load_digits().data/16;prev=np.load(src/'midlower/chords.npy')/(1<<38)
    start=perf_counter()
    par=[(j,r,src,x[int(r['digits_index'])],prev[j],args.starts) for j,r in enumerate(rows)]
    pts=[];margins=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for j,P,M in pool.map(candidate,par):
            pts.append(P);margins.append(M)
            if (j+1)%40==0 or j==len(rows)-1:
                a=np.array(margins).min(1)
                print(j+1,np.quantile(a,[0,.25,.5,.75,1]),'positive',sum(a>0),'time',round(perf_counter()-start,2),flush=True)
                np.save(out/'chords.npy',np.array(pts))
                np.save(out/'proposal_bounds.npy',np.array(margins))
if __name__=='__main__':main()
