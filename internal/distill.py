"""Data-dependent replacement of two dense maps and their intervening ReLU."""
from train_nets import *
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
import sys
RANKS=(12,24,48)
FAMILIES=('linear','square','rational','hinge','relu')
def phi(a,f):
    if f=='square':return a*a,2*a
    if f=='rational':
        z=1/(1+a*a);return 1-z,2*a*z*z
    if f=='hinge':return abs(a),np.sign(a)
    if f=='relu':return act(a),a>0
    raise ValueError
def evaluate(h,student,form):
    P,q,U,C,b=student
    g=h@P+q
    if form=='linear':return g@U+b
    if form=='relu':return act(g)@C+b
    return g@U+phi(g,form)[0]@C+b
def solve(x,y,r,family,Ainit,maxiter=80):
    # Small shared projection and either two features per direction or one ReLU.
    D=x.shape[1];M=y.shape[1];n=len(y)
    r=3*r//2 if family=='relu' else r
    A=Ainit[:,:r].copy()
    a=x@A;bias=np.zeros((1,r))
    if family=='relu':
        # Favor an initially nearly linear response, then allow individual bends.
        bias+=1.3*a.std(0)
    feats=phi(a+bias,family)[0]
    phi_in=feats if family=='relu' else np.concatenate([a,feats],axis=1)
    b0=phi_in.mean(0)
    x0=phi_in-b0
    G=np.linalg.solve(x0.T@x0+.2*np.eye(x0.shape[1]),x0.T@y)
    out_bias=-b0[None]@G
    # For square profiles the latent offsets are redundant.
    params=[A,bias,G,out_bias]
    shapes=[w.shape for w in params]
    splits=np.cumsum([w.size for w in params])[:-1]
    def unpack(p):return [v.reshape(s) for s,v in zip(shapes,np.split(p,splits))]
    def pack(p):return np.concatenate([v.ravel() for v in p])
    def fun(p):
        A,b,G,m=unpack(p)
        z=x@A+b
        y0,der=phi(z,family)
        if family=='relu':
            H=y0
        else:H=np.concatenate([z,y0],axis=1)
        error=H@G+m-y
        if family=='relu':t=(error@G.T)*der
        else:t=error@G[:r].T+(error@G[r:].T)*der
        grad=pack([x.T@t,t.sum(0,keepdims=True),H.T@error,error.sum(0,keepdims=True)])
        return (np.sum(error**2)+.35*np.sum(p**2))/(2*n),(grad+.35*p)/n
    sol=minimize(fun,pack(params),jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'maxcor':7,'ftol':1e-11,'gtol':1.e-8})
    assert np.isfinite(sol.fun)
    A,b,G,m=unpack(sol.x)
    if family=='relu':return A,b.ravel(),G[:0],G,m.ravel(),sol.nit
    return A,b.ravel(),G[:r],G[r:],m.ravel(),sol.nit
def prep(H,Y):
    hbar=H.mean(0);ybar=Y.mean(0)
    H=H-hbar;Y=Y-ybar;ys=np.sqrt(np.mean(Y**2))
    Y=Y/ys
    u,s,v=np.linalg.svd(H,full_matrices=False)
    transform=v.T*(np.sqrt(len(H))/np.sqrt(s*s+1))
    X=H@transform
    # Reduced-rank regression on the centered and ridge-whitened coordinates.
    B=X.T@Y/len(Y)
    L,T,R=np.linalg.svd(B,full_matrices=False)
    return X,Y,L,T,R,transform,hbar,ys,ybar
def make(p,r,form,maxiter=80):
    X,Y,L,T,R,T0,hbar,ys,ybar=p
    if form=='linear':
        k=3*r//2
        A=L[:,:k];m=np.zeros(k);U=T[:k,None]*R[:k];C=U[:0]
        d=np.zeros(len(ybar));iters=0
    else:A,m,U,C,d,iters=solve(X,Y,r,form,L,maxiter)
    P=T0@A
    return [np.ascontiguousarray(w,dtype=np.float32) for w in (P,m-hbar@P,U*ys,C*ys,ybar+ys*d)],iters
def load_student(file):
    with np.load(file) as f:return [f[k] for k in ('P','q','U','C','b')]
def run(file):
    start=time.perf_counter();net=loadnet(file)
    x,y,tr,va,te=split()
    H,Y,_=layers(x[tr],net)
    p=prep(H.astype(float),Y.astype(float))
    res=[]
    for r in RANKS:
        for form in FAMILIES:
            student,it=make(p,r,form)
            path=root/'students'/f'{file.stem}_{r}_{form}.npz'
            np.savez(path,**dict(zip(('P','q','U','C','b'),student)))
            res.append((file.stem,r,form,it))
    print(file.stem,round(time.perf_counter()-start,1),'s',flush=True)
    return res
if __name__=='__main__':
    import csv
    (root/'students').mkdir(exist_ok=True)
    files=sorted((root/'teachers').glob('net*.npz'))
    with ProcessPoolExecutor(4) as pool:rows=sum(pool.map(run,files),[])
    with (root/'results'/'iterations.csv').open('w',newline='') as f:
        z=csv.writer(f,lineterminator='\n');z.writerow('model r family steps'.split());z.writerows(rows)
