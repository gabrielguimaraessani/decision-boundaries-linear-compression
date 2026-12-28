"""Dyadic antipodal sphere certificates for a lower bound on both inertia indices."""
import numpy as np,csv,argparse,hashlib
from pathlib import Path
from math import isqrt
from sklearn.datasets import load_digits
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
P=2**56;K=P*2**44;C=2**38;V=2**37;S=2**80
def deriv(q,k):
    p=[0]*(len(q)+1)
    for i,a in enumerate(q):
        if i:p[i-1]+=i*a
        p[i+1]+=(i-2*k)*a
    return p
def pol(q):
    z=list(map(int,q));ret=[]
    for i in range(4):
        ret.append(z);z=deriv(z,4+i)
    return ret
def horner(v,x):
    h=v[-1]
    for a in v[-2::-1]:h=h*x+a
    return h
def root(n):return isqrt(int(n))+1
def sc(v,k):
    a=v*k;z=a.astype('int64');assert np.array_equal(a,z)
    return z.astype(object)
def prep(z):
    W,b,Q,v,d=z
    A=sc(W,2**44);B=sc(b,2**44)*P
    vec=sc(v,V);off=sc(d,V)
    Z=[pol(q) for q in sc(Q,C)]
    return A,B,Z,vec,off
def fx(z,rad,Q):
    d=K*K+z*z
    values=[]
    for i,q in enumerate(Q[:3]):
        a=[w*K**(8+2*i-j) for j,w in enumerate(q)]
        values.append(horner(a,z)*S//(C*d**(4+i)*(2 if i==2 else 1)))
    q=Q[3];b=[abs(w)*K**(14-j) for j,w in enumerate(q)]
    # Bound |f'''| via absolute numerator terms and smallest possible denominator.
    dd=K*K+max(0,abs(z)-rad)**2
    pad=1+(S*rad*horner(b,abs(z)+rad))//(C*6*K*dd**7)
    return [*values,pad]
def cert(parts,ctr,H,a,b,lo,hi):
    A,B,Z,v,d=parts
    c=ctr.astype(object);h=H.astype(object)
    minimum=np.minimum(c-(lo*P).astype('int64').astype(object),(hi*P).astype('int64').astype(object)-c)
    assert min(minimum)>=0 and np.all((h*h).sum(1)<=minimum**2)
    t=c@A+B;F=h.T@A
    r=[root(x) for x in (F*F).sum(0)]
    point,grad,quad,pad=np.array([fx(z,s,q) for z,s,q in zip(t,r,Z)],dtype=object).T
    # Return floor of the minimum gap in units 10^-18.
    per=[]
    for k in range(10):
        if k!=b:
            v0=v[:,b]-v[:,k]
            per.append((point@v0-abs(v0).sum()+S*(d[b]-d[k]))*K*K)
        if k==a:continue
        v0=v[:,a]-v[:,k]
        c0=point@v0-abs(v0).sum()+S*(d[a]-d[k])
        linear=F@(grad*v0)
        cost=root(sum(linear**2))+sum(x*y for x,y in zip(r,abs(v0)))
        hess=(F*(quad*v0-(pad+1)*abs(v0)))@F.T
        diag=min(2*hess.diagonal()-abs(hess).sum(1))
        per.append(c0*K*K-cost*K+diag)
    return int(min(per)*10**18//(K*K*S*V))
def val(z,x,a,b):
    W,B,Q,v,d=z
    t=x@W+B;h=v[:,a]-v[:,b]
    f=Q[:,7];p=0;r=0
    for i in range(6,-1,-1):r=r*t+2*p;p=p*t+f;f=f*t+Q[:,i]
    D=1+t*t
    Hess=(W*((r/D**4-(16*p*t+8*f)/D**5+80*t*t*f/D**6)*h))@W.T
    g=W@((p/D**4-8*t*f/D**5)*h)
    return (f/D**4)@h+d[a]-d[b],g,Hess,(f/D**4)@v+d
def propose(z,parts,a,b,L,R,ch,k):
    center=(L+R)/2;r=(R-L)/2
    x=center.copy()
    x0=ch[:2].mean(0);x1=ch[2:].mean(0)
    # Stay slightly inside while retaining opposite signs.
    if val(z,x0,a,b)[0]<0:x0,x1=x1,x0
    for w in [x0,x1]:
        f,g,*_=val(z,w,a,b)
        # Release more slack for the coordinates that cost little first-order margin.
        initial=w.copy()
        scale=np.minimum(.3,(abs(f)/200)/(abs(g*r)+1.e-30))
        for j in range(30):
            w[:]=initial+(center-initial)*scale
            val0,_,_,u=val(z,w,a,b)
            if val0*f>0 and min(u[a],u[b])>np.max(np.delete(u,[a,b]))-abs(f):break
            scale*=.5
    for _ in range(46):
        x=(x0+x1)/2
        f,g,H,s=val(z,x,a,b)
        if f>0:x0=x
        else:x1=x
    # Find a more central crossing by projected sign-Newton whenever possible.
    best=x;bestslack=np.min(np.minimum(x-L,R-x)/r)
    if s[a]-max(np.delete(s,[a,b]))<=0:bestslack=0.
    x=center.copy()
    for _ in range(14):
        f,g,H,y=val(z,x,a,b)
        t=(g@(x-center)-f)/abs(g*r).sum()
        x=center+r*np.sign(g)*t
        if abs(t)>=1:break
        if abs(f)<1e-8 and 1-abs(t)>bestslack and y[a]-max(np.delete(y,[a,b]))>.05:
            best=x;bestslack=1-abs(t)
    x=best
    for iteration in range(4):
        f,g,H,s=val(z,x,a,b)
        r0=np.minimum(x-L,R-x)
        x=x-f*r0*np.sign(g)/abs(g*r0).sum()
    f,g,H,s=val(z,x,a,b)
    r0=np.minimum(x-L,R-x)
    r0=np.minimum(r0,64*r0.min())
    grad=g*r0;D=np.eye(64)-np.outer(grad,grad)/(grad@grad)
    M=D@(H*r0[:,None]*r0)@D
    v,F=np.linalg.eigh(M);eig=v[-k:]
    if eig[0]<=0:return 0,None
    A=(D@F[:,-k:])*(eig[0]/eig)**.5
    A=r0[:,None]*A/np.linalg.norm(A,axis=1).max()
    # radius and offset are proposals only, all inequalities checked later.
    factor=1/(np.linalg.norm(F[:,-k:]*(eig[0]/eig)**.5,axis=1).max()**2)
    for lam in [.93,.52,.25,.125,.06,.03,.015,.006,.003,.001,.0004]:
        goal=-.21*eig[0]*factor*lam**2
        u=x+np.sign(g)*r0*(goal-f)/abs(grad).sum()
        c=np.rint(P*u).astype('int64');G=np.rint(P*lam*A).astype('int64')
        try:gap=cert(parts,c,G,a,b,L,R)
        except AssertionError:continue
        if gap>0:return gap,np.column_stack([c,G])
    return 0,None
def task(par):
    i,row,src,u,ch,k=par
    with np.load(src/'arrays'/(row['model']+'.npz')) as f:
        w,b,Q,v,d=[f[l].astype(float) for l in ('W','b','Q','V','d')]
    z=w/2,b/2,Q,v,d;parts=prep(z)
    den=int(row['den']);L=np.maximum(0,u-1/den);R=np.minimum(1,u+1/den)
    a,b=int(row['first']),int(row['second'])
    vals=[]
    for a0,b0 in [(a,b),(b,a)]:
        score,H=propose(z,parts,a0,b0,L,R,ch,k)
        vals.append((score,H))
    return i,vals
def main():
    if not __debug__: raise RuntimeError('Assertions are required')
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--out',type=Path,default=HERE);p.add_argument('--rank',type=int,default=10);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--search',action='store_true');args=p.parse_args()
    src=args.source;out=args.out;k=args.rank
    rows=list(csv.DictReader((src/'results'/'crossings.csv').open()))
    D=load_digits().data
    assert np.array_equal(D,D.astype('uint8'))
    assert hashlib.sha256(D.astype('uint8').tobytes()).hexdigest()=='8f26b2bd9d135c256808f68f14fdabddde6d9c7f869ae419704b051f0f14b3b3'
    X=D/16
    assert len(rows)==478 and 1<=k<=64
    out.mkdir(exist_ok=True,parents=True)
    path=HERE/f'spheres{k}.npy'
    x=np.zeros((len(rows),2,64,1+k),dtype='int64')
    if args.search:
        prev=np.load(HERE/'chords.npy')/2**38
        par=[(j,r,src,X[int(r['digits_index'])],prev[j],k) for j,r in enumerate(rows)]
        with ProcessPoolExecutor(args.workers) as pool:
            tot=[]
            for i,vals in pool.map(task,par):
                for t,(score,h) in enumerate(vals):
                    if score>0:x[i,t]=h
                tot.append(min(score for score,h in vals))
                if (i+1)%50==0:print(i+1,sum(e>0 for e in tot),np.quantile(tot,[0,.25,.5,.75,1])/1e18,flush=True)
        np.save(out/path.name,x)
    else:x=np.load(path,allow_pickle=False)
    assert x.shape==(478,2,64,1+k) and x.dtype=='int64'
    results=[];model=None
    for i,row in enumerate(rows):
        name=row['model'];a,b=int(row['first']),int(row['second']);den=int(row['den']);idx=int(row['digits_index'])
        assert den in (64,128) and 0<=idx<1797 and 0<=a<10 and 0<=b<10 and a!=b
        u=X[idx];L=np.maximum(0,u-1/den);R=np.minimum(1,u+1/den)
        if name!=model:
            with np.load(src/'arrays'/(name+'.npz')) as f:
                w,bias,Q,v,d=[f[l].astype(float) for l in ('W','b','Q','V','d')]
            parts=prep((w/2,bias/2,Q,v,d));model=name
        vals=[]
        for j,(a0,b0) in enumerate([(a,b),(b,a)]):
            if not x[i,j].any():vals.append(0);continue
            gap=cert(parts,x[i,j,:,0],x[i,j,:,1:],a0,b0,L,R);assert gap>0
            vals.append(gap)
        results.append([name,den,idx,a,b,min(vals),*vals])
    tot=np.array([r[5] for r in results])
    print(k,'Certified',sum(tot>0),np.quantile(tot,[0,.25,.5,.75,1])/1e18)
    if not args.search:assert min(tot)>0
    with (out/f'spheres{k}.csv').open('w',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('model den digits_index a b lower_e18 positive_e18 negative_e18'.split());wr.writerows(results)
if __name__=='__main__':main()
