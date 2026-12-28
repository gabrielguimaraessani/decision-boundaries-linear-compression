"""Integer enclosures of second divided differences for rational networks."""
from pathlib import Path
from math import isqrt,comb
import numpy as np, pandas as pd
from train import root,images
from cache.guard import scaled
S=1<<38; Z=1<<52; N=64; K=Z*N
def limits(q):
    a=list(q);upper=[]
    for m in range(4,9):
        upper.append(sum((abs(c)+isqrt(comb(2*m,j))-1)//isqrt(comb(2*m,j)) for j,c in enumerate(a)))
        b=[0]*(1+len(a))
        for j,c in enumerate(a):
            if j:b[j-1]+=j*c
            b[j+1]+=(j-2*m)*c
        a=b
    assert upper[0]<=7*S and upper[1]<=12*S and upper[2]<=64*S
    return upper[4]
def prep(row):
    q=[int(v) for v in row];a=[c*K**(8-i) for i,c in enumerate(q)]
    return (*a,limits(q))
def bounds(z,r,a,b,c,d,e,f,g,h,m4):
    # All values in integer units. The table scaling equals the numerator scaling.
    t=z*N
    v=K*K+t*t
    D=v**4;Dp=8*t*v**3
    F=((((((h*t+g)*t+f)*t+e)*t+d)*t+c)*t+b)*t+a
    Fp=(((((7*h*t+6*g)*t+5*f)*t+4*e)*t+3*d)*t+2*c)*t+b
    L=Fp*D-F*Dp;DD=D*D
    # f0 and the derivative with respect to the real argument.
    f0=F//D; f1=K*L//DD
    lo=1<<85;hi=-lo
    for j in range(-N,N+1):
        if not j: continue
        x=t+j*r
        P=((((((h*x+g)*x+f)*x+e)*x+d)*x+c)*x+b)*x+a
        E=(K*K+x*x)**4
        u=j*r
        val=((P*DD-E*(F*D+u*L))*K*K)//(DD*E*u*u)
        lo=min(lo,val);hi=max(hi,val)
    # Missing zero sample doubles the largest gap in the mesh.
    pad=1+(m4*r*r*4)//(96*K*K)
    assert abs(f0)<=7*S and abs(f1)<=12*S and max(abs(lo),abs(hi))<=33*S
    return f0,f1,lo-pad,hi+pad+1
def cases():
    X=images()[0]
    for name,rows in pd.read_csv(root/'contrast/classes.csv').groupby('model'):
        with np.load(root/'arrays'/(name+'.npz')) as f:
            w,b,q,v,d=[f[k].astype(float) for k in ('W','b','Q','V','d')]
        w*=.5;b*=.5
        assert np.max(np.sum(abs(v),axis=0))<36 and abs(d).max()<=2 and abs(w).max()<=2 and abs(b).max()<=1
        A=scaled(w,44);B=scaled(b,44);qu=[prep(j) for j in scaled(q,38)]
        for row in rows.itertuples():
            den=row.den;i=row.digits_index
            center=X[i];l=np.maximum(0,center-1/den);h=np.minimum(1,center+1/den)
            mid=(l+h)/2;r=(h-l)/2
            z=scaled(mid,8)@A+256*B;p=scaled(r,8)@abs(A)
            assert p.min()>0 and p.max()<=Z//4
            sel=list(map(int,row.classes.split('-')))
            yield (name,den,i),sel,mid,r,w*r[:,None],v[:,sel],d[sel],z,p,qu
if __name__=='__main__':
    table={}
    for j,(key,sel,mid,r,U,V,d,z,p,qu) in enumerate(cases()):
        tab=np.array([bounds(int(a),int(b),*q) for a,b,q in zip(z,p,qu)],dtype=np.int64)
        assert np.abs(tab).max()<=34*S
        table['%s_%d_%d'%key]=tab
        if j%50==0:print('exact grid',j,flush=True)
    assert len(table)==478
    np.savez_compressed(root/'results/envelopes.npz',**table)
