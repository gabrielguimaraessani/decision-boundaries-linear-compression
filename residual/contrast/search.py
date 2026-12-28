import numpy as np,pandas as pd
from pathlib import Path
from sklearn.datasets import load_digits
import sys,json
R=Path(__file__).resolve().parent
G=Path(sys.argv[1]) if len(sys.argv)>1 else R.parent
out={}
sys.path.append(str(G))
from cache.guard import activation,curvature
X=load_digits().data
df=pd.read_csv(G/'cache/different_labels.csv').rename(columns={'denominator':'den','center_label':'first','other_label':'second'})
df['pair']=df.apply(lambda r: tuple(sorted([r['first'],r['second']])),axis=1)


fail=[];m=1e9
for name, recs in df.groupby('model'):
 with np.load(G/'arrays'/(name+'.npz')) as z:
    w,b,q,v,d=[z[k].astype(float) for k in ('W','b','Q','V','d')]
 w/=2;b/=2
 for k,row in recs.iterrows():
    x=X[row.digits_index]/16
    lo=np.maximum(0,x-1/row.den);hi=np.minimum(1,x+1/row.den)
    mid=(lo+hi)/2;delta=(hi-lo)/2
    t=mid@w+b;r=delta@abs(w)
    N=32; y=np.linspace(-1,1,N+1)[:,None]*r
    values=activation(t+y,q); slope=(values[-1]-values[0])/(2*r)
    residual=values-y*slope
    pad=curvature(q)*r*r/(2*N*N)
    L=residual.min(0)-pad;U=residual.max(0)+pad
    enemies=np.array([j for j in range(10) if not j in row.pair])
    AA=[]
    for a in row.pair:
       C=v[:,[a]]-v[:,enemies]
       g=(np.minimum(C*L[:,None],C*U[:,None])).sum(0)+d[a]-d[enemies]-delta@abs((w*slope)@C)
       AA.append(g)
    z=np.max(AA,axis=0)
    m=min(m,z.min())
    for i in enemies[z<=0.05]:
        from scipy.optimize import minimize
        from cache.guard import derivatives,polar
        other=[c for c in range(10) if c!=i]
        dp=polar(q)[0];dv=v[:,[i]]-v[:,other]
        def gaps(z):
            p=mid+delta*z[:-1]
            return activation((p@w+b)[None,:],q)[0]@dv+d[i]-d[other]-z[-1]
        def jac(z):
            p=mid+delta*z[:-1]
            return np.c_[((w*derivatives((p@w+b)[None,:],dp)[0])@dv).T*delta,-np.ones(9)]
        start=np.zeros(65)
        M=minimize(lambda z:-z[-1],start,jac=lambda z:-np.eye(65)[-1],bounds=[(-1,1)]*64+[(None,None)],constraints={'type':'ineq','fun':gaps,'jac':jac},method='SLSQP',options={'ftol':1.e-11,'maxiter':200})
        best=float(gaps(M.x).min()+M.x[-1])
        key=f'{k}.{i}'
        if best>0:
            out[key]=np.rint((mid+delta*M.x[:-1])*(1<<24)).astype(int).tolist()
        else:
            values=np.zeros(10,dtype=np.int64)
            values[other]=np.rint(M.multipliers*(1<<24)).astype(np.int64)
            values[values.argmax()]+=(1<<24)-values.sum()
            if values.min()<0: raise ValueError(values)
            out[key]=values.tolist()
(R/'proposals.json').write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n')
print(len(out),'proposals')
