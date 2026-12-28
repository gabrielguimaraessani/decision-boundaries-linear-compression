"""Certify the exact ReLU count with a free affine map for the full hidden block."""
from train_nets import *
import csv
from fractions import Fraction
def integerize(A):
    # Exact common dyadic denominator.
    for k in [149]:
        z=np.ldexp(A,k)
        if np.all(z==np.rint(z)):
            return np.array([int(v) for v in z.ravel()],dtype=object).reshape(A.shape),1<<k
    raise ValueError
def main():
    x,y,tr,va,te=split()
    xp=x.astype(float)
    rows=[];per=[]
    for f in sorted((root/'teachers').glob('net*.npz')):
        w,b,U,c,V,d,L,t=[z.astype(float) for z in loadnet(f)]
        assert max(abs(a).max() for a in (w,b,U,c,V,d))<=2 and np.isfinite(xp).all()
        S=act(xp@w+b)@U+c
        low=S[tr].min(0);high=S[tr].max(0)
        small=min(abs(low).min(),abs(high).min())
        assert small>1.e-8
        crossing=(low<0)&(high>0);assert np.all((V!=0).any(1))
        # Restrict the linear parts to two exact secants between three fit activations.
        X=xp[tr[:3]]*16;assert np.all(X==np.rint(X))
        w0,p=integerize(np.vstack([w,b]));u0,r=integerize(U)
        H=np.maximum(0,np.concatenate([X,np.full((3,1),16)],axis=1).astype('int64').astype(object)@w0)
        E=(H[1:]-H[:1])@u0
        directions=set()
        for j in np.flatnonzero(crossing):
            a,b1=int(E[0,j]),int(E[1,j])
            assert a!=0
            directions.add(Fraction(b1,a))
        assert len(directions)==crossing.sum()
        outside=np.any(((S[te]<-1e-8)&(low>0))|((S[te]>1e-8)&(high<0)),axis=0)
        rows.append([f.stem,len(c),sum(crossing),sum(high<0),sum(low>0),sum(outside),int((small-1.e-8)*1.e10)])
        for j in range(len(c)):
            per.append([f.stem,j,int(tr[S[tr,j].argmin()]),int(tr[S[tr,j].argmax()]),int(crossing[j]),int(outside[j])])
    for tag,header,rr in [('hull','model width required inactive active test_sign_flips min_separation_e10',rows),('hull_units','model unit i_min i_max crosses flips_outside',per)]:
        with (root/'results'/(tag+'.csv')).open('w',newline='') as ff:
            z=csv.writer(ff,lineterminator='\n');z.writerow(header.split());z.writerows(rr)
    print('width / required / inactive / active / sign reversals',np.sum(np.array(rows)[:,1:6].astype('int64'),0))
if __name__=='__main__':main()
