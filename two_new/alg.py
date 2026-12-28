"""Ridge proposals and complete post hoc verification on chord-centred regions."""
import argparse,sys
from pathlib import Path
import numpy as np, pandas as pd
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('residual',type=Path)
p.add_argument('square',type=Path)
p.add_argument('--out',type=Path,default=here)
p.add_argument('--search',action='store_true')
opt=p.parse_args()
sys.path.insert(0,str(opt.residual.resolve()))
from fit import root,cases,setup,dual,ds
assert __debug__ and root==opt.residual.resolve()
opt.out.mkdir(exist_ok=True,parents=True)
RADIUS=[1.,.875,.75,.625,.5,.375,.25,.125,.0625]
EPS=1.e-5

def contexts():
    row=pd.read_csv(root/'results/crossings.csv')
    lower=pd.read_csv(opt.square/'bounds.csv')
    pts=np.load(opt.square/'chords.npy')
    assert len(row)==len(lower)==478 and pts.shape==(478,4,64)
    assert pts.dtype==np.int64 and np.max(np.abs(pts))<=2**38
    fields=['model','den','digits_index']
    for a,b in zip([*fields,'first','second'],[*fields,'a','b']):assert np.array_equal(row[a],lower[b])
    env=np.load(root/'results/envelopes.npz')
    pos={t:j for j,t in enumerate(row[fields].itertuples(index=False,name=None))}
    for key,sel,mid,r,U,V,d,z,p,qu in cases():
        if len(sel)!=2:continue
        j=pos[key]
        P=(pts[j].astype(float)*2**-38-mid)/r
        assert abs(P).max()<=1 and set(sel)=={row['first'][j],row['second'][j]}
        # Normalized coordinate arithmetic is dyadic and exact in binary64.
        assert np.array_equal(P*r+mid,pts[j].astype(float)*2**-38)
        C=np.vstack([P[:2],P[:2].mean(0),P[2:],P[2:].mean(0)])
        assert abs(C).max()<=1 and np.array_equal(2*C[[2,5]],C[[0,3]]+C[[1,4]])
        assert np.array_equal(np.rint(C*(1<<40)),C*(1<<40))
        lab='%s_%d_%d'%key
        T,G,_,M,H=setup(env[lab],U,V,d)
        yield j,key,lab,sel,lower.lower_e12.iloc[j]/1e12,P,T[1],G[:,1],M[1],H[(0,1)]

def potential(M,H,P):
    # Construct candidate signed rank-one terms for both signs, without assuming
    # optimality. P has four endpoint rows in the y coordinate system.
    bases=[P.T,(P[1::2]-P[::2]).T]
    for U in bases:
        Q=np.linalg.qr(U)[0]
        w,V=np.linalg.eigh(Q.T@M@Q)
        if w[0]<-1e-12 and w[-1]>1e-12:
            ids=[-1,0]
            direct=M@Q@V[:,ids]/np.sqrt(abs(w[ids]))
            if abs(direct).max()<.04:yield direct.T
            proj=(Q@V[:,ids])*np.sqrt(abs(w[ids]))
            yield proj.T
    w,V=np.linalg.eigh(M)
    if w[0]<0<w[-1]:yield (V[:,[-1,0]]*np.sqrt(abs(w[[-1,0]]))).T

def maxval(a,b,c):
    # q(t)=a(1-t)^2+2bt(1-t)+ct^2. Avoid division at nearly flat maxima.
    if b<=max(a,c):return max(a,c)
    if 2*b-a-c<1e-8:return b
    return a+(b-a)*((b-a)/(2*b-a-c))

def parts(P,M,D=None):
    if D is None:D=dual(M)
    u=ds(M,D)
    return ((P@M@P.T).max(),abs(P@M).sum(1).max(),u),D

def curves(P,M,H,F,D=None):
    assert abs(F).max()<=.05 and F.shape==(2,64)
    N=M-np.outer(F[0],F[0])+np.outer(F[1],F[1])
    res=[];diags=[]
    for j,A in enumerate((H+N,H-N)):
        (a,b,c),d=parts(P,A,None if D is None else D[j])
        res.append([min(c,maxval(a,r*b,r*r*c)) for r in RADIUS])
        diags.append(d)
    return np.array(res),np.array(diags)

def search():
    state={}
    for idx,ctx in enumerate(contexts()):
        j,key,lab,sel,L,P,T,G,M,H=ctx
        candidates=list(potential(M,H,P))
        if not candidates:continue
        def score(F):
            N=M-np.outer(F[0],F[0])+np.outer(F[1],F[1])
            return sum((P@A@P.T).max() for A in (H+N,H-N))/2
        # Any candidate with too large a chord maximum cannot certify an advantage.
        best=(1000,1.0,None)
        for f in sorted(candidates,key=score):
            F=np.rint(f*2**24)/2**24
            if score(F)>L and best[2] is None:continue
            try:cur,D=curves(P,M,H,F)
            except (np.linalg.LinAlgError,AssertionError):continue
            g=np.rint(G*2**24)/2**24
            for n,r in enumerate(RADIUS):
                t=np.rint((T+(cur[0,n]-cur[1,n])/2)*2**24)/2**24
                u=max(cur[0,n]+T-t,cur[1,n]+t-T)+EPS+sum(abs(g-G))
                if u+1.e-5<L and (n,u)<best[:2]:best=(n,u,[F,g,t,D])
        if best[2] is not None:
            n,u,(F,g,t,D)=best
            for tag,z in zip('FgtDn',[F,g,t,D,n]):state[lab+'_'+tag]=z
        if idx%100==0:print('processed',idx,'strict boxes',len(state)//5,flush=True)
    np.savez_compressed(opt.out/'terms.npz',**state)
def check():
    out=[];det=[]
    with np.load(opt.out/'terms.npz') as proofs:
        for j,key,lab,sel,L,P,T,G,M,H in contexts():
            if lab+'_F' not in proofs:continue
            F,g,t,D,k=[proofs[lab+'_'+v] for v in 'FgtDn']
            n=int(k);assert 0<=n<len(RADIUS)
            assert F.shape==(2,64) and D.shape==(2,64)
            assert max(abs(g))<=1 and g.shape==(64,) and abs(t)<10
            assert np.linalg.eigvalsh(F@F.T)[0]>1.e-10
            assert np.all(np.rint(np.r_[F.ravel(),g,t]*2**24)==np.r_[F.ravel(),g,t]*2**24)
            cur,_=curves(P,M,H,F,D)
            u=max(cur[0,n]+T-t,cur[1,n]+t-T)+EPS+sum(abs(g-G))
            assert u+1.e-5<L
            out.append([*key,j,*sel,RADIUS[n],L,u,L-u,cur[0,0],cur[1,0]])
            for i,r in enumerate(RADIUS):
                det.append([*key,r,cur[0,i],cur[1,i],max(cur[0,i]+T-t,cur[1,i]+t-T)+EPS+sum(abs(g-G))])
        assert len(out)*5==len(proofs.files)
    df=pd.DataFrame(out,columns='model den digits_index witness_row reference rival rho lower upper certified_gap whole_positive whole_negative'.split())
    df.to_csv(opt.out/'comparisons.csv',index=False,float_format='%.14g')
    pd.DataFrame(det,columns='model den digits_index rho plus minus upper'.split()).to_csv(opt.out/'radii.csv',index=False,float_format='%.14g')
    print(len(out),'strict boxes')
    print(pd.crosstab(df.rho,df.den))
    print(df.sort_values(['rho','certified_gap'],ascending=False).head(8).to_string(index=False))
    print(df.query("model=='base_0_32' and digits_index==1197").to_string(index=False))
if __name__=='__main__':
    if opt.search:search()
    check()
