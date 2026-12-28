"""Verify two signed squares using integer and rational inequalities.
Run after verifying the underlying activation grid, labels and midpoint chords.
"""
from alg import *
from fractions import Fraction as R

def zint(x,e):
    # x consists of exact dyadic data, or normalized endpoint coordinates.
    xf=np.asarray(x,dtype=np.float64)*float(2**e)
    assert np.amax(np.abs(xf))<2**53 and np.array_equal(xf,np.rint(xf))
    return xf.astype('int64').astype(object)

def bound_min(a,b,c):
    if b<=max(a,c):return max(a,c)
    return a+(b-a)**2/(2*b-a-c)
def exact_parts(A,P,d,L):
    assert min(d)>=0 and P.shape==(4,64) and L.shape==(64,64)
    GS=(L@L.T)*(2**(180-76))
    res=A-np.diag(d)*(2**(180-38))+GS
    C=R(sum(d),2**38)+R(abs(res).sum(),2**180)
    E=P@A
    return R((E@P.T).max(),2**256),R(abs(E).sum(1).max(),2**218),C

def generate_gram():
    terms={}
    with np.load(opt.out/'terms.npz') as proofs:
        for j,key,lab,sel,L,P,T,G,M,H in contexts():
            if lab+'_F' not in proofs:continue
            F,g,t,D,k=[proofs[lab+'_'+v] for v in 'FgtDn']
            N=M-np.outer(F[0],F[0])+np.outer(F[1],F[1])
            LL=np.array([np.linalg.cholesky(np.diag(D[i])-A) for i,A in enumerate((H+N,H-N))])
            assert max(abs(LL).max(),abs(D).max())<=1
            terms[lab+'_L']=np.rint(LL*2**38).astype('int64')
            terms[lab+'_D']=np.rint(D*2**38).astype('int64')
    np.savez_compressed(opt.out/'gram.npz',**terms)
def exact():
    rows=[];radii=[]
    with np.load(opt.out/'terms.npz') as proofs,np.load(opt.out/'gram.npz') as gram,np.load(root/'results/envelopes.npz') as grid:
        psg=iter(contexts())
        for key,sel,mid,r,U,V,d,z,p,qu in cases():
            if len(sel)!=2:continue
            j,key2,lab,sel2,lower,Pf,T,G,M,H=next(psg);assert key==key2 and sel==sel2
            if lab+'_F' not in proofs:continue
            F,g,t,k=[proofs[lab+'_'+v] for v in 'Fgtn']
            D=gram[lab+'_D'].astype(object);L=gram[lab+'_L'].astype(object)
            assert D.shape==(2,64) and L.shape==(2,64,64)
            assert gram[lab+'_D'].dtype==np.int64 and gram[lab+'_L'].dtype==np.int64
            assert F.shape==(2,64) and g.shape==(64,)
            F=zint(F,24);g=zint(g,24);t=int(zint(t,24))
            assert (F[0]@F[0])*(F[1]@F[1])>(F[0]@F[1])**2
            u=zint(U,52);V=zint(V,37);d=zint(d,37);P=zint(Pf,38)
            df=V[:,1]-V[:,0]
            assert abs(df).sum()<=72*2**37 and abs(u).sum(0).max()<=2**50
            f,s,l,h=grid[lab].T.astype(object)
            assert (h>=l).all() and (abs(P)<=2**38).all()
            # T is the true linearization intercept to within the grid floor.
            dt=R(f@df+(d[1]-d[0])*2**38-t*2**(75-24),2**75)
            # The same floor allowance on derivatives uses |U^t y| <= 1/4.
            ge=R(abs((u*s)@df-g*2**(127-24)).sum(),2**127)+R(90,2**38)
            N=(u*(df*(h+l)))@u.T-(np.outer(F[0],F[0])-np.outer(F[1],F[1]))*2**(180-48)
            H=(u*(abs(df)*(h-l)))@u.T
            cv=[exact_parts(A,P,D[i],L[i]) for i,A in enumerate([H+N,H-N])]
            best=None
            lbi=int(round(lower*10**12))
            assert lbi==pd.read_csv(opt.square/'bounds.csv').lower_e12.iloc[j]
            for r in [R(i,16) for i in range(16,0,-1)]:
                plus,minus=[min(c,bound_min(a,r*b,r*r*c)) for a,b,c in cv]
                worst=ge+max(dt+plus,-dt+minus)
                e12=-((-worst.numerator*10**12)//worst.denominator)
                radii.append([*key,float(r),e12])
                if e12+10**7<lbi and best is None:best=(float(r),e12)
            assert best is not None and best[0]>=RADIUS[int(k)]
            rows.append([*key,j,*sel,best[0],lbi,best[1],lbi-best[1]])
            if len(rows)%30==0:print(len(rows),flush=True)
        assert len(rows)*5==len(proofs.files) and len(rows)*2==len(gram.files)
    out=pd.DataFrame(rows,columns='model den digits_index witness_row reference rival rho lower_e12 upper_e12 gap_e12'.split())
    out.to_csv(opt.out/'exact.csv',index=False)
    pd.DataFrame(radii,columns='model den digits_index rho upper_e12'.split()).to_csv(opt.out/'curve.csv',index=False)
    print(pd.crosstab(out.rho,out.den))
    print(out.sort_values(['rho','gap_e12'],ascending=False).head(6).to_string(index=False));print(out.query("model=='base_0_32' and digits_index==1197").to_string(index=False))
if __name__=='__main__':
    if opt.search:generate_gram()
    exact()
