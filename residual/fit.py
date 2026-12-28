"""Distill one expression per difficult box, with adaptive quadratic corrections."""
from envelope import cases,S,root,np,pd
from itertools import permutations,combinations
import sys
def dual(M):
    n=len(M)
    lam=np.linalg.eigvalsh(M)[-1]
    if lam<=0:return np.full(n,1.e-10)
    d=np.full(n,lam*1.2);target=lam/2
    for j in range(7):
        for t in range(4):
            inv=np.linalg.inv(np.diag(d)-M)
            grad=1-target*inv.diagonal()
            if np.max(np.abs(grad))<.08:break
            h=np.linalg.solve(target*inv**2,grad)
            gamma=1
            for _ in range(48):
                d1=d-gamma*h
                if min(d1)>0:
                    try: np.linalg.cholesky(np.diag(d1)-M);break
                    except np.linalg.LinAlgError:pass
                gamma/=2
            else:break
            d=d1
        target*=.43
    return d+1e-10
def ds(M,dc):
    assert min(dc)>=0 and max(dc)<.2
    L=np.linalg.cholesky(np.diag(dc)-M)
    assert np.max(np.abs(L))<1
    return dc.sum()+np.abs(M-np.diag(dc)+L@L.T).sum()
def balance(B):
    # Optimize all additive shifts at once using the maximum cycle mean.
    k=len(B)
    t=max(sum(B[i,j] for i,j in zip(c,c[1:]+c[:1]))/m for m in range(2,k+1) for c in permutations(range(k),m))
    shifts=np.zeros(k)
    for _ in range(k-1):shifts=np.maximum(shifts,(B-t+shifts[None,:]).max(1))
    shifts-=shifts[0]
    assert abs((B+shifts[None,:]-shifts[:,None]).max()-t)<1e-8
    return shifts,t
def setup(tab,U,V,d):
    f,s,lo,hi=tab.T/S
    assert (hi>=lo).all() and abs(tab).max()<=34*S
    R=V-V[:,[0]]
    intercept=f@R+d-d[0]
    G=(U*s)@R
    steps=np.rint(G*32768)
    assert abs(steps).max()<32768
    steps=steps.astype('int16')
    mats=np.array([(U*(u*(lo+hi)/2))@U.T for u in R.T])
    uncertain={(i,j):(U*(abs(V[:,i]-V[:,j])*(hi-lo)/2))@U.T for i,j in combinations(range(len(d)),2)}
    return intercept,G,steps,mats,uncertain
def modes(M):
    vals,F=np.linalg.eigh(M)
    terms=[]
    for j in np.argsort(-abs(vals)):
        vec=F[:,j]
        a=abs(vec).max()/127
        direction=np.rint(vec/a).astype('int8')
        sc=np.float32(vals[j]*a*a)
        terms.append((direction,sc))
    return terms
def restore(modes):
    if not len(modes):return np.zeros((64,64))
    f=np.array([v for v,s in modes],float)
    scal=np.array([s for v,s in modes],float)
    assert abs(f).max()<=127 and abs(scal).max()<1e-6
    return (f.T*scal)@f
def certify(setup_data,counts,vectors,diag=None,stored=None,steps_override=None):
    intercept,G,steps,mats,uncertain=setup_data
    if steps_override is not None:steps=steps_override
    gerr=G-steps/32768
    residual=np.array([M-restore(t[:c]) for M,t,c in zip(mats,vectors,counts)])
    k=len(intercept);B=np.zeros((k,k));D=[];nextd=iter(diag) if diag is not None else None
    for (a,b),H in uncertain.items():
        diff=residual[a]-residual[b];gr=np.sum(abs(gerr[:,a]-gerr[:,b]))
        for i,j,M in [(a,b,H+diff),(b,a,H-diff)]:
            dc=dual(M) if diag is None else next(nextd)
            B[i,j]=gr+ds(M,dc)
            D.append(dc)
    shifts,t=balance(B)
    if stored is None:
        bias=np.rint((intercept+shifts)*2**18)
        assert abs(bias).max()<=2**24
        bias=bias.astype('int32')
    else:bias=stored
    # bias error = true minus stored.
    tail=intercept-bias/(2**18)
    upper=B+tail[:,None]-tail[None,:]
    return upper.max()+2e-6,bias,np.array(D),upper+2e-6
def expr(key,sel,mid,r,U,V,d,tab):
    config=setup(tab,U,V,d)
    a,G,steps,M,uncertain=config
    k=len(sel)
    vec=[[]]+[modes(m) for m in M[1:]]
    counts=[0]*k
    tests=[]
    while True:
        ub,bias,diags,table=certify(config,counts,vec)
        tests.append((ub,bias,diags,counts.copy()))
        if ub<=.09997 or max(counts)>=18:break
        # Only add directions to the most difficult remaining comparison.
        i,j=np.unravel_index(np.argmax(table),table.shape)
        counts[i]+=int(i>0)
        counts[j]+=int(j>0)
    return tests,steps,vec
def run():
    import time
    t=time.perf_counter()
    records=[];out={}
    with np.load(root/'results/envelopes.npz') as f:
        for j,(key,sel,mid,r,U,V,d,z,p,qu) in enumerate(cases()):
            tab=f['%s_%d_%d'%key]
            tests,steps,vec=expr(key,sel,mid,r,U,V,d,tab)
            a=tests[0][0];b,bias,dc,counts=tests[-1]
            if b>.1:print('exception',key,a,b,counts,flush=True)
            records.append([*key,len(sel),a,b,sum(counts)])
            out[key]=(sel,steps,[v[:n] for v,n in zip(vec,counts)],tests[0][:3],tests[-1][:3])
            if j%30==0:print('solved',j,round(time.perf_counter()-t,2),'s',flush=True)
    from pack import package
    package(out)
    df=pd.DataFrame(records,columns='model den digits_index k affine adaptive terms'.split())
    print(df.groupby('den')[['affine','adaptive','terms']].describe().T)
    print(df.sort_values('adaptive').tail(7))
    print('ranks',df.groupby('den').terms.value_counts())
    df.to_csv(root/'results/fits.csv',index=False)
if __name__=='__main__':run()
