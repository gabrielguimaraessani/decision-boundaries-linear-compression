"""Exploratory double-precision curvature, one crossing per mixed case, no certificate."""
from pathlib import Path
import numpy as np
import pandas as pd
from residual.train import teacher, images
root=Path(__file__).resolve().parent
def derivative(Q,m):
    # coefficients in ascending order. P/(1+t^2)^m -> numerator of derivative
    A = np.zeros((len(Q),Q.shape[1]+1))
    D=Q[:,1:]*np.arange(1,Q.shape[1])
    A[:,:-2]+=D
    A[:,2:]+=D
    A[:,1:]-=2*m*Q
    return A
def main():
    x=images()[0]
    df=pd.read_csv(root/'residual/cache/different_labels.csv').rename(columns={'denominator':'den'})
    df=df.merge(pd.read_csv(root/'residual/results/crossings.csv'),on=['model','den','digits_index'],validate='one_to_one')
    assert len(df)==478
    output=[]
    vals=[]
    for m,g in df.groupby('model'):
        with np.load(root/'residual/arrays'/f'{m}.npz') as z:
            model={k:z[k].astype(float) for k in ('W','b','Q','V','d')}
        U=model['W']/2
        P1=derivative(model['Q'],4)
        P2=derivative(P1,5)
        X=x[g.digits_index]
        A=g['first'].to_numpy()
        B=g['second'].to_numpy()
        Y=g[[f'x{j}' for j in range(64)]].values/256
        r=1/g.den.to_numpy()[:,None]
        mid=(np.maximum(X-r,0)+np.minimum(1,X+r))/2
        l=X+1e-7*(mid-X)
        h=Y+1e-7*(mid-Y)
        assert np.all(teacher(l,model).argmax(1)==A)
        for _ in range(51):
            t=(l+h)/2
            keep=teacher(t,model).argmax(1)==A
            l[keep]=t[keep]; h[~keep]=t[~keep]
        points=(l+h)/2
        scores=teacher(points,model)
        T=points@U+model['b']/2
        df1=np.polynomial.polynomial.polyval(T,P1.T,tensor=False)/(1+T*T)**5
        df2=np.polynomial.polynomial.polyval(T,P2.T,tensor=False)/(1+T*T)**6
        for i,case in enumerate(g.itertuples()):
            key=dict(model=m,den=case.den,digits_index=case.digits_index)
            a,b=A[i],B[i]; s=scores[i]
            gap=min(s[a],s[b])-max(np.delete(s,[a,b]))
            assert abs(s[a]-s[b])<1e-9 and gap>1e-8
            V=model['V'][:,a]-model['V'][:,b]
            grad=U@(V*df1[i])
            norm=np.linalg.norm(grad)
            assert norm>1e-6
            tangent=np.linalg.qr(grad[:,None],mode='complete')[0][:,1:]
            proj=tangent.T@U
            H=.5*(proj*(V*df2[i]))@proj.T
            eig=np.linalg.eigvalsh((H+H.T)*.5)
            pos=np.r_[np.maximum(0,eig[::-1]),0]
            neg=np.r_[np.maximum(0,-eig),0]
            vals.append(dict(**key,a=a,b=b,residual=abs(s[a]-s[b]),third_gap=gap,grad=norm,**{f'e{j}':v for j,v in enumerate(eig)}))
            greedy_p=greedy_q=top_p=top_q=0
            for budget in range(64):
                if budget:
                    if pos[top_p]>=neg[top_q]:top_p+=1
                    else:top_q+=1
                    if pos[greedy_p]-pos[greedy_p+1]>=neg[greedy_q]-neg[greedy_q+1]:greedy_p+=1
                    else:greedy_q+=1
                C=.5*(pos[:budget+1]+neg[budget::-1])
                p=int(np.argmin(C))
                output.append(dict(**key,m=budget,p=p,q=budget-p,coefficient=C[p],ratio=2*C[p]/(pos[0]+neg[0]),positive_only=C[-1],negative_only=C[0],top_p=top_p,top_C=C[top_p],greedy_p=greedy_p,greedy_C=C[greedy_p]))
    results=pd.DataFrame(output)
    data=pd.DataFrame(vals)
    for name,table in [('spectra',data),('budgets',results)]:
        table.to_csv(root/'square_new'/f'{name}.csv',index=False,float_format='%.14g')
    b=results.pivot(index=['model','den','digits_index'],columns='m',values='ratio')
    assert (b.diff(axis=1).iloc[:,1:]<=1e-11).all().all()
    print(b.loc[:,[0,1,2,4,8,10,16,20,24,32,48]].quantile([.1,.5,.9]).round(4).to_string())
    print('residual, gap, grad',data.residual.max(),data.third_gap.min(),data.grad.min())
    print('min positive, negative',data.e62.min(),-data.e0.max())
    for target in [.5,.25,.10,.05,.01]:
        print(target,(b<=target).idxmax(axis=1).quantile([0,.25,.50,.75,1]).values)
    for k in [2,4,8,12,20]:
        t=results.query('m==@k')
        print(k,((t.p>0)&(t.q>0)).sum())
    for m in [1,2,4,8,11,16,20]:
        d=results.query("m==@m")
        print(m, "top subopt",sum(d.top_C>d.coefficient*1.00000001), "greedy subopt",sum(d.greedy_C>d.coefficient*1.00000001), "ratios",np.round((d.top_C/d.coefficient).quantile([.5,.90,1]).values,4),np.round((d.greedy_C/d.coefficient).quantile([.5,.90,1]).values,4))
        assert (d.top_C<=2*d.coefficient+1e-8).all()
    for k in [3,8,16,24]:
        z=results.query('m<=@k').groupby(['model','den','digits_index'])
        print('switches',k,((z.p.diff()<0)|(z.q.diff()<0)).groupby([results.model,results.den,results.digits_index]).any().sum())
if __name__=='__main__':main()
