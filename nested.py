"""Best sign allocation within prefixes of the eigenbasis. All calculations here are exploratory."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent/'square_new'
def solve(a,b,M):
    # a,b include a final zero and enough padding for all budgets up to M.
    D=[];prev=[];opt=[];values=[]
    for m in range(M+1):
        C=(a[:m+1]+b[m::-1])/2
        opt.append(np.min(C));values.append(C)
        assert opt[-1]>0
        if m==0:
            D.append(np.ones(1));prev.append(np.zeros(1,dtype=int))
        else:
            left=np.r_[np.inf,D[-1]]
            right=np.r_[D[-1],np.inf]
            prev.append(np.arange(m+1)-(left<right))
            D.append(np.maximum(C/opt[-1],np.minimum(left,right)))
    p=int(np.argmin(D[-1]))
    path=[p]
    for m in range(M,0,-1):
        p=int(prev[m][p]);path.append(p)
    path=path[::-1]
    costs=[values[m][p]/opt[m] for m,p in enumerate(path)]
    assert np.isclose(max(costs),min(D[-1])) and set(np.diff(path))<={0,1}
    return np.array(costs),np.array(path)
def main():
    data=pd.read_csv(root/'spectra.csv')
    budgets=pd.read_csv(root/'budgets.csv')
    summary=[];paths=[]
    for r in data.itertuples():
        eig=np.array([getattr(r,f'e{i}') for i in range(63)])
        a=np.maximum(0,eig[::-1]);b=np.maximum(0,-eig)
        g=budgets[(budgets.model==r.model)&(budgets.den==r.den)&(budgets.digits_index==r.digits_index)].sort_values('m')
        for M in [8,16,24]:
            t=g.iloc[:M+1]
            cost,path=solve(a,b,M)
            assert np.allclose((a[path]+b[np.arange(M+1)-path])/2,t.coefficient*cost)
            top=(t.top_C/t.coefficient).max(); greedy=(t.greedy_C/t.coefficient).max()
            assert max(cost)<=min(greedy,top)+1e-9
            summary.append((r.model,r.den,r.digits_index,M,top,greedy,max(cost)))
            for m,p in enumerate(path):
                paths.append((r.model,r.den,r.digits_index,M,m,p,m-p,cost[m]))
    z=pd.DataFrame(summary,columns='model den digits_index M top greedy best'.split())
    z.to_csv(root/'nested.csv',index=False,float_format='%.12g')
    pd.DataFrame(paths,columns='model den digits_index M m p q ratio'.split()).to_csv(root/'paths.csv',index=False,float_format='%.12g')
    print(z.groupby('M')[['top','greedy','best']].quantile([.5,.9,1]).to_string())
    print(z.groupby('M').apply(lambda d:(d.best>1+1.e-8).sum(),include_groups=False))
    print(z[z.M==24].nlargest(2,'greedy').to_string())
if __name__=='__main__':main()
