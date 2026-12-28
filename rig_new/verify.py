"""Integer proof of six-wise independence. Run python -B verify.py ../residual out.csv"""
from pathlib import Path
import argparse, csv, math
from fractions import Fraction
import numpy as np

BASE=Path(__file__).resolve().parent
def verify(f,z):
    with np.load(f) as data:
        w=data['W']
        q=data['Q']
        v=data['V']
        d=data['d']
    n=w.shape[1]
    mult=z[f.stem+'_mult']
    dual=z[f.stem+'_dual']
    assert mult.dtype==dual.dtype==np.int64 and w.dtype==np.float32
    assert mult.shape==(n,) and (mult>0).all() and dual.shape==w.T.shape
    ratios=[[float(y).as_integer_ratio() for y in row] for row in w]
    scale=max(b for row in ratios for _,b in row)
    W=np.array([[a*(scale//b) for a,b in row] for row in ratios],dtype=object)
    assert all(scale%b==0 for row in ratios for _,b in row)
    T=np.abs(dual.astype(object) @ (W*mult.astype(object)))
    values=[]
    for i in range(n):
        diag=T[i,i]
        assert isinstance(diag,int) and diag>0
        T[i,i]=0
        off=max(T[i])
        assert 5*off<diag
        values.append(Fraction(off,diag))
    assert all(len(set(row))==10 for row in v) and len(set(d))==10
    for row in q:
        a=[Fraction(float(t)) for t in row]
        assert a[0]-a[2]+a[4]-a[6] or a[1]-a[3]+a[5]-a[7]
    r=max(values)
    return [f.stem,n,math.comb(n,6),r.numerator,r.denominator,math.ceil(r*10**12),45]
def main():
    if not __debug__:raise RuntimeError('Enable Python assertions')
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    with np.load(BASE/'dual.npz') as z:
        rows=[verify(f,z) for f in sorted((a.source/'arrays').glob('base_*.npz'))]
    assert len(rows)==20 and sum(r[1] for r in rows)==1472
    with a.out.open('w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow('model width implied_subsets worst_numerator worst_denominator ceil_e12 contrasts'.split())
        w.writerows(rows)
    print('Teachers, dual rows, implied six-subsets, contrasts:',len(rows),*(sum(r[j] for r in rows) for j in [1,2,6]))
    print('Uniform upper bound on maximum off-diagonal ratio:',max(r[-2] for r in rows)/1.e12)
if __name__=='__main__': main()
