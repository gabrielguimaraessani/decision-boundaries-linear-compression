"""Check opposing midpoint violations by integer evaluation. Search quality is irrelevant."""
from pathlib import Path
import numpy as np
import argparse,csv,hashlib,importlib.util
from sklearn.datasets import load_digits
HERE=Path(__file__).resolve().parent
def main():
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--chords',type=Path,default=HERE/'chords.npy')
    args=p.parse_args();src=args.source
    code=importlib.util.spec_from_file_location('exact',src/'center_fiber'/'check.py')
    exact=importlib.util.module_from_spec(code);code.loader.exec_module(exact)
    data=load_digits().data
    assert np.array_equal(data,data.astype('uint8'))
    assert hashlib.sha256(data.astype('uint8').tobytes()).hexdigest()=='8f26b2bd9d135c256808f68f14fdabddde6d9c7f869ae419704b051f0f14b3b3'
    S=exact.S;assert S==1<<44
    x=data.astype('int64')*(S//16)
    rows=list(csv.DictReader((src/'results'/'crossings.csv').open()))
    pts=np.load(args.chords,allow_pickle=False)
    assert pts.shape==(len(rows),4,64) and len(rows)==478 and pts.dtype==np.int64
    assert 0<=pts.min()<=pts.max()<=1<<38
    pts=pts*(S>>38)
    out=[];old=None
    for r,endpoints in zip(rows,pts):
        m=r['model'];den=int(r['den']);idx=int(r['digits_index'])
        assert den in (64,128) and 0<=idx<1797
        X=np.vstack([endpoints[:2],endpoints[:2].sum(0)//2,endpoints[2:],endpoints[2:].sum(0)//2])
        assert (abs(X-x[idx])<=S//den).all()
        assert np.array_equal(2*X[[2,5]],X[[0,3]]+X[[1,4]])
        if m!=old:T=exact.Teacher(src/'arrays'/(m+'.npz'));old=m
        y=T.evaluate(X)
        a,b=int(r['first']),int(r['second'])
        assert 0<=a<10 and 0<=b<10 and a!=b
        gaps=[int((z[k]-max(z[j] for j in range(10) if j!=k)-2*T.round)*10**12//T.scale) for z,k in zip(y,[a,a,b,b,b,a])]
        out.append([m,den,idx,a,b,min(gaps),min(gaps[:3]),min(gaps[3:]),*gaps])
    for den in [64,128,None]:
        d=np.array([r[5] for r in out if den is None or r[1]==den])
        print(den,len(d),np.quantile(d,[0,.25,.5,.75,1])/1e12,'above .001,.005,.010,.020,.030',[(d>t*10**9).sum().item() for t in (1,5,10,20,30)],'nonpositive',sum(d<=0))
    print('Largest bound',max(out,key=lambda r:r[5]))
    assert min(r[5] for r in out)>0
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/'bounds.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('model den digits_index a b lower_e12 concave_lower_e12 convex_lower_e12 a0_e12 a1_e12 mid_b_e12 b0_e12 b1_e12 mid_a_e12'.split())
        w.writerows(out)
if __name__=='__main__':main()
