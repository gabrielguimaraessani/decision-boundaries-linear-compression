"""Exact whole-box certification of the possible winners. Keep assertions enabled."""
import csv,json,sys,hashlib
from pathlib import Path
from math import isqrt,comb
from collections import Counter
from itertools import combinations
import numpy as np
from sklearn.datasets import load_digits
R=Path(__file__).resolve().parent
G=Path(sys.argv[1]) if len(sys.argv)>1 else R.parent
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else R
H,W,Q,V,Y,MUL=2**26,2**44,2**38,2**37,2**36,2**24
B=H*W

def arr(x):return np.array(x,dtype=object)
def scaled(x,s):
    a=np.array(x,dtype=float)*s
    assert np.max(abs(a))<2**53 and np.array_equal(a,np.rint(a))
    return a.astype(np.int64).astype(object)
def up(x,y):return -((-x)//y)
def derivative(q,m):
    r=[0]*(len(q)+1)
    for i,v in enumerate(q):
        if i:r[i-1]+=v*i
        r[i+1]+=v*(i-2*m)
    return r
def bound(q,m):
    return up(sum(up(abs(z),isqrt(comb(2*m,i))) for i,z in enumerate(q)),Q)
def profile(q):
    p=derivative(q,4)
    c=derivative(p,5)
    h=derivative(c,6)
    def powers(q,m):return [z*B**(2*m-i)*Y for i,z in enumerate(q)][::-1]
    return powers(q,4),powers(p,5),bound(c,6),bound(h,7)
def horner(z,c,d):
    y=c[0]
    for v in c[1:]:y=y*z+v
    return y//d
def rows(z,r,p,N,need):
    f,fp,c,h=p
    # Evenly spaced nodes with denominator B.
    assert r%N==0
    val=[];der=[]
    for j in range(-N,N+1,2):
        x=z+r*j//N
        a=B**2+x*x;d=Q*a**4
        val.append(horner(x,f,d))
        if need:der.append(horner(x,fp,d*a))
    s=((val[-1]-val[0])*B)//(2*r) if r else 0
    if need:
        pad=up(Y*h*r*r,2*N*N*B*B)
        dl=min(der)-pad;du=max(der)+1+pad
    else:dl=du=0
    pad=up(Y*c*r*r,2*N*N*B*B)
    res=[y*B-s*r*j//N for y,j in zip(val,range(-N,N+1,2))]
    return min(res)-pad*B,max(res)+(1+pad)*B,s,dl,du
class Real:
    def __init__(self,file):
        with np.load(file) as f:
            self.w=scaled(f['W'],W//2);self.b=scaled(f['b'],W//2)
            self.q=scaled(f['Q'],Q);self.v=scaled(f['V'],V);self.d=scaled(f['d'],V)
        self.p=list(map(profile,self.q))
    def winner(self,x,a):
        t=x@self.w+H*self.b
        y=arr([horner(z,p[0],Q*(B*B+z*z)**4) for z,p in zip(t,self.p)])
        s=y@self.v+Y*self.d
        loss=abs(self.v).sum(0)
        gap=min(s[a]-s[j]-loss[a]-loss[j] for j in range(10) if j!=a)
        assert gap>0
        return gap*10**9//(V*Y)
    def bounds(self,l,h,need,N):
        m=(h+l)//2;r=(h-l)//2
        assert np.array_equal(m+r,h)
        t=m@self.w+self.b*H
        rad=r@abs(self.w)
        vals=arr([rows(z,a,p,N,need) for z,a,p in zip(t,rad,self.p)])
        return (*vals.T,r)
    def exclude(self,box,coef):
        L,U,s,dl,du,r=box
        v=self.v@coef
        g=self.w@(s*v)
        c=(self.d@coef)*Y*B+np.minimum(L*v,U*v).sum()
        return c-r@abs(g)
    def refine(self,l,h,coef,depth=0):
        l=l.copy();h=h.copy()
        for it in range(65):
            z=self.bounds(l,h,True,16)
            lb=self.exclude(z,coef)
            if lb>0:return lb,it+1
            _,_,_,dl,du,r=z
            v=self.v@coef
            c=self.w@((dl+du)*v)
            e=abs(self.w)@((du-dl)*abs(v))
            h[c>e]=l[c>e];l[c< -e]=h[c< -e]
            if np.array_equal((h-l)//2,r):
                z=self.bounds(l,h,True,64)
                lb=self.exclude(z,coef)
                if lb>0:return lb,it+2
                j=int(np.argmax((h-l)*e))
                assert (h[j]-l[j])>=2 and depth<18
                L=l.copy();U=h.copy()
                L[j]=U[j]=(l[j]+h[j])//2
                a,n=self.refine(l,U,coef,depth+1)
                b,m=self.refine(L,h,coef,depth+1)
                return min(a,b),it+2+n+m
        raise AssertionError
def emit(name,columns,data):
    with (OUT/name).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(columns.split());w.writerows(data)
def main():
    assert __debug__
    OUT.mkdir(parents=True,exist_ok=True)
    P=json.loads((R/'proposals.json').read_text())
    images=load_digits().data
    assert hashlib.sha256(images.astype('u1').tobytes()).hexdigest()=='8f26b2bd9d135c256808f68f14fdabddde6d9c7f869ae419704b051f0f14b3b3'
    X=scaled(images,H//16)
    with (G/'cache/different_labels.csv').open() as f:inp=list(csv.DictReader(f))
    assert len(inp)==478
    masks=[];log=[];bad=[];obj=None;edges=Counter()
    for k,row in enumerate(inp):
        name=row['model']
        if obj!=name:
            obj=name; T=Real(G/'arrays'/(obj+'.npz'))
        idx=int(row['digits_index']);den=int(row['denominator'])
        pair=[int(row['center_label']),int(row['other_label'])]
        assert pair[0]!=pair[1] and den in (64,128)
        x=X[idx];y=arr([int(row[f'x{i}'])*(H//256) for i in range(64)])
        l=np.maximum(0,x-H//den);h=np.minimum(H,x+H//den)
        assert ((l<=y)&(y<=h)).all()
        g=[T.winner(w,a) for w,a in zip([x,y],pair)]
        box=T.bounds(l,h,False,16)
        accepted=pair.copy();certs=[]
        for i in range(10):
            if i in pair:
                certs.append(('win',g[pair.index(i)],0));continue
            ab=[]
            for a in pair:
                co=arr([0]*10);co[a]=MUL;co[i]=-MUL
                ab.append(T.exclude(box,co))
            lb=max(ab);it=0
            if lb<=0:
                val=P.get(f'{k}.{i}',[])
                if len(val)==64:
                    w=arr(val)*(H//MUL)
                    assert ((l<=w)&(w<=h)).all()
                    hit=T.winner(w,i)
                    accepted.append(i);certs.append(('win',hit,0));continue
                if len(val)==10:
                    co=arr(val)
                    assert co[i]==0 and min(co)>=0 and sum(co)==MUL
                    co[i]=-MUL
                    lb,it=T.refine(l,h,co)
                if lb<=0:
                    bad.append((k,name,idx,den,i,lb/(MUL*Y*B*V),it))
            certs.append(('out',lb*10**9//(MUL*Y*B*V),it))
        accepted.sort()
        for j,(kind,gap,it) in enumerate(certs):log.append([k,name,idx,den,j,kind,gap,it])
        safe=[j for j,(kind,gap,it) in enumerate(certs) if kind=='win' or gap<=200000000]
        masks.append([name,idx,den,len(accepted),sum(1<<a for a in accepted),'-'.join(map(str,accepted)),
                      len(safe),sum(1<<a for a in safe),'-'.join(map(str,safe))])
        edges.update((name,den,a,b) for a,b in combinations(accepted,2))
    print('size',Counter((a[2],a[3]) for a in masks))
    print('open',len(bad),bad[:20])
    assert not bad
    print('conservative sets',Counter(a[6] for a in masks))
    assert len(log)==4780 and min(r[-2] for r in log)>0
    emit('classes.csv','model digits_index den count mask classes safe_count safe_mask safe_classes',masks)
    emit('checks.csv','row model digits_index den class status lower_e9 refinements',log)
    emit('edges.csv','model den left right boxes',[list(k)+[v] for k,v in sorted(edges.items())])
if __name__=='__main__':main()
