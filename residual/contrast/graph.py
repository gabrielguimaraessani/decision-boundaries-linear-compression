"""Compute exact rank of the class-contrast coefficient span within each teacher."""
from verify import *
P=2**31-1
def rank(A):
    A=A.copy()%P
    m=0
    for j in range(A.shape[1]):
        if m==len(A):break
        i=next((k for k in range(m,len(A)) if A[k,j]),None)
        if i is None:continue
        A[[m,i]]=A[[i,m]]
        A[m]=(A[m]*pow(A[m,j],-1,P))%P
        for t in range(m+1,len(A)):
            A[t]=(A[t]-A[t,j]*A[m])%P
        m+=1
    return m
def graph():
    assert __debug__
    with (OUT/'classes.csv').open() as f:cases=list(csv.DictReader(f))
    records=[]
    for den in [128,64,0]:
        total=Counter();union=set()
        for file in sorted((G/'arrays').glob('base*.npz')):
            rows=[r for r in cases if r['model']==file.stem and int(r['den']) in ([64,128] if den==0 else [den])]
            masks=[[int(i) for i in r['classes'].split('-')] for r in rows]
            edges=sorted(set(k for mask in masks for k in combinations(mask,2)))
            union.update(edges)
            with np.load(file) as z:
                output=scaled(np.vstack((z['V'],z['d'])),V)
            si=len(output)
            assert rank(output)==10
            inc=arr([[int(i==a)-int(i==b) for i in range(10)] for a,b in edges])
            k=rank(inc)
            orig=si*10
            kept=si*len(set(v for mask in masks for v in mask))
            ne=sum(len(v)-1 for v in masks)
            direct=sum(len(v) for v in masks)
            components=[{j} for j in range(10)]
            for a,b in edges:
                pair=[z for z in components if a in z or b in z]
                if len(pair)==2:
                    for z in pair:components.remove(z)
                    components.append(set.union(*pair))
            assert k==10-len(components)
            basis=arr([output[:,min(z)]-output[:,t] for z in components for t in sorted(z) if t!=min(z)])
            assert rank(basis)==k
            fp32=((basis.astype(float)/V).astype(np.float32).astype(float)*V==basis)
            counts=dict(cases=len(masks),edge_count=len(edges),span=k,original=orig,forest=si*k,roundloss=int((~fp32).sum()),full_macs=(si-1)*len(masks)*10,select_macs=(si-1)*direct,contrast_macs=(si-1)*ne,selected_original=kept,conservative_macs=(si-1)*sum(int(t['safe_count']) for t in rows))
            total.update(counts)
            records.append([file.stem,den,*counts.values(),'/'.join(''.join(map(str,sorted(z))) for z in sorted(components,key=min))])
        print(den,len(union),'unique unordered pairs',total)
    emit('graph.csv','model den '+' '.join(counts.keys())+' components',records)
if __name__=='__main__':graph()
