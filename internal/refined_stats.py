"""Paired image-level sensitivity, keeping all 15 outcomes for each sampled image."""
from evaluate import *
def main():
    x,y,tr,va,te=split()
    rng=np.random.default_rng(164688)
    weights=rng.multinomial(360,[1/360]*360,size=20000).astype(float)/360
    rows=[];arrays={}
    with np.load(root/'results/individual.npz') as d:
        for splitname,ids,X in datasets():
            totals={key:[] for key in ['teacher','linear','square80','square5120']}
            for f in sorted((root/'teachers').glob('net*.npz')):
                net=loadnet(f)
                st=load_student(root/'refits'/f'{f.stem}_5120.npz')
                H,T,Z=layers(X,net);true=Z.argmax(1)
                a=(act(evaluate(H,st,'square'))@net[-2]+net[-1]).argmax(1)
                pred={'teacher':true,'square5120':a}
                for name,form in [('linear','linear'),('square80','square')]:
                    orig=d[f'{f.stem}_24_{form}_{splitname}']
                    assert np.array_equal(true,orig[:,2]) and np.array_equal(ids,orig[:,0])
                    pred[name]=orig[:,3].astype(int)
                for name,p in pred.items():
                    totals[name].append(np.stack([p!=true,p==y[ids],Z.max(1)-Z[np.arange(len(ids)),p]]).astype('float64'))
                arrays[f'{f.stem}_{splitname}']=np.column_stack([ids,y[ids],true,pred['linear'],pred['square80'],a])
            t={k:np.mean(z,axis=0) for k,z in totals.items()}
            if splitname=='test':
                print('Distinct test images with a disagreement',np.sum(t['square5120'][0]>0))
                print('Count from correct to wrong / wrong to correct',sum(int(((v[:,2]==v[:,1])&(v[:,-1]!=v[:,1])).sum()) for k,v in arrays.items() if k.endswith('_test')),sum(int(((v[:,2]!=v[:,1])&(v[:,-1]==v[:,1])).sum()) for k,v in arrays.items() if k.endswith('_test')))
            for name in ['teacher','linear','square80']:
                for metric,vec in zip(['change','accuracy','regret'],t['square5120']-t[name]):
                    lo,hi=np.quantile(weights@vec,[.025,.975])
                    rows.append((splitname,name,metric,vec.mean(),lo,hi))
    df=pd.DataFrame(rows,columns='split subtract metric value low high'.split())
    df.to_csv(root/'results/refined_paired.csv',index=False,float_format='%.12f')
    np.savez_compressed(root/'results/refined_predictions.npz',**arrays)
    print(df[df.split=='test'].to_string(index=False))
if __name__=='__main__':main()
