"""Post-hoc iteration-budget sensitivity, fixed quadratic architecture r=24."""
from evaluate import *
def sensitivity(file):
    x,y,tr,va,te=split()
    net=loadnet(file)
    H,Y,_=layers(x[tr],net)
    p=prep(H.astype(float),Y.astype(float))
    rows=[]
    for steps in [20,80,320,1280,5120]:
        start=time.perf_counter()
        s,it=make(p,24,'square',steps)
        elapsed=time.perf_counter()-start
        if steps==80:
            orig=load_student(root/'students'/f'{file.stem}_24_square.npz')
            assert all(np.array_equal(u,v) for u,v in zip(s,orig))
        else:
            np.savez(root/'refits'/f'{file.stem}_{steps}.npz',**dict(zip(('P','q','U','C','b'),s)))
        for group,ids,X in [('fit',tr,x[tr]),*datasets()]:
            h,t,z=layers(X,net)
            out=evaluate(h,s,'square')
            pred=(act(out)@net[-2]+net[-1]).argmax(1)
            loss=z.max(1)-z[np.arange(len(pred)),pred]
            rows.append((file.stem,steps,it,group,len(pred),np.linalg.norm(out-t)/np.linalg.norm(t-Y.mean(0)),sum(pred!=z.argmax(1)),sum(pred==y[ids]),loss.mean(),loss.max(),elapsed))
    return rows
if __name__=='__main__':
    (root/'refits').mkdir(exist_ok=True)
    files=sorted((root/'teachers').glob('net*.npz'))
    with ProcessPoolExecutor(3) as pool:rows=sum(pool.map(sensitivity,files),[])
    df=pd.DataFrame(rows,columns='model steps it split n nrmse changed correct mean_regret max_regret seconds'.split())
    df.to_csv(root/'results/sensitivity.csv',index=False,float_format='%.10f')
    print(df.groupby(['split','steps']).agg(nrmse=('nrmse','median'),changes=('changed','sum'),correct=('correct','sum'),avg=('mean_regret','mean'),max_loss=('max_regret','max'),iterations=('it','median'),seconds=('seconds','median')).round(6).to_string())
