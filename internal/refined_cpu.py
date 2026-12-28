"""Post-hoc fits. Export the best validation-NRMSE checkpoint for each teacher."""
from cpu import *
def main():
    cpus=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpus[len(cpus)//2]})
    result=root/'results'
    table=pd.read_csv(result/'sensitivity.csv')
    folder=root/'refined'
    folder.mkdir(exist_ok=True)
    x,y,tr,va,te=split()
    np.save(folder/'test.npy',te)
    def flat(t):return np.concatenate([m.ravel() for m in t]).astype('<f4')
    targets=[];entries=[];times=[]
    with tempfile.TemporaryDirectory() as tmp:
        lib=str(Path(tmp)/'opt.so')
        subprocess.run(['g++',*flags,str(root/'kernel.cpp'),'-o',lib],check=True)
        f=ct.CDLL(lib).classify
        I=ct.c_int;F=ct.POINTER(ct.c_float);B=ct.POINTER(ct.c_uint8)
        f.argtypes=[I,I,F,F,B,I,I];f.restype=None
        for file in sorted((root/'teachers').glob('net*.npz')):
            name=file.stem;net=loadnet(file);sub=table[table.model==name]
            best=int(sub[sub.split=='validation'].sort_values(['nrmse','steps']).iloc[0].steps)
            models={0:flat(net)}
            for i in sorted(sub.steps.unique()):
                st=load_student(root/'students'/f'{name}_24_square.npz' if i==80 else root/'refits'/f'{name}_{i}.npz')
                buf=flat(net[:2]+st+net[-2:])
                assert buf.nbytes==75912
                models[i]=buf
                if i==best:buf.tofile(folder/(name+'.bin'))
            for group,idx,X in datasets():
                X=np.ascontiguousarray(X)
                pred=np.empty(len(idx),'uint8')
                for key,arr in models.items():
                    g,k=(2,24) if key else (0,net[2].shape[1])
                    f(g,k,arr.ctypes.data_as(F),X.ctypes.data_as(F),pred.ctypes.data_as(B),len(idx),1)
                    if key==0:base=pred.copy();continue
                    ch=int(np.sum(pred!=base));correct=int(np.sum(pred==y[idx]))
                    r=sub[(sub.steps==key)&(sub.split==group)].iloc[0]
                    assert ch==r.changed and correct==r.correct
                    entries.append((name,key,group,int(key==best),ch,correct))
            if timing:
                X=np.ascontiguousarray(x[te]);n=len(te)
                args={}
                for key in (0,best):
                    g,k=(2,24) if key else (0,net[2].shape[1])
                    args[key]=(g,k,models[key].ctypes.data_as(F),X.ctypes.data_as(F),pred.ctypes.data_as(B),n,3)
                for iteration in range(-2,21):
                    for key in ((0,best) if iteration%2 else (best,0)):
                        start=time.perf_counter_ns();f(*args[key]);ns=(time.perf_counter_ns()-start)/(n*3)
                        if iteration>=0:times.append((name,key,iteration,ns,int(pred.sum())))
    df=pd.DataFrame(entries,columns='model steps split chosen changed correct'.split())
    df.to_csv(result/'refined_compiled.csv',index=False)
    sel=df.query("chosen==1")
    print(sel.groupby('split')[['changed','correct']].sum())
    print(sel[sel.split=='test'].steps.value_counts())
    if timing:pd.DataFrame(times,columns='model steps rep ns checksum'.split()).to_csv(result/'refined_times.csv',index=False)
    s=pd.read_csv(result/'refined_times.csv')
    assert len(s)==630
    for a,g in s.groupby('model'):
        assert set(g.steps)=={0,sel[sel.model==a].iloc[0].steps}
    s=s.groupby(['model',s.steps>0]).ns.median().unstack()
    print('Timing ratio Q1, median, Q3', (s[False]/s[True]).quantile([.25,.5,.75]).values)
    chosen=table.merge(sel[['model','steps','split']])
    print(chosen.groupby('split').agg(nrmse=('nrmse','median'),mean=('mean_regret','mean'),worst=('max_regret','max')))
if __name__=='__main__':main()
