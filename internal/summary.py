from train_nets import *
import pandas as pd
def summarize():
    place=root/'results'
    d=pd.read_csv(place/'evaluation.csv')
    t=pd.read_csv(place/'timings.csv')
    assert len(t)==5040 and len(d)==900 and (t.ns>0).all()
    assert (t.groupby(['model','budget','family']).size()==21).all()
    assert (t.groupby(['model','budget','family']).checksum.nunique()==1).all()
    a=t.groupby(['model','budget','family'],as_index=False).ns.median()
    u=a[a.family=='teacher'][['model','ns']].rename(columns={'ns':'dense_ns'})
    a=a.merge(u,on='model');a['speed']=a.dense_ns/a.ns
    assert (d.n==360).all()
    d=d.merge(a,on=['model','budget','family'],validate='m:1')
    rows=[]
    for key,x in d.groupby(['budget','split']):
        for f,z in [*x.groupby('family'),('by_hidden',x[x.family==x.by_hidden]),('by_label',x[x.family==x.by_label])]:
            assert len(z)==15
            rows.append([*key,f,z.n.sum(),z.changes.sum(),z.teacher_correct.sum(),z.student_correct.sum(),z.nrmse.median(),z.logit_nrmse.median(),z.avg_loss.mean(),z.max_loss.max(),z.original_bytes.sum(),z.student_bytes.sum(),100*(1-z.student_bytes.sum()/z.original_bytes.sum()),z.speed.median(),z.speed.quantile(.25),z.speed.quantile(.75),sum(z.speed>1),z.ns.median(),z.dense_ns.median()])
    summary=pd.DataFrame(rows,columns='budget split family n changed teacher_correct student_correct rel_hidden rel_logit mean_regret worst_regret teacher_bytes student_bytes saved_pct speed q1 q3 faster ns teacher_ns'.split())
    summary.loc[summary.split!="test",["speed","q1","q3","faster","ns","teacher_ns"]]=np.nan
    summary.to_csv(place/'summary.csv',index=False,float_format='%.9f')
    d=d[d.split=='test'];d.to_csv(place/'test_models.csv',index=False,float_format='%.9f')
    print(summary.query('budget==24 and split=="test"').round(4).to_string(index=False))
    print(d.query('budget==24 and family=="square"').groupby('width')[['speed','changes','nrmse']].agg(['median','sum']).round(4))
    # Resample images, carrying each image's 15 correlated model outcomes together.
    out=[]
    with np.load(place/'individual.npz') as f:
        names=sorted(set(d.model))
        rng=np.random.default_rng(164688)
        repeats=20000
        count=rng.multinomial(360,[1/360]*360,size=repeats).astype(float)/360
        for split in ['test','noise','shift']:
            a={}
            for form in ['square','linear','hinge','relu','rational']:
                vals=np.stack([f[f'{name}_24_{form}_{split}'] for name in names])
                assert (vals[:,:,0]==vals[0,:,0]).all()
                a[form]=np.array([(vals[:,:,2]!=vals[:,:,3]).mean(0),(vals[:,:,1]==vals[:,:,3]).mean(0),(vals[:,:,1]==vals[:,:,2]).mean(0),vals[:,:,4].mean(0)])
            assert np.array_equal(a['linear'][2],a['square'][2])
            def save(contrast,metric,x):
                lo,hi=np.quantile(count@x,[.025,.975])
                out.append([split,contrast,metric,x.mean(),lo,hi])
            save('square','label_change',a['square'][0])
            save('square_minus_teacher','accuracy',a['square'][1]-a['square'][2])
            for form in ['linear','hinge','relu','rational']:
                save('square_minus_'+form,'label_change',a['square'][0]-a[form][0])
                save('square_minus_'+form,'regret',a['square'][3]-a[form][3])
    pd.DataFrame(out,columns='split comparison metric estimate low high'.split()).to_csv(place/'paired.csv',index=False,float_format='%.10f')
    print(out[:4])
if __name__=='__main__':summarize()
