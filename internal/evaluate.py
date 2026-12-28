"""Use validation only for family choice. Keep the test rows out of the fits."""
from distill import *
import pandas as pd
def datasets():
    x,y,tr,va,te=split()
    rng=np.random.default_rng(39123)
    noisy=np.clip(x[te]+.08*rng.standard_normal(x[te].shape),0,1).astype('float32')
    shift=np.zeros_like(noisy).reshape(-1,8,8)
    shift[:,:,1:]=x[te].reshape(-1,8,8)[:,:,:-1]
    return [('validation',va,x[va]),('test',te,x[te]),('noise',te,noisy),('shift',te,shift.reshape(-1,64))]
def evaluate_all():
    records=[];selected=[];details={}
    x,y,tr,va,te=split()
    for path in sorted((root/'teachers').glob('net*.npz')):
        model=path.stem;net=loadnet(path)
        width=net[2].shape[1];D=net[-2];b=net[-1]
        h0,t0,_=layers(x[tr],net)
        sizes=4*sum(v.size for v in net)
        keep=4*sum(z.size for z in net[:2]+net[-2:])
        for r in RANKS:
            students={f:load_student(root/'students'/f'{model}_{r}_{f}.npz') for f in FAMILIES}
            for domain,ids,X in datasets():
                H,T,Z=layers(X,net);winner=Z.argmax(1)
                denom=np.linalg.norm(T-t0.mean(0))
                label=y[ids];scores=[]
                for f,s in students.items():
                    out=evaluate(H,s,f);logits=act(out)@D+b
                    pred=logits.argmax(1);err=out-T
                    rel=np.linalg.norm(err)/denom
                    changed=(pred!=winner)
                    costs=Z.max(1)-Z[np.arange(len(pred)),pred]
                    cm=float(np.linalg.norm((logits-Z)-(logits-Z).mean(1,keepdims=True))/np.linalg.norm(Z-Z.mean(1,keepdims=True)))
                    raw=[model,width,r,f,domain,len(pred),int((label==winner).sum()),int((label==pred).sum()),int(changed.sum()),float(rel),cm,float(costs.mean()),float(costs.max()),sizes,keep+4*sum(u.size for u in s)]
                    records.append(raw)
                    scores.append((int(changed.sum()),float(rel),f))
                    details[f'{model}_{r}_{f}_{domain}']=np.column_stack((ids,label,winner,pred,costs,np.sum(err*err,axis=1))).astype('float64')
                if domain=='validation':
                    selected.append([model,r,min(scores)[2],min(scores,key=lambda t:(t[1],t[0],t[2]))[2]])
    d=pd.DataFrame(records,columns='model width budget family split n teacher_correct student_correct changes nrmse logit_nrmse avg_loss max_loss original_bytes student_bytes'.split())
    s=pd.DataFrame(selected,columns=['model','budget','by_label','by_hidden'])
    d=d.merge(s,on=['model','budget'])
    d.to_csv(root/'results/evaluation.csv',index=False,float_format='%.10f')
    s.to_csv(root/'results/selection.csv',index=False)
    np.savez_compressed(root/'results/individual.npz',**details)
    print(s[s.budget==24].to_string(index=False))
    for name in ['test','noise','shift']:
        u=d[d.split==name]
        print(name)
        agg=u.groupby(['budget','family']).agg(err=('nrmse','median'),logit=('logit_nrmse','median'),teacher=('teacher_correct','sum'),student=('student_correct','sum'),changed=('changes','sum'),avg_loss=('avg_loss','mean'),mem=('student_bytes','sum'),original=('original_bytes','sum'))
        print((agg if name=='test' else agg.loc[24]).round(5).to_string())
if __name__=='__main__':evaluate_all()
