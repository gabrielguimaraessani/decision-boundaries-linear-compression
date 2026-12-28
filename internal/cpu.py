"""Specialized C++17 full inference replay. Add --time to replace time logs."""
from evaluate import *
import os,ctypes as ct,json,tempfile,subprocess
timing='--time' in sys.argv
flags=['-std=c++17','-O3','-march=native','-mprefer-vector-width=512','-ffp-contract=fast','-fopenmp-simd','-fPIC','-shared']
def run():
    assert __debug__
    cpus=sorted(os.sched_getaffinity(0));cpu=cpus[len(cpus)//2]
    os.sched_setaffinity(0,{cpu})
    with tempfile.TemporaryDirectory() as tmp:
        lib=str(Path(tmp)/'forward.so')
        subprocess.run(['g++',*flags,str(root/'kernel.cpp'),'-o',lib],check=True)
        L=ct.CDLL(lib)
        fn=L.classify;I=ct.c_int;F=ct.POINTER(ct.c_float);B=ct.POINTER(ct.c_uint8)
        fn.argtypes=[I,I,F,F,B,I,I];fn.restype=None
        log=[];acc=[];models={}
        def flat(a):return np.ascontiguousarray(np.concatenate([f.ravel() for f in a]),dtype=np.float32)
        files=sorted((root/'teachers').glob('net*.npz'))
        x,y,tr,va,te=split()
        for file in files:
            name=file.stem;net=loadnet(file);w=net[2].shape[1]
            options=[(0,w,'teacher',flat(net))]
            for r in RANKS:
                for g,kind in enumerate(FAMILIES,1):
                    st=load_student(root/'students'/f'{name}_{r}_{kind}.npz')
                    model=flat(net[:2]+st+net[-2:])
                    options.append((g,r,kind,model))
            models[name]=options
            for group,ids,inputs in datasets():
                X=np.ascontiguousarray(inputs);n=len(X);o=np.empty(n,'uint8')
                for g,k,form,m in options:
                    fn(g,k,m.ctypes.data_as(F),X.ctypes.data_as(F),o.ctypes.data_as(B),n,1)
                    assert o.max()<10
                    if g==0:target=o.copy()
                    acc.append((name,w,group,form,k,n,np.sum(o==y[ids]),np.sum(o!=target),m.nbytes))
        df=pd.DataFrame(acc,columns='model width split family budget n correct changed bytes'.split())
        out=root/'results';filename=out/'compiled.csv'
        orig=pd.read_csv(out/'evaluation.csv')
        u=df[df.family!='teacher'].merge(orig,on=['model','width','split','family','budget'],validate='1:1')
        assert np.array_equal(u['bytes'],u.student_bytes)
        print('Cross-kernel absolute count differences',int(abs(u.changed-u.changes).sum()),int(abs(u.correct-u.student_correct).sum()),flush=True)
        if not timing:
            pd.testing.assert_frame_equal(df,pd.read_csv(filename));print('Compiled replay passed');return
        df.to_csv(filename,index=False)
        seeds=[832,833,834]
        for seed in seeds:
            rng=np.random.default_rng(seed)
            for name in rng.permutation(list(models)):
                opts=models[name];X=np.ascontiguousarray(x[rng.permutation(te)]);n=len(X)
                o=np.empty(n,'uint8');args=[(g,k,m.ctypes.data_as(F),X.ctypes.data_as(F),o.ctypes.data_as(B),n,2) for g,k,f,m in opts]
                for ri in range(-1,7):
                    for j in rng.permutation(len(opts)):
                        par=args[j];start=time.perf_counter_ns();fn(*par);elapsed=time.perf_counter_ns()-start
                        if ri>=0:log.append([name,opts[j][2],opts[j][1],seed,ri,elapsed/(2*n),int(o.sum())])
            print('timed seed',seed,flush=True)
        pd.DataFrame(log,columns='model family budget seed repeat ns checksum'.split()).to_csv(out/'timings.csv',index=False)
        machine=dict(compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=flags,cpu=next(l.split(':')[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),affinity=cpu,python=sys.version,seeds=seeds)
        (out/'machine.json').write_text(json.dumps(machine,indent=2)+'\n')
if __name__=='__main__':run()
