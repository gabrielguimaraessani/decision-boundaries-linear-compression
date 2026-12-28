"""Reuse the compiled refined quadratic replacement with no dense teacher, catalog or student fit."""
from pathlib import Path
import ctypes as ct,subprocess,tempfile,sys
import numpy as np
from sklearn.datasets import load_digits
def demo():
    assert sys.byteorder=='little'
    base=Path(__file__).resolve().parent
    data=load_digits();ids=np.load(base/'refined/test.npy')
    x=np.ascontiguousarray(data.data[ids]/16,dtype='float32')
    out=np.empty(len(ids),dtype='uint8')
    F=ct.POINTER(ct.c_float);B=ct.POINTER(ct.c_uint8)
    total=0;count=0
    with tempfile.TemporaryDirectory() as folder:
        lib=str(Path(folder)/'block.so')
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-mprefer-vector-width=512','-ffp-contract=fast','-fopenmp-simd','-shared','-fPIC',str(base/'kernel.cpp'),'-o',lib],check=True)
        C=ct.CDLL(lib);op=C.classify
        op.argtypes=[ct.c_int,ct.c_int,F,F,B,ct.c_int,ct.c_int];op.restype=None
        for f in sorted((base/'refined').glob('net*.bin')):
            weights=np.fromfile(f,dtype='<f4')
            assert weights.nbytes==75912 and np.isfinite(weights).all()
            op(2,24,weights.ctypes.data_as(F),x.ctypes.data_as(F),out.ctypes.data_as(B),len(x),1)
            assert out.max()<10
            correct=int((data.target[ids]==out).sum())
            total+=correct;count+=len(x)
            print(f.stem,correct,len(x))
    print('Correct predictions over repeated use of the same test images',total,'/',count)
    return total,count
if __name__=='__main__':demo()
