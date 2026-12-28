"""Build 15 complete 24-projection quadratic models without teacher hidden weights."""
from distill import *
def main():
    dr=root/'standalone';dr.mkdir(exist_ok=True)
    for f in sorted((root/'teachers').glob('net*.npz')):
        net=loadnet(f)
        comp=load_student(root/'students'/f'{f.stem}_24_square.npz')
        buf=np.concatenate([w.ravel() for w in net[:2]+comp+net[-2:]]).astype('<f4')
        assert buf.nbytes==75912
        buf.tofile(dr/(f.stem+'.bin'))
    te=split()[-1];np.save(dr/'test.npy',te)
if __name__=='__main__':main()
