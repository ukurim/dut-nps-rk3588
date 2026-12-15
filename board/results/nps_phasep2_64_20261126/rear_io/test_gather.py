"""Check dense, empty and threshold-adjacent FP16 regression gathers, including the final pixel."""
import ctypes as C
from pathlib import Path
import numpy as np

def main():
    fn=C.CDLL(str(Path(__file__).with_name('gather.so').resolve())).gather_p2
    fn.argtypes=[C.c_void_p]*4+[C.c_int]
    fn.restype=None
    cells=160*160
    rng=np.random.default_rng(3588)
    blocked=rng.integers(0,65536,(8,cells,8),dtype=np.uint16)
    expected=blocked.transpose(0,2,1).reshape(64,cells)
    cls=np.zeros((cells,8),dtype=np.float16)
    boundary=np.float16(np.log(.005/(1-.005)))
    for case in ('empty','dense','edge','last'):
        cls[:,0]=-12 if case in ('empty','last') else 0
        if case=='last':
            cls[-1,0]=1
        if case=='edge':
            cls[:,0]=np.resize(np.asarray([np.nextafter(boundary,np.float16(-np.inf)),boundary,
                                             np.nextafter(boundary,np.float16(np.inf))],np.float16),cells)
        out=np.full_like(expected,0xffff)
        scores=np.empty(cells,dtype=np.float16)
        fn(blocked.ctypes.data,cls.ctypes.data,out.ctypes.data,scores.ctypes.data,cells)
        active=cls[:,0].astype(np.float32)>=np.float32(np.log(.005/(1-.005)))
        assert np.array_equal(scores,cls[:,0])
        assert np.array_equal(out[:,active],expected[:,active]) and np.all(out[:,~active]==0xffff)
        print(case,int(active.sum()))
if __name__=='__main__':
    main()
