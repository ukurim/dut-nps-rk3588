"""Verify packed bytes, source-frame lineage, head hashes and ordered published boxes."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from replay_dut import native_kernels

HERE=Path(__file__).resolve().parent


def packed_bytes():
    lib=native_kernels()
    lut=(np.arange(256,dtype=np.float32)/255).astype(np.float16)
    expected=np.arange(256,dtype=np.uint8).reshape(1,256,1).repeat(3,axis=2)
    rng=np.random.default_rng(8)
    patterns=(expected.repeat(2,axis=0).repeat(2,axis=1),
              rng.integers(0,256,(720,1280,3),dtype=np.uint8))
    for pattern in patterns:
        h,w=pattern.shape[:2]
        packed=np.empty((h//2,w//2,3),np.float16)
        lib.dut_pack_rgb2(pattern.ctypes.data,pattern.strides[0],packed.ctypes.data,w//2*3,w//2,h//2,lut.ctypes.data)
        np.testing.assert_array_equal(packed,lut[cv2.resize(pattern,(w//2,h//2))])
    zero=np.zeros(640*640,np.uint8)
    tail=zero.copy()
    tail[-1]=1
    dense=rng.integers(0,256,zero.size,dtype=np.uint8)
    for plane in (zero,tail,dense):
        packed=np.empty(plane.size,np.float16)
        active=np.zeros(1,np.float16)
        lib.pack_with_presence(plane.ctypes.data,packed.ctypes.data,lut.ctypes.data,plane.size,active.ctypes.data)
        np.testing.assert_array_equal(packed,lut[plane])
        assert active[0]==np.any(plane)
    return {'resize_patterns':2,'gate_cases':3}


def compare(a,b):
    assert len(a)==100 and len(b)==100
    result={}
    key=lambda f: (f['frame'],f['pts'],f['previous_pts'],f['active'])
    assert list(map(key,a)) == list(map(key,b))
    for name in a[0]['sha256']:
        result[name]=sum(x['sha256'][name]!=y['sha256'][name] for x,y in zip(a,b))
    assert not any(result.values()),result
    largest, count = 0., 0
    for x,y in zip(a,b):
        assert len(x['boxes'])==len(y['boxes'])
        if x['boxes']:
            u,v=np.array(x['boxes']),np.array(y['boxes'])
            np.testing.assert_array_equal(u[:,4],v[:,4])
            largest=max(largest,float(np.max(np.abs(u[:,:4]-v[:,:4]))))
            count+=len(u)
    assert largest<=5e-5,largest
    return dict(different_frames=result,box_count=count,confidence_exact=True,max_box_delta_px=largest)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path)
    a=cli.parse_args()
    baseline=HERE/'optimization_stage1/fixed_base.json'
    base=json.loads(baseline.read_bytes())['frames']
    checks={'packed_bytes':packed_bytes(),'fixed':{}}
    for where in ('optimization_stage1','optimization_stage3','optimization_stage4'):
        for path in sorted((HERE/where).glob('fixed_*.json')):
            if path!=baseline:
                checks['fixed'][str(path.relative_to(HERE))]=compare(base,json.loads(path.read_bytes())['frames'])
    data=json.dumps(checks,indent=2)+'\n'
    if a.out:
        a.out.write_text(data)
    print(data,end='')
