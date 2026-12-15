"""Replay identical RGB on both C++ engines without opening MPP or RKNN devices."""
from concurrent.futures import Future
from pathlib import Path
import ctypes as C
import json
import os
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'g0_dual_r0_640'))
sys.path.insert(0,str(ROOT/'RK3588_NPS_LateBoth64_AdaptedR0_20261126'))
from motion import Motion, rgb_canvas, residual_canvas
from motion_pair import FullMotion
from replay import Ready, MotionTrace


def main():
    for flag in ('LK87_SKIP_GRID','LK87_PAIR_FALLBACK','LK87_STRIPE_RESCUE','LK_OVERLAP_FULL_PYRAMID',
                 'LK_STRIPE_FIRST_REFRESH','LK_RESCUE_BIG','LK_RESCUE_OWN_LANES'):
        os.environ[flag]='1'
    lib=C.CDLL(str(HERE.parent/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so'))
    lib.motion_open.restype=C.c_void_p
    lib.motion_close.argtypes=[C.c_void_p]
    lib.motion_overlap_corners.argtypes=[C.c_void_p,C.c_int]
    lib.motion_kernels.argtypes=[C.c_void_p,C.c_int,C.c_int]
    lib.motion_run_profiled.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p,
                                    C.c_void_p,C.POINTER(C.c_int64),Ready,C.POINTER(MotionTrace)]
    lib.mot_error.restype=C.c_char_p
    lib.opencv_threads(4)
    current=lib.motion_open()
    full=FullMotion(True)
    lib.motion_kernels(current,1,1)
    lib.motion_overlap_corners(current,1)
    reference=Motion('lk')
    rows=[]
    try:
        for i,path in enumerate(sorted((ROOT/'RK3588_NPS_LateBoth64_AdaptedR0_20261126/example').glob('*.jpg'))):
            bgr=cv2.imread(str(path))
            rgb=np.ascontiguousarray(bgr[:,:,::-1])
            trace=MotionTrace()
            half=np.empty((160,160),np.uint8)
            a=np.empty((2,3),np.float64)
            gray_stamp=C.c_int64()
            status=lib.motion_run_profiled(current,rgb.ctypes.data,*rgb.shape[:2],None,a.ctypes.data,
                                      half.ctypes.data,C.byref(gray_stamp),Ready(lambda:None),C.byref(trace))
            if status: raise RuntimeError(lib.mot_error().decode())
            early=Future()
            traces=[]
            full.step(rgb,early,traces)
            matrix,plane,_,_=early.result()
            np.testing.assert_array_equal(matrix,a)
            assert traces[0].tracked_points==trace.tracked_points and traces[0].inliers==trace.inliers
            m=np.eye(3); m[:2]=matrix
            reference._lk=lambda gray: m if i else None
            _,geo=rgb_canvas(bgr)
            expected=np.rint(residual_canvas(reference.step(bgr),geo)*255).astype(np.uint8)
            delta=np.abs(plane.astype(int)-expected.astype(int))
            rows.append(dict(image=path.name,tracked=trace.tracked_points,inliers=trace.inliers,
                             affine_max_abs=float(np.abs(matrix-a).max()),residual_max_lsb=int(delta.max()),
                             residual_mean_lsb=float(delta.mean()),diff_pixels=int(np.count_nonzero(delta)),
                             nonzero=int(np.count_nonzero(plane))))
        assert all(r['residual_max_lsb']<=1 for r in rows)
        print(json.dumps(rows,indent=2))
    finally:
        lib.motion_close(current)
        full.close()

if __name__=='__main__':
    main()
