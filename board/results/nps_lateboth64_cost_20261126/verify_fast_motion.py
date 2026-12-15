"""Compare the two native residuals on identical images, confirming each LK matrix first."""
import argparse
import ctypes as C
from concurrent.futures import Future
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'g0_dual_r0_640'))
from motion_pair import FullMotion


def selected_frames(clip, maximum):
    if clip == 'example':
        bundle=HERE.parents[2]/'RK3588_NPS_LateBoth64_AdaptedR0_20261126/example'
        for path in sorted(bundle.glob('*.jpg')):
            yield path.name,cv2.imread(str(path))
        return
    path=HERE.parent/'g0_dual_r0_640/improved_mot/risk_ablation/video'/f'UAVSwarm-{clip}.mp4'
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f'Could not open {path}')
    try:
        for i in range(1,maximum+1):
            ok,bgr=cap.read()
            if not ok: raise ValueError(f'{path} frame {i}')
            yield i,bgr
    finally:
        cap.release()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--clips',nargs='+',default=['example','39','87'])
    parser.add_argument('--frames',type=int,default=20)
    args=parser.parse_args()
    # The check is CPU-only. Pinning the compile/validation process to one little
    # core is allowed. Use the identical processing and CPU policy for both arms.
    for name in ('LK87_SKIP_GRID','LK87_PAIR_FALLBACK','LK87_STRIPE_RESCUE','LK_OVERLAP_FULL_PYRAMID',
                 'LK_STRIPE_FIRST_REFRESH','LK_RESCUE_OWN_LANES'):
        os.environ[name]='1'
    os.environ.pop('LK_RESCUE_BIG',None)
    native=C.CDLL(str(HERE.parent/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so'))
    native.opencv_threads(1)
    cv2.setNumThreads(1)
    examples={}
    for clip in args.clips:
        regular,fast=FullMotion(False,False),FullMotion(False,True)
        rows=[]
        try:
            for frame,bgr in selected_frames(clip,args.frames):
                rgb=np.ascontiguousarray(bgr[:,:,::-1])
                outputs=[]
                for engine in (regular,fast):
                    early=Future()
                    traces=[]
                    engine.step(rgb,early,traces)
                    matrix,plane,_,_=early.result()
                    outputs.append((matrix,plane,traces[0]))
                (a,ref,tr),(b,trial,t)=outputs
                np.testing.assert_array_equal(a,b)
                marks=list(t.residual_marks)
                delta=np.abs(ref.astype(np.int16)-trial.astype(np.int16))
                rows.append(dict(frame=frame,fast=marks[0]<marks[1]==marks[2]==marks[3]==marks[4],
                                 affine_max_abs=float(np.abs(a-b).max()),max_lsb=int(delta.max()),
                                 sum_lsb=int(delta.sum()),different=int(np.count_nonzero(delta)),
                                 greater_1=int(np.count_nonzero(delta>1)),pixels=delta.size))
        finally:
            regular.close()
            fast.close()
        measured=rows[1:]   # first plane is necessarily black
        total=sum(row['pixels'] for row in measured)
        examples[clip]=dict(frames=len(rows),non_initial=len(measured),
                            fast_hits=sum(row['fast'] for row in measured),
                            mean_lsb=sum(row['sum_lsb'] for row in measured)/total,
                            max_lsb=max(row['max_lsb'] for row in measured),
                            pixel_fraction_changed=sum(row['different'] for row in measured)/total,
                            pixel_fraction_changed_by_more_than_one=sum(row['greater_1'] for row in measured)/total,
                            rows=rows)
    print(json.dumps(examples,indent=2))

if __name__=='__main__':
    main()
