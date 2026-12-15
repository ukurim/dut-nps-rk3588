"""Compare deployed 160 and 640 motion paths on the same MPP-decoded NPS frames."""
import argparse
from contextlib import ExitStack, closing
import ctypes as C
import json
from pathlib import Path
from concurrent.futures import Future
import numpy as np
from nps_video import setup_motion, video_info
from nps_sample import distribution, FullMotion, now
from replay import Board, MotionTrace, Ready

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--frames',type=int,default=120)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.input.resolve()
    meta=video_info(path)
    setup_motion(meta['codec_name'])
    def half(board,rgb):
        gray=C.c_int64();trace=MotionTrace()
        affine=np.empty((2,3),np.float64);plane=np.empty((160,160),np.uint8)
        args=(board.motion,rgb.ctypes.data,*rgb.shape[:2],None,affine.ctypes.data,plane.ctypes.data,C.byref(gray),Ready(lambda:None),C.byref(trace))
        board.call('motion_run_profiled',*args)
        return affine,gray.value,trace
    def full(engine,rgb):
        early=Future();traces=[]
        engine.step(rgb,early,traces)
        return early.result()[0],early.gray_ready,traces[0]
    records=[]
    # Each branch maintains its own complete chronological LK state. Reverse the
    # order every frame to distribute effects of cache residency and the decoder.
    with ExitStack() as stack:
        board=stack.enter_context(closing(Board(4,True,'rgb',True,'both')))
        engine=stack.enter_context(closing(FullMotion(True,True)))
        board.call('mot_start_window',board.capture,bytes(path),args.frames,0)
        for i in range(1,args.frames+1):
            rgb,(pts,_,_,_)=board.pull(0)
            pair={}
            jobs=(('half160',half,board),('full640',full,engine))
            for name,func,state in jobs[::1 if i%2 else -1]:
                start=now();affine,gray,t=func(state,rgb)
                marks=list(t.residual_marks)
                ms=lambda a,b:(b-a)/1e6
                pair[name]=dict(affine=affine.tolist(),tracked=t.tracked_points,inliers=t.inliers,
                                gray_ms=ms(start,gray),lk_ms=ms(gray,t.affine_ready),
                                align_mask_diff_ms=ms(marks[0],marks[4]),blur_ms=ms(marks[4],marks[5]),
                                scale_pad_ms=ms(marks[5],marks[7]),residual_ms=ms(t.residual_start,t.residual_done),
                                motion_ready_ms=ms(start,t.residual_done))
            if pair['half160']['affine']!=pair['full640']['affine'] or pair['half160']['inliers']!=pair['full640']['inliers']:
                raise ValueError(f'LK mismatch on frame {i}')
            records.append(dict(frame=i,pts=pts,first='half160' if i%2 else 'full640',**pair))
    groups={}
    for label,items in [('all',records),('has_predecessor',records[1:])]:
        if not items:continue
        groups[label]={arm:{k:distribution([r[arm][k] for r in items]) for k in items[0][arm] if k.endswith('_ms')}
                       for arm in ('half160','full640')}
    (args.out/'motion_result.json').write_text(json.dumps(dict(input=str(path),source_meta=meta,count=len(records),
        scope='same MPP/RGA native frame, alternating single motion engine at a time; no G0/R0 activity',
        identical_affines=len(records),stats=groups,frames=records),indent=2)+'\n')
    print(json.dumps(groups,indent=2))
if __name__=='__main__':run()
