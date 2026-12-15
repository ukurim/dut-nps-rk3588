"""Same resident G0 front, same original/candidate inputs, three back schedules."""
from pathlib import Path
import ctypes as C
from contextlib import ExitStack,closing
import hashlib
import json
import os
import sys
from time import perf_counter_ns as now
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from core_masks import open_nps_graph
from split_runtime import SplitBackend
from nps_sample import do_frame,R0,FullMotion,MODELS,ThreadPoolExecutor,SCORE
from motion import Motion,rgb_canvas,residual_canvas
from detect import nms

def stats(x): return dict(n=len(x),mean=float(np.mean(x)),p95=float(np.percentile(x,95)))

def stats_rows(rows,keys):
    return {key:stats([row[key] for row in rows]) for key in keys}

def main():
    os.sched_setaffinity(0,{4,5,6,7})
    cv2.setNumThreads(4)
    lib=C.CDLL(str(HERE.parents[1]/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so'))
    lib.opencv_threads(4)
    for name in ('LK87_SKIP_GRID','LK87_PAIR_FALLBACK','LK87_STRIPE_RESCUE','LK_OVERLAP_FULL_PYRAMID','LK_RESCUE_OWN_LANES','LK_RESCUE_BIG','LK_STRIPE_FIRST_REFRESH'):
        os.environ[name]='1'
    files=sorted((MODELS.parent/'example').glob('*.jpg'))
    assert len(files)==2
    imgs=[cv2.imread(str(f)) for f in files]
    rgbs=[np.ascontiguousarray(x[:,:,::-1]) for x in imgs]
    geos=[rgb_canvas(x)[1] for x in imgs]
    m=Motion('lk')
    planes=[np.rint(residual_canvas(m.step(x),geo)*255).astype(np.uint8) for x,geo in zip(imgs,geos)]
    stats0=[];validation=[]
    sample=json.loads((MODELS.parent/'example_reference.json').read_text())['detections']
    with ExitStack() as stack:
        g=open_nps_graph(stack,3,3)
        orig=g.suffix
        split=SplitBackend(stack,g)
        rng=np.random.RandomState(261126)
        for key,img,plane in [(f.name,r,p) for f,r,p in zip(files,rgbs,planes)]+[
                ('one_lsb',rgbs[1],np.zeros_like(planes[1])),('dense',rgbs[1],rng.randint(0,256,planes[1].shape).astype(np.uint8))]:
            if key=='one_lsb':plane[10,300]=1
            feats=g.prefix(img)
            before={n:x.copy() for n,x in orig(feats,plane).items()}
            bd=g.decoder.run(None,before)[0].copy()
            after=split.run(feats,plane)
            ad=g.decoder.run(None,after)[0]
            # Compare all six RKNN output tensors, decoded cells above threshold and boxes after NMS.
            match=(bd[:,4]>.005)==(ad[:,4]>.005)
            selected=(bd[:,4]>.005)|(ad[:,4]>.005)
            aa=nms(ad,conf=SCORE);bb=nms(bd,conf=SCORE)
            metrics={}
            for n,b in before.items():
                diff=np.abs(after[n].astype(np.float32)-b.astype(np.float32))
                metrics[n]=dict(different=int(np.count_nonzero(diff)),max=float(diff.max()),elements=diff.size)
            validation.append(dict(input=key,heads=metrics,gate_mismatches=int(np.count_nonzero(~match)),
                retained=int(np.count_nonzero(selected)),max_decoded_px=float(np.max(np.abs(bd[:,:4]-ad[:,:4])[:, :,selected[0]],initial=0.)),
                selected_before=len(bb),selected_after=len(aa),nms_xyxy_delta=None if aa.shape!=bb.shape else float(np.abs(aa[:,:4]-bb[:,:4]).max(initial=0.))))
        (HERE/'board_parity.json').write_text(json.dumps(validation,indent=2)+'\n')
        print('PARITY',[(r['input'],r['gate_mismatches'],r['nms_xyxy_delta']) for r in validation],flush=True)
        r0=R0(stack); worker=stack.enter_context(ThreadPoolExecutor(1))
        native_pool=split.pool
        modes=['monolith_01','split_serial','split_parallel']
        for rep in range(2):
            for mode in modes[::1 if rep==0 else -1]:
                g.suffix=orig if mode=='monolith_01' else split.run
                split.pool=native_pool if mode=='split_parallel' else None
                for i in range(-2,10):
                    with closing(FullMotion(True,True)) as motion:
                        for ix,(rgb,geom) in enumerate(zip(rgbs,geos)):
                            det,s,_=do_frame(g,motion,worker,r0,rgb,geom,SCORE)
                            if ix==1:
                                assert len(det)==len(sample)==1,(mode,det)
                                max_px=max(abs(a-b) for a,b in zip(det[0]['xyxy'],sample[0]['xyxy']))
                                score_delta=abs(det[0]['score']-sample[0]['score'])
                                assert max_px<=2 and score_delta<=.03,(mode,det)
                                timings=g.timings[-1]
                                if i>=0:
                                    s.update(mode=mode,rep=rep,i=i,max_px=max_px,score_delta=score_delta)
                                    if mode!='monolith_01':
                                        for tag in ('motion_encoder','p2_run','p34_run'):
                                            t=timings[tag]; s[tag+'_ms']=(t[1]-t[0])/1e6
                                        s['overlap_ms']=timings['parallel_us']/1000
                                    stats0.append(s)
                print(rep,mode,flush=True)
        values={}
        for mode in modes:
            group=[r for r in stats0 if r['mode']==mode]
            values[mode]=stats_rows(group,[k for k in group[0] if k.endswith('_ms')])
        (HERE/'split_measurement.json').write_text(json.dumps(dict(summary=values,raw=stats0,validation=validation),indent=2)+'\n')
        print({k:{s:round(v[s]['mean'],4) for s in ('bridge_and_back_ms','rgb_to_refined_ms','rgb_to_coarse_ms')} for k,v in values.items()})
if __name__=='__main__':main()
