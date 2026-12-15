"""Original NPS frame-pair replay on G0 masks 1/2/3 and a single adapted B1 R0 on mask 4."""
import argparse
import ctypes as C
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns as now

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'nps_lateboth64_cost_20261126'
BUNDLE = HERE.parents[2]/'RK3588_NPS_LateBoth64_AdaptedR0_20261126'
MODELS = BUNDLE/'models'
sys.path.insert(0,str(BASE))
from g0_pair import Part, check, Output, allocate, query, configure, cap, dims
from motion_pair import FullMotion
from models import cpu_session
sys.path.insert(0,str(BUNDLE))
from detect import nms, native_boxes
from refine import prepare_inputs, decode
from core_masks import open_nps_graph

SCORE = .23267723619937897

def geo_for(rgb):
    h,w=rgb.shape[:2]; scale=640/max(h,w)
    rh,rw=min(640,int(np.ceil(h*scale))),min(640,int(np.ceil(w*scale)))
    return dict(native_width=w,native_height=h,resized_width=rw,resized_height=rh,
                scale_x=rw/w,scale_y=rh/h,left=(640-rw)//2,top=(640-rh)//2)

def native_box(box,geo):
    shift=np.asarray([geo['left'],geo['top']],np.float32)
    scale=np.asarray([geo['scale_x'],geo['scale_y']],np.float32)
    return np.ascontiguousarray(((box.reshape(2,2)-shift)/scale).reshape(4),np.float32)

def crop_function():
    f=C.CDLL(str(HERE/'nps_crop.so')).nps_crop
    p=C.c_void_p
    f.argtypes=[p,C.c_int,C.c_int,p,C.c_float,C.c_float,p,p,p]
    f.restype=None
    return f

def crop_one(fn,rgb,nb,geo,address,roi,features):
    fn(rgb.ctypes.data,*rgb.shape[:2],nb.ctypes.data,geo['scale_x'],geo['scale_y'],address,
       roi.ctypes.data,features.ctypes.data)

def validate_crop(rgb,geo):
    fn=crop_function()
    rows=[]
    for box in [np.array(v,np.float32) for v in ([330.1,210,341,219.7],[1,140,6,141],[630,490,640,510],[125.12,160.94,227.17,270.54])]:
        pixels,roi,features=prepare_inputs(rgb,box[None],geo)
        dest=np.empty((96,96,4),np.float16);r=np.empty((1,4),np.float32);f=np.empty_like(r)
        crop_one(fn,rgb,native_box(box,geo),geo,dest.ctypes.data,r,f)
        expected=pixels[0].transpose(1,2,0).astype(np.float16)
        rows.append(dict(box=box.tolist(),max_crop_abs=float(np.max(np.abs(expected-dest))),
                         mismatched=int(np.count_nonzero(dest!=expected)),max_roi_abs=float(np.max(np.abs(roi-r))),max_geo_abs=float(np.max(np.abs(features-f)))))
    return rows

class R0:
    def __init__(self,stack,models=MODELS):
        g=self.graph=stack.enter_context(closing(Part(models/'r0_bn_backbone_b1_fp16.rknn')))
        check(g.lib.rknn_set_core_mask(g.ctx,4),'reserve core 2 for single R0')
        configure(g)
        attr=query(g,0,8)
        if dims(attr)!=(1,96,96,4) or attr.type!=1 or cap(attr)!=96*96*4*2 or attr.fmt!=1:
            raise ValueError(f'Unexpected R0 input {dims(attr)}, dtype {attr.type}, fmt {attr.fmt}')
        mem=self.input=allocate(g,attr,cap(attr));stack.callback(g.lib.rknn_destroy_mem,g.ctx,mem)
        attr.pass_through=1
        check(g.lib.rknn_set_io_mem(g.ctx,mem,C.byref(attr)),'bind R0 crop')
        a=g.outputs[0]
        if dims(a)!=(1,64,24,24) or a.fmt!=0:
            raise ValueError(f'Unexpected R0 output {dims(a)} fmt {a.fmt}')
        self.feature=np.empty(dims(a),np.float32)
        self.desc=Output(index=0,want_float=1,is_prealloc=1,buf=self.feature.ctypes.data,size=self.feature.nbytes)
        self.head=cpu_session(models/'r0_bn_head.onnx',1)
        self.roi=np.empty((1,4),np.float32)
        self.geometry=np.empty_like(self.roi)
        self.crop=crop_function()

    def refine(self,rgb,boxes,geo):
        result=boxes.copy()
        timing=[]
        for i,row in enumerate(boxes):
            a=now()
            nb=native_box(row[:4],geo)
            crop_one(self.crop,rgb,nb,geo,self.input.contents.virt_addr,self.roi,self.geometry)
            b=now();g=self.graph
            check(g.lib.rknn_mem_sync(g.ctx,self.input,1),'sync R0 input')
            check(g.lib.rknn_run(g.ctx,None),'run R0 B1')
            check(g.lib.rknn_outputs_get(g.ctx,1,C.byref(self.desc),None),'read R0 feature')
            check(g.lib.rknn_outputs_release(g.ctx,1,C.byref(self.desc)),'release R0 feature')
            c=now()
            offsets=self.head.run(['offsets'],{'feature':self.feature,'roi':self.roi,'geo':self.geometry})[0]
            result[i,:4]=decode(row[None,:4],offsets)[0]
            d=now()
            timing.append(dict(crop_ms=(b-a)/1e6,backbone_ms=(c-b)/1e6,head_decode_ms=(d-c)/1e6))
        return result,timing

def do_frame(g,motion,worker,r0,rgb,geo,score):
    ready,trace=Future(),[]
    start=now()
    job=worker.submit(motion.step,rgb,ready,trace)
    features=g.prefix(rgb);front=now()
    try:
        _,plane,lstart,lend=ready.result()
        joined=now()
        heads=g.suffix(features,plane);tail=now()
        rows=nms(g.decoder.run(None,heads)[0],conf=score,iou=.7)
        coarse=now()
        chosen=rows[:32]
        refined,parts=r0.refine(rgb,chosen,geo)
        rows=rows.copy();rows[:len(chosen)]=refined
        published=native_boxes(rows,geo,score);end=now()
    finally:
        job.result()
    tr=trace[0]
    ap=g.timings[-1]
    stats=dict(rgb_to_refined_ms=(end-start)/1e6,rgb_to_coarse_ms=(coarse-start)/1e6,r0_and_publish_ms=(end-coarse)/1e6,
               crop_ms=sum(p['crop_ms'] for p in parts),r0_backbone_ms=sum(p['backbone_ms'] for p in parts),
               head_decode_ms=sum(p['head_decode_ms'] for p in parts),rgb_front_ms=(front-start)/1e6,
               front_wait_ms=(joined-front)/1e6,bridge_and_back_ms=(tail-joined)/1e6,decode_nms_ms=(coarse-tail)/1e6,
               lk_after_gray_ms=(tr.affine_ready-ready.gray_ready)/1e6,residual_ms=(tr.residual_done-tr.residual_start)/1e6,
               motion_ms=(lend-lstart)/1e6,back_run_ms=(ap['back_run_end']-ap['back_run_start'])/1e6,
               front_run_ms=(ap['front_run_end']-ap['front_run_start'])/1e6,boxes=len(rows))
    return published,stats,chosen

def distribution(values):
    return dict(mean=float(np.mean(values)),p50=float(np.median(values)),p95=float(np.percentile(values,95)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--masks',nargs='+',default=['1,1','1,2','1,3','3,3'])
    p.add_argument('--repeats',type=int,default=16)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--blocks',type=int,default=2)
    p.add_argument('--crop-only',action='store_true')
    p.add_argument('--classic-residual',action='store_true')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    ref=json.loads((BUNDLE/'example_reference.json').read_text());names=ref['input_files']
    images=[np.ascontiguousarray(cv2.imread(str(BUNDLE/'example'/f))[:,:,::-1]) for f in names]
    geos=[geo_for(rgb) for rgb in images]
    cpu=validate_crop(images[-1],geos[-1]);(args.out/'crop_validation.json').write_text(json.dumps(cpu,indent=2)+'\n')
    if max(r['max_crop_abs'] for r in cpu)>.001 or max(r['max_geo_abs'] for r in cpu)>1e-5 or max(r['max_roi_abs'] for r in cpu)>1e-4:
        raise RuntimeError(f'Native NPS crop differs: {cpu}')
    if args.crop_only: return
    if min(args.blocks,args.repeats)<1 or args.warmup<0: raise ValueError('Invalid repetition count')
    os.sched_setaffinity(0,{4,5,6,7})
    cv2.setNumThreads(4)
    caplib=C.CDLL(str(HERE.parent/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so'))
    caplib.opencv_threads(4)
    for e in ('LK87_SKIP_GRID','LK87_PAIR_FALLBACK','LK87_STRIPE_RESCUE','LK_OVERLAP_FULL_PYRAMID','LK_RESCUE_OWN_LANES','LK_RESCUE_BIG','LK_STRIPE_FIRST_REFRESH'):
        os.environ[e]='1'
    frames=[];counts=[];checks=[]
    for block in range(args.blocks):
        for arm in args.masks[::1 if block%2==0 else -1]:
            config=tuple(map(int,arm.split(',')))
            if len(config)!=2 or any(m not in (1,2,3) for m in config): raise ValueError(arm)
            with ExitStack() as stack:
                g=open_nps_graph(stack,*config)
                r0=R0(stack)
                worker=stack.enter_context(ThreadPoolExecutor(1))
                for i in range(-args.warmup,args.repeats):
                    output=[]
                    with closing(FullMotion(True,not args.classic_residual)) as motion:
                        for name,rgb,geo in zip(names,images,geos):
                            pub,s,chosen=do_frame(g,motion,worker,r0,rgb,geo,SCORE)
                            output.append(dict(source=name,detections=pub))
                            if i>=0: frames.append(dict(block=block,arm=arm,rep=i,source=name,**s))
                    expected=ref['detections']; actual=output[-1]['detections']
                    if len(actual)!=len(expected): raise ValueError(f'{arm}: {len(actual)} detections')
                    coord=max(abs(a-b) for row,target in zip(actual,expected) for a,b in zip(row['xyxy'],target['xyxy']))
                    score=max(abs(row['score']-target['score']) for row,target in zip(actual,expected))
                    if any(r['class_id']!=t['class_id'] for r,t in zip(actual,expected)) or coord>ref['max_native_px'] or score>ref['max_score_abs']:
                        raise ValueError(f'{arm} sample failed: {coord=}, {score=}, {actual=}')
                    if i>=0: checks.append(dict(arm=arm,source=names[-1],max_native_px=coord,score_abs=score))
                    if i==0:
                        (args.out/f'sample_{arm.replace(",","_")}.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in output))
                if block==0 and arm==args.masks[0] and len(chosen):
                    for i in range(args.repeats):
                        for n in ((1,2,3) if i%2==0 else (3,2,1)):
                            boxes=np.repeat(chosen[:1],n,axis=0)
                            start=now(); _,details=r0.refine(images[-1],boxes,geos[-1]);end=now()
                            counts.append(dict(count=n,repeat=i,total=(end-start)/1e6,details=details))
                print(f'block={block} arm={arm} repeats={args.repeats}',flush=True)
    grouped={}
    for arm in args.masks:
        grouped[arm]={}
        for name in names:
            group=[r for r in frames if r['arm']==arm and r['source']==name]
            grouped[arm][name]={k:distribution([v[k] for v in group]) for k in group[0] if k.endswith('_ms')}
    result=dict(input_names=names,scope='RAM RGB to same-frame refined native boxes, no capture/decode/MOT/queue',
                motion='full fast affine' if not args.classic_residual else 'full two warp',
                score=SCORE,r0_mask=4,r0_head_threads=1,blocks=args.blocks,repeats_per_block=args.repeats,warmup_pairs=args.warmup,
                sample_check=checks,stages=grouped,r0_count_synthetic={str(n):distribution([r['total'] for r in counts if r['count']==n]) for n in (1,2,3)},
                per_frame=frames,r0_count_rows=counts)
    (args.out/'sample_result.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
