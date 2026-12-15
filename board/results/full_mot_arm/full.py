import argparse
from collections import deque
from contextlib import ExitStack
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
import time

from arm_runtime import install, tracker
install()

import cv2
import numpy as np
import onnxruntime as ort
from association_research.chapter5_deployment_20261112 import fusion_batch, fusion_fast, motion_rolewise, r0_demand
from association_research.chapter5_deployment_20261112.no_appearance_deployment.backend import receive
from association_research.research_cycle_20261029.g0_p234_r0_causal_core import decode

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
RESULTS = HERE.parent
now = time.monotonic_ns
FP = C.POINTER(C.c_float)
U8 = C.POINTER(C.c_ubyte)
I32 = C.POINTER(C.c_int)
I64 = C.POINTER(C.c_longlong)
H = C.c_void_p

class Front:
    def __init__(self, side):
        self.dll = C.CDLL(str(HERE/f'front_{side}.so'))
        self.handle = H()
        self.dll.mot_error.restype = C.c_char_p
        for name, args in dict(open=[C.POINTER(H),C.c_char_p],start_window=[H,C.c_char_p,C.c_int,C.c_int],
                window_times=[H,C.c_int,I64],
                next_at=[H,C.c_int,I32,I64,C.POINTER(U8)], detect=[H,FP,I32],
                crops_at=[H,C.c_int,FP,C.c_int,FP,FP,FP],close=[H]).items():
            getattr(self.dll,'mot_'+name).argtypes = args
        self.dll.mot_close.restype = None
        model = 'yolo640_z1_int8_pYSHAF/z1_p234_heads_640_int8.rknn'
        self.call('open',C.byref(self.handle),bytes(RESULTS/model))
        self.boxes = np.empty((300,6),np.float32)
        self.pixels = np.empty((64,4,96,96),np.float32)
        self.roi = np.empty((64,4),np.float32)
        self.geo = self.roi.copy()

    def call(self,name,*args):
        if getattr(self.dll,'mot_'+name)(*args) != 0:
            raise RuntimeError(self.dll.mot_error().decode())

    def next(self,slot):
        dims,times,pixels = (C.c_int*2)(),(C.c_longlong*4)(),U8()
        self.call('next_at',self.handle,slot,dims,times,C.byref(pixels))
        return np.ctypeslib.as_array(pixels,shape=(*dims,3)), tuple(times)

    def detect(self):
        n = C.c_int()
        self.call('detect',self.handle,self.boxes.ctypes.data_as(FP),C.byref(n))
        return self.boxes[:n.value]

    def refine(self, infer, raw, shape, slot):
        boxes = np.ascontiguousarray(raw,dtype=np.float32)
        n = len(boxes)
        self.call('crops_at',self.handle,slot,boxes.ctypes.data_as(FP),n,
                  *(a.ctypes.data_as(FP) for a in (self.pixels,self.roi,self.geo)))
        offsets = infer(self.pixels[:n],self.roi[:n],self.geo[:n])
        assert offsets.shape==(n,4) and np.isfinite(offsets).all()
        size = np.maximum(boxes[:,2:]-boxes[:,:2],1e-4)
        d = np.tanh(offsets)
        shift = size*d[:,:2]
        half_delta = size*np.expm1(d[:,2:]*np.float32(np.log(3)))/2
        result = np.column_stack((boxes[:,:2]+shift-half_delta, boxes[:,2:]+shift+half_delta))
        return np.clip(result,0,[shape[1],shape[0]]*2)

def load_refiner(backend, out):
    if backend=='gn':
        options=ort.SessionOptions()
        options.intra_op_num_threads=4
        options.inter_op_num_threads=1
        session=ort.InferenceSession(str(RESULTS/'g0r0_single_ab_N2Y7iJnn/single_view.onnx'),
                                     options,providers=['CPUExecutionProvider'])
        def infer(pixels,roi,geo):
            return session.run(None,dict(pixels=pixels,roi=roi,geo=geo))[0]
    else:
        split=PROJECT/'r0_gn_bn_probe/roi_split'
        sys.path.insert(0,str(split/'input_probe/bridge'))
        from single_ort_bridge import open_refiner
        os.environ.update(R0_STAGE_LOG=str(out.with_suffix('.stages')),R0_INPUT_PATH='dma_b2',
                          R0_BACKBONE_CORE_MASK='4')
        batch=open_refiner(split/'backbone_b5_fp16.rknn',4)
        def infer(pixels,roi,geo):
            return np.frombuffer(batch(pixels,roi,geo),dtype=np.float32).reshape(-1,4)
    infer(np.zeros((1,4,96,96),np.float32),np.array([[32,32,64,64]],np.float32),np.zeros((1,4),np.float32))
    return infer

def run(seq, count, side, out, protocol, depth=1, backend='gn', ingress_policy='latest'):
    front = Front(side)
    r0=load_refiner(backend,out)
    cv2.setNumThreads(2)
    motion=motion_rolewise.UnifiedMotion()
    def motion_step(rgb):
        t=now()
        image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        mid=now()
        profile={}
        result=motion.step(image,profile=profile)
        return result,profile,(mid-t)/1e6,(now()-mid)/1e6
    model=fusion_fast.AdaptiveModel(json.loads((PROJECT/'board/models/f2_fit.json').read_text())['full'])
    ctx=mp.get_context('spawn')
    parent,child=ctx.Pipe()
    proc=ctx.Process(target=tracker,args=(child,str(protocol),seq,count))
    proc.start()
    child.close()
    cache=dict(boxes=np.zeros((300*count,6),np.float32),shapes=np.zeros((count,2),np.int64),
               offsets=np.zeros(count+1,np.int64),frames=np.arange(1,count+1))
    fine=cache['boxes'].copy()
    valid=np.zeros(len(fine),bool)
    world=np.tile(np.eye(3),(count,1,1))
    inverse=world.copy()
    owners,arrival={},{}
    rows=[]
    try:
        assert receive(parent,proc)['ready']
        with ThreadPoolExecutor(1) as pool, out.with_suffix('.mot').open('wb') as stream:
            pool.submit(lambda: None).result()
            last_pulled=last_associated=0
            empty_boxes=np.empty((0,6),np.float32)
            empty_embeddings=np.empty((0,256),np.float32)
            def detect_frame(ordinal):
                nonlocal last_pulled
                if last_pulled==count:
                    return None
                slot=ordinal%depth
                rgb,(pts,ingress,decoded,pulled)=front.next(slot)
                ready=now()
                i=round(pts*30/1e9)
                assert ingress <= decoded <= pulled <= ready and abs(pts*30/1e9-i)<.01
                assert last_pulled<=i<count and (ingress_policy=='latest' or i==ordinal)
                last_pulled=i+1
                pending=pool.submit(motion_step,rgb)
                zstart=now()
                boxes=front.detect().copy()
                zend=now()
                lk,profile,rgb2bgr_ms,lk_ms=pending.result()
                joined=now()
                return SimpleNamespace(i=i,slot=slot,shape=rgb.shape[:2],boxes=boxes,lk=lk['tracking_A'],
                    pts=pts,ingress=ingress,decoded=decoded,pulled=pulled,ready=ready,zstart=zstart,zend=zend,
                    joined=joined,profile=profile,rgb2bgr_ms=rgb2bgr_ms,lk_ms=lk_ms)

            def associate(frame):
                nonlocal last_associated
                assoc_started=now()
                i,boxes=frame.i,frame.boxes
                for missed in range(last_associated+1,i+1):
                    parent.send(dict(frame=missed,skipped=True,boxes=empty_boxes,embeddings=empty_embeddings,
                                     cpd_embeddings=empty_embeddings,valid=np.empty(0,bool),
                                     matrix=np.eye(3),shape=frame.shape))
                    skipped_reply=receive(parent,proc)
                    assert skipped_reply['frame']==missed and not skipped_reply['gallery'] and not len(skipped_reply['raw'])
                last_associated=i+1
                emb=np.zeros((len(boxes),256),np.float32)
                emb[boxes[:,4]>.1,0]=1
                parent.send(dict(frame=i+1,boxes=boxes,embeddings=emb,cpd_embeddings=emb,
                                 valid=boxes[:,4]>.1,matrix=frame.lk,shape=frame.shape))
                reply=receive(parent,proc)
                assert reply['frame']==i+1
                associated=now()
                frame.reply,frame.associated,frame.assoc_started=reply,associated,assoc_started
                return frame

            def finish(frame):
                refine_started=now()
                i,slot,shape,boxes=frame.i,frame.slot,frame.shape,frame.boxes
                pts,ingress,decoded,pulled=frame.pts,frame.ingress,frame.decoded,frame.pulled
                ready,zstart,zend,joined=frame.ready,frame.zstart,frame.zend,frame.joined
                profile,rgb2bgr_ms,lk_ms=frame.profile,frame.rgb2bgr_ms,frame.lk_ms
                reply,associated,assoc_started=frame.reply,frame.associated,frame.assoc_started
                previous=rows[-1]['frame'] if rows else 0
                lo=cache['offsets'][previous]
                cache['offsets'][previous:i+1]=lo
                hi=lo+len(boxes)
                cache['offsets'][i+1]=hi
                cache['shapes'][i]=shape
                cache['boxes'][lo:hi]=fine[lo:hi]=boxes
                ranked=np.argsort(-boxes[:,4],kind='stable')
                eligible=ranked[boxes[ranked,4]>=.05][:64]+lo
                valid[eligible]=True
                keys=[tuple(map(int,key)) for key in reply['keys']]
                raw=reply['raw']
                assert len(keys)==len(raw)
                for key,row in zip(keys,raw):
                    owners[key],arrival[key]=int(row),i+1
                if previous:
                    world[i]=reply['matrix']@world[previous-1]
                    inverse[i]=np.linalg.inv(world[i])
                chosen=eligible[np.isin(eligible,raw)]
                rstart=now()
                if len(chosen):
                    fine[chosen,:4]=front.refine(r0,cache['boxes'][chosen,:4],shape,slot)
                rend=now()
                history=0
                if keys:
                    pack=fusion_batch.prepare(cache,fine,valid,world,inverse,owners,arrival,keys)
                    value,_=model.predict(pack)
                    history=int(pack['eligible'].sum())
                    rendered=r0_demand.render(reply['gallery'].splitlines(keepends=True),pack['valid'],decode(pack,value))
                    stream.write(rendered)
                end=now()
                rows.append(dict(frame=i+1,pts_ns=pts,mpp_in_ns=ingress,published_ns=end,
                    detections=len(boxes),published=len(keys),refined=len(chosen),history=history,
                    cpd_attempted=reply['cpd']['attempted'],cpd_accepted=reply['cpd']['accepted'],
                    assoc_queue_ms=(assoc_started-joined)/1e6,refine_queue_ms=(refine_started-associated)/1e6,
                    cpd_reason=reply['cpd']['reason'],
                    mpp_ms=(decoded-ingress)/1e6,queue_ms=(pulled-decoded)/1e6,rga_rgb_ms=(ready-pulled)/1e6,
                    z1_ms=(zend-zstart)/1e6,rgb2bgr_ms=rgb2bgr_ms,lk_ms=lk_ms,lk_parts=profile,
                    after_z1_wait_ms=(joined-zend)/1e6,parallel_ms=(joined-ready)/1e6,
                    assoc_roundtrip_ms=(associated-assoc_started)/1e6,cpd_ms=reply['cpd_seconds']*1000,
                    bot_ms=reply['tracker_seconds']*1000,identity_ms=reply['identity_seconds']*1000,
                    r0_ms=(rend-rstart)/1e6,f2_ms=(end-rend)/1e6,end_to_end_ms=(end-ingress)/1e6,
                    service_ms=(end-pulled)/1e6))

                return True

            front.call('start_window',front.handle,bytes(RESULTS/'p2_residual_quality_20261121'/(seq+'.mp4')),
                       count,int(ingress_policy=='latest'))
            if depth==1:
                for i in range(count):
                    frame=detect_frame(i)
                    if frame is None:
                        break
                    finish(associate(frame))
            else:
                def after(future,fn):
                    value=future.result()
                    return None if value is None else fn(value)
                with ExitStack() as lifetime:
                    detection,association,refinement=(lifetime.enter_context(ThreadPoolExecutor(1))
                                                       for _ in range(3))
                    inflight=deque()
                    for i in range(count):
                        # A slot remains owned by its original frame until F2 has published it.
                        if len(inflight)==depth and inflight.popleft().result() is None:
                            break
                        first=detection.submit(detect_frame,i)
                        second=association.submit(after,first,associate)
                        inflight.append(refinement.submit(after,second,finish))
                    for future in inflight:
                        future.result()
            stream.flush()
        completion=receive(parent,proc)
        assert completion['complete'] and len(completion['accepted_cpd_frames'])==sum(r['cpd_accepted'] for r in rows)
        proc.join(8)
        assert proc.exitcode==0
        source_times=np.empty((count,4),dtype=np.int64)
        front.call('window_times',front.handle,count,source_times.ctypes.data_as(I64))
        assert last_pulled==last_associated==count and rows[-1]['frame']==count
        np.testing.assert_allclose(source_times[:,0]*30/1e9,np.arange(count),atol=.01,rtol=0)
        out.with_suffix('.json').write_text(json.dumps(dict(sequence=seq,input=side,depth=depth,r0_backend=backend,ingress_policy=ingress_policy,source_frames=count,
            source_times_ns=source_times.tolist(),frames=rows,worker=completion))+'\n')
        print(seq,side,len(rows),'published',sum(r['published'] for r in rows),'finished',flush=True)
    finally:
        parent.close()
        if proc.is_alive():
            proc.terminate()
            proc.join()
        front.dll.mot_close(front.handle)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('frames',type=int)
    parser.add_argument('sides',nargs='+',type=int,choices=[640])
    parser.add_argument('--depth',type=int,choices=[1,2,3],default=1)
    parser.add_argument('--ingress',choices=['all','latest'],default='latest',
                        help='latest keeps only the newest decoded frame waiting for detection (default)')
    parser.add_argument('--r0',choices=['gn','bn-npu'],default='gn')
    parser.add_argument('--sequences',nargs='+',choices=['39','07','87'],default=['39','07','87'])
    args=parser.parse_args()
    args.destination.mkdir(parents=True,exist_ok=True)
    source=next((PROJECT/'host/reference').rglob('r0_causal_v1/protocol.json'))
    original=json.loads(source.read_text(encoding='utf-8-sig'))
    protocol=args.destination/'backend_protocol.json'
    protocol.write_text(json.dumps(dict(config=original['config'],populations=original['populations'],
                                        sequences={f'UAVSwarm-{s}':{'frames':120} for s in ('39','07','87')})))
    for side in args.sides:
        for short in args.sequences:
            run('UAVSwarm-'+short,args.frames,side,args.destination/f'{side}_{short}',protocol,args.depth,args.r0,args.ingress)
