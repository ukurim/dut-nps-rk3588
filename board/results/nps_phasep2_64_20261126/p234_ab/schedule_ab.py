"""Compare P234 whole-graph and split execution using the same learned weights."""
from contextlib import ExitStack
from functools import partial
import hashlib
import os
import sys
from time import monotonic_ns
from unittest.mock import patch

import numpy as np

from replay_ab import LateBoth, MODELS, NativeHeads, open_graph, video, detailed_detect
from partition.split_runtime import SplitBackend, Stage

SPLIT_MASKS={'p2_on_rgb':(2,1,2), 'p34_on_rgb':(2,2,1), 'p34_on_r0':(2,2,4)}

class NativeStage(NativeHeads, Stage):
    release=staticmethod(LateBoth.release)

    def __init__(self,stack,name,mask):
        super().__init__(stack,name,mask)
        if name in ('p2','p34'):
            self.back=self.graph
            self.bind_heads(stack,(2,) if name=='p2' else (3,4))

class SplitGraph(LateBoth):
    def __init__(self,stack,mask,split_masks):
        super().__init__(stack,mixed=True,core_masks=(mask,2))
        self.split=SplitBackend(stack,self,stage_factory=NativeStage,masks=split_masks)
        self.head_mems={}
        for stage in (self.split.p2,self.split.p34):
            self.head_mems.update(stage.head_mems)

    def logical_head(self,name):
        stage=self.split.p2 if name.endswith('p2') else self.split.p34
        return stage.logical_head(name)

    def suffix(self,features,plane):
        return self.split.run(features,plane)

def factory(stack,front_mask,back_mask,arm):
    if arm=='phase_p2':
        return open_graph(stack,front_mask,back_mask,'p2')
    if arm not in SPLIT_MASKS:
        return open_graph(stack,front_mask,back_mask,'p234')
    graph=SplitGraph(stack,front_mask,SPLIT_MASKS[arm])
    graph.suffix(graph.prefix(np.full((640,640,3),114,np.uint8)),np.zeros((640,640),np.uint8))
    graph.timings.clear()
    return graph

class TimedR0(video.R0):
    def __init__(self,stack):
        super().__init__(stack,models=MODELS)
        self.run_intervals=[]
        run=self.graph.lib.rknn_run

        def timed_run(*args):
            start=monotonic_ns()
            ret=run(*args)
            self.run_intervals.append((start,monotonic_ns()))
            return ret

        self.graph.lib.rknn_run=timed_run

def timed_detect(graph,stage,*,fixed):
    boxes,row=detailed_detect(graph,stage,fixed=fixed,trace=False)
    t=graph.timings[-1]
    row['front_rknn_ns']=(t['front_run_start'],t['front_run_end'])
    if 'p34_run' in t:
        row['p34_rknn_ns']=t['p34_run'][:2]
        row['p2_rknn_ns']=t['p2_run'][:2]
        row['encoder_rknn_ns']=t['motion_encoder'][:2]
    else:
        row['back_rknn_ns']=(t['back_run_start'],t['back_run_end'])
    return boxes,row

def fixed_motion_detect(graph,stage):
    boxes,row=detailed_detect(graph,stage,fixed=True,trace=False)
    affine,plane,*_=stage[1].result()
    row['affine_hex']=affine.tobytes().hex()
    row['plane_sha256']=hashlib.sha256(plane.tobytes()).hexdigest()
    return boxes,row

base_refine=video.refine_frame

def timed_refine(r0,rgb,geo,boxes,row):
    r0.run_intervals.clear()
    result=base_refine(r0,rgb,geo,boxes,row)
    result['r0_rknn_ns']=list(r0.run_intervals)
    return result

base_settle=video.settle_motion

def record_motion(job,traces,row):
    base_settle(job,traces,row)
    row['motion_native_times']=traces[0].record()

if __name__=='__main__':
    arm=os.environ['NPS_P234_SCHEDULE']
    if arm not in ('mono','auto','phase_p2',*SPLIT_MASKS):
        raise ValueError(arm)
    fixed='--phases' in sys.argv and sys.argv[sys.argv.index('--phases')+1]=='fixed'
    with ExitStack() as stack:
        refiner=partial(video.R0,models=MODELS)
        if os.environ.get('NPS_P234_CORE_TRACE')=='1':
            stack.enter_context(patch.object(video,'detect',partial(timed_detect,fixed=fixed)))
            stack.enter_context(patch.object(video,'refine_frame',timed_refine))
            refiner=TimedR0
        elif fixed:
            detect=(fixed_motion_detect if os.environ.get('NPS_P234_MOTION_TRACE')=='1'
                    else partial(detailed_detect,fixed=True,trace=False))
            stack.enter_context(patch.object(video,'detect',detect))
        if os.environ.get('NPS_P234_MOTION_TRACE')=='1':
            stack.enter_context(patch.object(video,'settle_motion',record_motion))
        video.main(partial(factory,arm=arm),refiner,'nps_p234_schedule_'+arm)
