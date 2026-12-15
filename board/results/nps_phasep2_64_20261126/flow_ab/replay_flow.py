"""Run the NPS candidate or its original LK control with identical model and timing endpoints."""
import ctypes as C
from contextlib import ExitStack
from functools import partial
import hashlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gate_ab'))
import cross_pipeline
import nps_video as video
from gate_graph import open_gate_graph
from motion_pair import FullMotion
from phase_graph import MODELS

class Stats(C.Structure):
    _fields_=[(name,C.c_int64) for name in ('calls','points','valid','masked','checked','wall_ns','cpu_ns')]

class FlowMotion(FullMotion):
    def __init__(self,overlap,fast):
        if not fast: raise ValueError('expected the deployed full residual kernel')
        super().__init__(overlap,fast,library=HERE/'flow_motion.so')

class MeasuredFlow(FlowMotion):
    def __init__(self,overlap,fast):
        super().__init__(overlap,fast)
        self.metrics=self.lib.nps_read_flow
        self.metrics.argtypes=[C.POINTER(Stats)]
        self.metrics.restype=None
        self.fixed=bool(os.environ.get('NPS_FLOW_FIXED'))
    def step(self,rgb,ready,traces):
        end=super().step(rgb,ready,traces)
        values=(Stats*2)()
        self.metrics(values)
        tr=traces[0]
        tr.flow={key:{f:getattr(val,f) for f,_ in Stats._fields_} for key,val in zip(('main','rescue'),values)}
        if self.fixed:
            affine,plane,*_=ready.result()
            tr.flow.update(affine_hex=affine.tobytes().hex(),residual_sha256=hashlib.sha256(plane).hexdigest())
        return end

base_settle=video.settle_motion
base_detect=video.detect
def settle(job,traces,row):
    base_settle(job,traces,row)
    row['flow']=traces[0].flow

def detect(g,stage):
    boxes,row=base_detect(g,stage)
    row['coarse_boxes']=boxes.tolist()
    return boxes,row

if __name__=='__main__':
    arm='tile' if os.environ.get('NPS_FLOW_TILE') else 'guarded' if os.environ.get('NPS_FLOW_NO_ERROR') else 'original'
    external=arm!='original'
    measured=bool(os.environ.get('NPS_FLOW_METRICS'))
    with ExitStack() as stack:
        cls=MeasuredFlow if measured else FlowMotion if external else FullMotion
        stack.enter_context(patch.object(cross_pipeline,'FullMotion',cls))
        if measured: stack.enter_context(patch.object(video,'settle_motion',settle))
        if os.environ.get('NPS_FLOW_FIXED'): stack.enter_context(patch.object(video,'detect',detect))
        video.main(open_gate_graph,partial(video.R0,models=MODELS),'PhaseP2_flow_'+arm)
