"""Use the external-gate G0, with optional per-call LK diagnostics and exact-output checks."""
import ctypes as C
import hashlib
import os
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch
from time import monotonic_ns

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gate_ab'))
import nps_video as video
import cross_pipeline
from motion_pair import FullMotion
from gate_graph import open_gate_graph
from phase_graph import MODELS

FIELDS=('begin','end','owner_cpu','process_cpu','minor_faults','major_faults','voluntary_switches',
        'involuntary_switches','mats','reused','input_alias','checked_mats')

class Metrics(C.Structure):
    _fields_=[(k,C.c_int64) for k in FIELDS]

class PyramidMotion(FullMotion):
    def __init__(self,overlap,fast=None):
        if not fast:
            raise ValueError('Experiment requires native full-resolution residual')
        super().__init__(overlap,fast,library=HERE/'pyramid_motion.so')
        self.read_metrics=self.lib.nps_pyramid_metrics
        self.read_metrics.argtypes=[C.POINTER(Metrics)]
        self.read_metrics.restype=None

class TraceMotion(PyramidMotion):
    def step(self,rgb,ready,traces):
        entered=monotonic_ns()
        result=super().step(rgb,ready,traces)
        metrics=Metrics()
        self.read_metrics(C.byref(metrics))
        tr=traces[0]
        tr.pyramid={k:getattr(metrics,k) for k in FIELDS}
        tr.pyramid['worker_entry']=entered
        tr.pyramid['prior_worker_exit']=getattr(self,'previous_exit',0)
        if os.environ.get('NPS_PYR_HASH'):
            affine,plane,*_=ready.result()
            tr.pyramid['affine_hex']=affine.tobytes().hex()
            tr.pyramid['residual_sha256']=hashlib.sha256(plane).hexdigest()
        self.previous_exit=monotonic_ns()
        return result

original_settle=video.settle_motion
original_detect=video.detect
def settle(job,traces,row):
    original_settle(job,traces,row)
    row['pyramid']=traces[0].pyramid
    row['motion_native']=traces[0].record()

def detect(graph,stage):
    boxes,row=original_detect(graph,stage)
    row['coarse_boxes']=boxes.tolist()
    return boxes,row

if __name__=='__main__':
    from contextlib import ExitStack
    alias=bool(os.environ.get('NPS_PYR_ALIAS'))
    trace=bool(os.environ.get('NPS_PYR_TRACE'))
    with ExitStack() as stack:
        motion=TraceMotion if trace else (PyramidMotion if alias else FullMotion)
        stack.enter_context(patch.object(cross_pipeline,'FullMotion',motion))
        if trace:
            stack.enter_context(patch.object(video,'settle_motion',settle))
            if os.environ.get('NPS_PYR_HASH'):
                stack.enter_context(patch.object(video,'detect',detect))
        video.main(open_gate_graph,partial(video.R0,models=MODELS),'PhaseP2_external_'+('alias' if alias else 'stock'))
