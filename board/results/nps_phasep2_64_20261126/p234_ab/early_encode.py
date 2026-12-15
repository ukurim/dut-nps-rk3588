"""Start motion encoding on residual readiness while preserving frame order on NPU core 1."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import os
import sys
from time import monotonic_ns as now
from unittest.mock import patch

from schedule_ab import MODELS, factory, record_motion, timed_detect, video
import cross_pipeline

base_cross_window=cross_pipeline.cross_window

def propagate_motion_failure(motion_job,ready):
    if ready.done():
        return
    try:
        motion_job.result()
    except BaseException as exc:
        ready.set_exception(exc)
    else:
        ready.set_exception(RuntimeError('Motion worker returned without a residual'))

def prepare_and_encode(split,ready,previous_p2):
    _,plane,_,_=ready.result()
    input_start=now()
    active=split.prepare_residual(plane,sync_encoder=True)
    input_ready=now()
    prior_end=previous_p2.result() if previous_p2 is not None else 0
    core_ready=now()
    return split.enc.run(False),active,(input_start,input_ready,prior_end,core_ready)

def early_suffix(graph,features,plane):
    t=graph.t
    t['bridge_start']=now()
    graph.split.prepare_features(features)
    t['features_done']=now()
    en,active,t['early_input']=graph.pending_encode.result()
    graph.split.set_gate(active)
    t['bridge_done']=t['back_run_start']=now()
    return graph.split.run_heads(en,complete_notice=graph.p2_completed)

def early_cross_window(stack,graphs,*args,**kwargs):
    # Each frame slot already owns independent residual, feature and M2 buffers.
    encoder=stack.enter_context(ThreadPoolExecutor(1))
    previous_p2=None
    for graph in graphs:
        stack.enter_context(patch.object(graph,'suffix',partial(early_suffix,graph)))
    def first_stage(graph,motion,pool,rgb):
        nonlocal previous_p2
        start=now()
        ready=Future()
        traces=[]
        motion_job=pool.submit(motion.step,rgb,ready,traces)
        motion_job.add_done_callback(partial(propagate_motion_failure,ready=ready))
        graph.pending_encode=encoder.submit(prepare_and_encode,graph.split,ready,previous_p2)
        previous_p2=graph.p2_completed=Future()
        front=graph.prefix(rgb)
        return start,ready,traces,motion_job,front,now()
    detect=kwargs['detect']
    def detect_and_release(graph,stage):
        try:
            return detect(graph,stage)
        except BaseException as exc:
            if not graph.p2_completed.done():
                graph.p2_completed.set_exception(exc)
            raise
    return base_cross_window(stack,graphs,*args,**dict(kwargs,first_stage=first_stage,detect=detect_and_release))

def observe(graph,stage,*,fixed):
    boxes,row=timed_detect(graph,stage,fixed=False)
    if fixed:
        # Capture hashes from the completed per-frame slot without running detection twice.
        annotate_fixed(graph,stage,boxes,row)
    t=graph.timings[-1]
    row['features_ready_ns']=t['features_done']
    row['motion_prep_ns']=t.get('early_input')
    return boxes,row

def annotate_fixed(graph,stage,boxes,row):
    from hashlib import sha256
    affine,plane,*_=stage[1].result()
    row['affine_hex']=affine.tobytes().hex()
    row['plane_sha256']=sha256(plane.tobytes()).hexdigest()
    row['head_sha256']={name:sha256(graph.logical_head(name).tobytes()).hexdigest() for name in graph.arrays}
    row['coarse_boxes']=boxes.tolist()

if __name__=='__main__':
    mode=os.environ['NPS_ENCODE_AB']
    if mode not in ('baseline','early') or '--cross' not in sys.argv:
        raise ValueError('expected baseline or early with --cross')
    fixed='--phases' in sys.argv and sys.argv[sys.argv.index('--phases')+1]=='fixed'
    with ExitStack() as stack:
        if mode=='early':
            stack.enter_context(patch.object(cross_pipeline,'cross_window',early_cross_window))
        stack.enter_context(patch.object(video,'detect',partial(observe,fixed=fixed)))
        stack.enter_context(patch.object(video,'settle_motion',record_motion))
        video.main(partial(factory,arm='p34_on_r0'),partial(video.R0,models=MODELS),'nps_encode_'+mode)
