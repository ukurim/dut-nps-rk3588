"""Replay one arm, with identical application and motion tracing in both arms."""
from functools import partial
import os
from time import clock_gettime_ns, monotonic_ns, pthread_getcpuclockid
from unittest.mock import patch
import threading
import nps_video as video
import cross_pipeline
from gate_graph import open_gate_graph
from phase_graph import open_graph, MODELS

def sched_sample(tid,clock_id):
    with open('/proc/self/task/{}/schedstat'.format(tid)) as f:
        run_ns, wait_ns, slices = map(int,f.read().split()[:3])
    return clock_gettime_ns(clock_id),run_ns,wait_ns,slices

class MotionWithTrace(cross_pipeline.FullMotion):
    def step(self,rgb,ready,traces):
        entered=monotonic_ns()
        previous_end=getattr(self,'last_exit',0)
        tid=threading.get_native_id()
        clock_id=pthread_getcpuclockid(threading.get_ident())
        before=sched_sample(tid,clock_id)
        def sample_ready(_):
            ready.emitter_tid=threading.get_native_id()
            ready.sched_at_ready=sched_sample(tid,clock_id)
        ready.add_done_callback(sample_ready)
        result=super().step(rgb,ready,traces)
        self.last_exit=monotonic_ns()
        after=ready.sched_at_ready
        traces[0].scheduler=dict(motion_worker_tid=tid,motion_ready_tid=ready.emitter_tid,motion_worker_entry_ns=entered,
                                 previous_motion_exit_ns=previous_end,motion_worker_exit_ns=self.last_exit,
                                 motion_owner_cpu_ms=(after[0]-before[0])/1e6,
                                 motion_owner_sched_run_ms=(after[1]-before[1])/1e6,
                                 motion_owner_runqueue_ms=(after[2]-before[2])/1e6,
                                 motion_owner_slices=after[3]-before[3])
        return result

base_detect=video.detect
base_settle=video.settle_motion

def detect(graph,stage):
    boxes,row=base_detect(graph,stage)
    row['coarse_boxes']=boxes.tolist()
    return boxes,row

def settle(job,traces,row):
    base_settle(job,traces,row)
    trace=traces[0]
    row.update(trace.scheduler)
    row['motion_native_times']=trace.record()
    row['prior_motion_overlap_ms']=max(0,min(row['previous_motion_exit_ns'],row['motion_worker_entry_ns'])-row['rgb_start'])/1e6
    row['motion_worker_start_ms']=(row['motion_worker_entry_ns']-row['rgb_start'])/1e6
    row['motion_gray_ms']=(row['gray_ready']-row['lk_start'])/1e6

if __name__=='__main__':
    arm=os.environ['PHASE_GATE_ARM']
    factory={'original':open_graph,'external':open_gate_graph}[arm]
    if os.environ.get('PHASE_GATE_TRACE','1')=='0':
        video.main(factory,partial(video.R0,models=MODELS),'PhaseP2_64_'+arm)
    else:
        with patch.object(cross_pipeline,'FullMotion',MotionWithTrace), patch.object(video,'detect',detect), patch.object(video,'settle_motion',settle):
            video.main(factory,partial(video.R0,models=MODELS),'PhaseP2_64_'+arm)
