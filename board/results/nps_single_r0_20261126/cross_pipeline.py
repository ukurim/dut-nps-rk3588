"""One bounded, frame-ordered worker per rear graph stage, motion, and refiner."""
from concurrent.futures import Future, ThreadPoolExecutor
from collections import deque
from contextlib import closing
import os
from time import monotonic_ns as now

import numpy as np
from nps_sample import FullMotion, geo_for
from replay import Board
from source_window import validate_window, PTS_TOLERANCE_NS

def fail_unsubmitted(job,notice):
    if notice.done():
        return
    try:
        job.result()
    except BaseException as exc:
        notice.set_exception(exc)
    else:
        notice.set_exception(RuntimeError('Rear worker returned before signalling P2 submission'))

def cross_window(stack,graphs,r0,path,count,phase,fast,*,expected_pts,first_stage,detect,refine_frame,settle_motion,frequency,prioritize_current=False):
    capacity=len(graphs)
    if capacity not in (2,3) or len({id(g) for g in graphs})!=capacity:
        raise ValueError('Each of the two or three RGB slots requires its own G0 graphs and buffers')
    freq=frequency()
    cv_threads=int(os.environ.get('NPS_OPENCV_THREADS','4'))
    cap=stack.enter_context(closing(Board(cv_threads=cv_threads,overlap_corners=True,lk_input='rgb')))
    motion=stack.enter_context(closing(FullMotion(True,fast)))
    motion_pool=stack.enter_context(ThreadPoolExecutor(1))
    tail_pool=stack.enter_context(ThreadPoolExecutor(1))
    r0_pool=stack.enter_context(ThreadPoolExecutor(1))
    frames=[];slots=deque()
    last_pts=None
    previous_notice=None
    previous_tail=None

    def tail(g,stage,stamps,gate):
        rear_worker=now()
        boxes,row=detect(g,stage)
        pts,ingress,decoded,pulled=stamps
        row.update(pts=pts,ingress=ingress,decoded=decoded,pulled=pulled,rear_worker=rear_worker,
                   queue_to_pull_ms=(pulled-decoded)/1e6,decode_mpp_ms=(decoded-ingress)/1e6,
                   rga_ms=(row['rgb_start']-pulled)/1e6,
                   rear_queue_ms=(rear_worker-row['front_end'])/1e6)
        # The shared detect helper measures from front_end. Split off the rear worker queue.
        row['front_to_join_ms']=row['wait_residual_ms']
        row['wait_residual_ms']=(row['join']-rear_worker)/1e6
        if gate is not None:
            row.update(gate)
            row['priority_p2_submit_ns']=g.timings[-1]['p2_run'][0]
        return boxes,row

    def finish(future,rgb,geo):
        boxes,row=future.result()
        return refine_frame(r0,rgb,geo,boxes,row)

    uav_affinity=os.environ.get('NPS_CPU_AFFINITY')=='uavswarm'
    if uav_affinity:
        # UAVSwarm starts the motion/dispatch workers and MPP before pinning detection.
        available=os.sched_getaffinity(0)
        big=available&{4,5,6,7}
        if not big:
            raise RuntimeError('No A76 cores available for the UAVSwarm policy')
        for pool in (motion_pool,tail_pool):
            assert pool.submit(os.sched_getaffinity,0).result()==available
        r0_pool.submit(os.sched_setaffinity,0,big).result()
    cap.call('mot_start_window',cap.capture,bytes(path),count,int(phase=='live'))
    if uav_affinity:
        os.sched_setaffinity(0,big)
        stack.callback(os.sched_setaffinity,0,available)
    while len(frames)<count:
        if len(slots)==capacity:
            pf,old_motion=slots.popleft()
            pf.result();old_motion.result()
        slot=len(frames)%capacity
        gate=None
        if prioritize_current:
            start=now()
            blocked=previous_notice is not None and not previous_notice.done()
            p2=previous_notice.result() if previous_notice is not None else None
            end=now() if previous_notice is not None else start
            if previous_tail is not None and previous_tail.done():
                previous_tail.result()
            gate=dict(priority_gate_start_ns=start,priority_gate_end_ns=end,priority_prior_p2_ns=p2,
                      priority_prior_pts=last_pts,priority_gate_blocked=blocked,priority_gate_wait_ms=(end-start)/1e6)
        try: rgb,stamps=cap.pull(slot)
        except RuntimeError as exc:
            if 'MPP stream ended before requested prefix' not in str(exc):raise
            break
        pts=stamps[0]
        if pts > expected_pts[-1] + PTS_TOLERANCE_NS:break
        if last_pts is not None and pts<=last_pts:raise ValueError('Out-of-order source PTS')
        last_pts=pts
        geo=geo_for(rgb)
        if prioritize_current:
            previous_notice=graphs[slot].p2_submit_notice=Future()
        stage=first_stage(graphs[slot],motion,motion_pool,rgb)
        future=tail_pool.submit(tail,graphs[slot],stage,stamps,gate)
        if prioritize_current:
            future.add_done_callback(lambda job,notice=previous_notice:fail_unsubmitted(job,notice))
            previous_tail=future
        published=r0_pool.submit(finish,future,rgb,geo)
        slots.append((published,stage[3]))
        frames.append((published,stage[3],stage[2]))
        if abs(pts - expected_pts[-1]) <= PTS_TOLERANCE_NS:break
    rows=[]
    for pf,job,traces in frames:
        row=pf.result();settle_motion(job,traces,row);rows.append(row)
    stamps=np.empty((count,4),np.int64)
    cap.call('mot_window_times',cap.capture,count,stamps.ctypes.data)
    validate_window(rows,stamps,expected_pts,phase=='fixed')
    return rows,stamps.tolist(),[freq,frequency()]
