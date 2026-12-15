"""Measure the existing suffix as called by the two-slot NPS video replay."""
from contextlib import ExitStack
import ctypes as C
from functools import partial
import hashlib
import os
from pathlib import Path
import sys
from time import monotonic_ns, thread_time_ns
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'gate_ab'))
import nps_video as video
from gate_graph import open_gate_graph
from phase_graph import MODELS

def instrument(graph):
    spans = {}
    def wrap(owner, method, label):
        real = getattr(owner, method)
        def timed(*args):
            name = label(*args) if callable(label) else label
            start = monotonic_ns()
            cpu = thread_time_ns()
            result = real(*args)
            cpu = thread_time_ns() - cpu
            stop = monotonic_ns()
            spans[name] = (start, stop, cpu)
            return result
        setattr(owner, method, timed)

    sync_names = {C.addressof(graph.features[0][1].contents): 'feature_sync',
                  C.addressof(graph.res_mem.contents): 'residual_sync',
                  C.addressof(graph.gate.contents): 'gate_sync'}
    for name, mem in getattr(graph, 'head_mems', {}).items():
        sync_names[C.addressof(mem.contents)] = 'sync_' + name
    api = graph.back.lib
    wrap(graph.kernel, 'pack_feature', 'feature_pack')
    wrap(graph, 'pack', 'residual_pack')
    if hasattr(graph, 'gather'):
        wrap(graph, 'gather', 'sparse_gather')
    wrap(api, 'rknn_mem_sync', lambda ctx, mem, direction: sync_names[C.addressof(mem.contents)])
    wrap(api, 'rknn_run', 'run')
    wrap(api, 'rknn_outputs_get', 'outputs_get')
    wrap(api, 'rknn_outputs_release', 'outputs_release')
    graph.io_spans = spans

def open_arm(stack, fm, bm, arm):
    if arm.startswith('bound'):
        from native_heads import open_bound
        graph = open_bound(stack, fm, bm)
    else:
        graph = open_gate_graph(stack, fm, bm)
    if arm.endswith('trace'):
        instrument(graph)
    return graph

base_detect = video.detect
def detailed_detect(graph, stage, *, fixed, trace):
    boxes, row = base_detect(graph, stage)
    if trace:
        spans = graph.io_spans
        assert all(row['join'] <= s <= e <= row['back_end'] for s,e,cpu in spans.values())
        row['rear_io_ns'] = dict(spans)
    if fixed:
        row['coarse_boxes'] = boxes.tolist()
        row['head_sha256'] = {}
        for name, head in graph.arrays.items():
            if hasattr(graph, 'logical_head') and name in graph.head_mems:
                head = graph.logical_head(name)
            row['head_sha256'][name] = hashlib.sha256(head.tobytes()).hexdigest()
    return boxes, row

if __name__ == '__main__':
    arm = os.environ['NPS_REAR_IO']
    if arm not in ('current','trace','bound','bound_trace'):
        raise ValueError(arm)
    fixed = '--phases' in sys.argv and sys.argv[sys.argv.index('--phases')+1] == 'fixed'
    trace = arm.endswith('trace')
    with ExitStack() as stack:
        if fixed or trace:
            stack.enter_context(patch.object(video, 'detect', partial(detailed_detect, fixed=fixed, trace=trace)))
        video.main(partial(open_arm, arm=arm), partial(video.R0, models=MODELS), 'PhaseP2_rear_io_' + arm)
