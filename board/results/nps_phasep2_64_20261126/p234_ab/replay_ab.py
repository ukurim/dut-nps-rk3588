"""Replay the NPS P2 or P234 graph with shared capture, motion, R0 and timing."""
from contextlib import ExitStack
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'rear_io'), str(HERE.parent / 'gate_ab')]
import nps_video as video
from g0_pair import LateBoth
from gate_graph import ExternalGate
from native_heads import NativeHeads, open_bound
from phase_graph import MODELS
from replay_io import detailed_detect

class P234Graph(NativeHeads, ExternalGate, LateBoth):
    def __init__(self, stack, front_mask, back_mask):
        super().__init__(stack, mixed=True, back_path=HERE/'external_gate.rknn',
                         core_masks=(front_mask,back_mask))
        self.bind_gate(stack)
        self.bind_heads(stack, (2,3,4))

def open_graph(stack, front_mask, back_mask, arm):
    if arm=='p2':
        return open_bound(stack,front_mask,back_mask)
    if arm=='p234_original':
        graph=LateBoth(stack,mixed=True,core_masks=(front_mask,back_mask))
    else:
        graph=P234Graph(stack,front_mask,back_mask)
    rgb=np.full((640,640,3),114,np.uint8)
    graph.suffix(graph.prefix(rgb),np.zeros((640,640),np.uint8))
    graph.timings.clear()
    return graph

if __name__=='__main__':
    arm=os.environ['NPS_FUSION_AB']
    if arm not in ('p2','p234','p234_original'):
        raise ValueError(arm)
    fixed='--phases' in sys.argv and sys.argv[sys.argv.index('--phases')+1]=='fixed'
    with ExitStack() as stack:
        if fixed:
            stack.enter_context(patch.object(video,'detect',partial(detailed_detect,fixed=True,trace=False)))
        video.main(partial(open_graph,arm=arm),partial(video.R0,models=MODELS),'nps_fusion_'+arm)
