"""A short, separate experiment on CPU affinity during a stream's first LK update."""
import json
import os
import argparse
from contextlib import ExitStack, closing
from functools import partial
from unittest.mock import patch

from run_panel import OUT, TRACKER, WINDOWS, fused_prepare, online, realtime_640, replay


def bind_first_call(original):
    def residual(board,*args,**kwargs):
        if getattr(board,'first_lk_started',False):
            return original(board,*args,**kwargs)
        board.first_lk_started = True
        previous = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0,previous.intersection((4,5,6,7)))
            return original(board,*args,**kwargs)
        finally:
            os.sched_setaffinity(0,previous)
    return residual


def main(combined=False):
    protocol = TRACKER/'cpp_640_ab/backend_protocol.json'
    replay.cv2.setNumThreads(4)
    original = replay.Board.residual
    first_big = bind_first_call(original)
    clips = list(WINDOWS)
    with ExitStack() as stack:
        graph = stack.enter_context(closing(replay.G0('sparse','dma')))
        refs = [stack.enter_context(closing(replay.Refiner(mask,1,True,True))) for mask in (2,4)]
        baseline = graph.prepare_rgb
        candidate = partial(fused_prepare,graph)
        np = replay.np
        graph.suffix(graph.prefix(np.full((640,640,3),114,np.uint8)),np.zeros((160,160),np.uint8))
        for run in range(3 if combined else 7):
            phase = 'fixed' if not run else 'live'+str(run)
            offset = run%len(clips)
            for clip in clips[offset:]+clips[:offset]:
                count = WINDOWS[clip] if combined else 20
                arms = ('base','combined') if combined else ('auto','first_big')
                if (run+clips.index(clip))%2:
                    arms = arms[::-1]
                for arm in arms:
                    dest = OUT/('combined' if combined else 'startup')/phase/clip/arm
                    if (dest/'.complete').exists():
                        continue
                    dest.mkdir(parents=True,exist_ok=True)
                    video = TRACKER/'risk_ablation/video'/('UAVSwarm-'+clip+'.mp4')
                    os.environ['LK87_FALLBACK_AUDIT'] = str(dest/'fallback.csv')
                    graph.prepare_rgb = baseline if arm=='base' else candidate
                    with realtime_640(refs) as split_at, patch.object(
                            replay.Board,'residual',first_big if arm in ('first_big','combined') else original):
                        online.replay(graph,refs,clip,dest,count,protocol,source=video,backend='cpp',
                                      fixed=(phase=='fixed'),r0_split_at=split_at)
                    (dest/'.complete').touch()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--combined',action='store_true',help='Compare both changes together with the original policy.')
    main(parser.parse_args().combined)
