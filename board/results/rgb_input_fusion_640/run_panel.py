"""Replay the same short windows using either the current policy or the fused RGB writer."""
import json
import os
import sys
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE = OUT.parent/'g0_dual_r0_640'
TRACKER = BASE/'improved_mot'
sys.path[:0] = [str(TRACKER),str(BASE)]
import online
import replay
from realtime_640 import realtime_640
from prepare import fused_prepare

WINDOWS = json.loads((OUT.parent/'unified_640_typical/windows.json').read_bytes())


def main():
    protocol = TRACKER/'cpp_640_ab/backend_protocol.json'
    replay.cv2.setNumThreads(4)
    with ExitStack() as stack:
        graph = stack.enter_context(closing(replay.G0('sparse','dma')))
        refs = [stack.enter_context(closing(replay.Refiner(mask,1,True,True))) for mask in (2,4)]
        np = replay.np
        graph.suffix(graph.prefix(np.full((640,640,3),114,np.uint8)),np.zeros((160,160),np.uint8))
        baseline = graph.prepare_rgb
        for run,phase in enumerate(('fixed','live1','live2','live3','live4')):
            for j,(clip,count) in enumerate(WINDOWS.items()):
                video = TRACKER/'risk_ablation/video'/('UAVSwarm-'+clip+'.mp4')
                arms = ('base','fused') if (run+j)%2==0 else ('fused','base')
                for arm in arms:
                    dest = OUT/phase/clip/arm
                    if (dest/'.complete').exists():
                        continue
                    dest.mkdir(parents=True,exist_ok=True)
                    os.environ['LK87_FALLBACK_AUDIT'] = str(dest/'fallback.csv')
                    graph.prepare_rgb = baseline if arm=='base' else partial(fused_prepare,graph)
                    with realtime_640(refs) as split_at:
                        print(phase,clip,arm,flush=True)
                        online.replay(graph,refs,clip,dest,count,protocol,source=video,backend='cpp',
                                      fixed=(phase=='fixed'),r0_split_at=split_at)
                    (dest/'.complete').touch()


if __name__=='__main__':
    main()
