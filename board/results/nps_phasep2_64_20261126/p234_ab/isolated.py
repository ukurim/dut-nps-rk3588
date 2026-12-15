"""Time both optimized models on a single frozen RGB frame and precomputed residual."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import monotonic_ns

import cv2
import numpy as np

from replay_ab import open_graph, video
from phase_graph import BUNDLE

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(BUNDLE))
from motion import Motion, residual_canvas, rgb_canvas

def main():
    video.setup_motion('h264')
    motion=Motion('lk')
    images=sorted((BUNDLE/'example').glob('*.jpg'))
    assert len(images)>=2
    for image in images:
        bgr=cv2.imread(str(image))
        _,geo=rgb_canvas(bgr)
        plane=np.rint(residual_canvas(motion.step(bgr),geo)*255).astype(np.uint8)
    rgb=np.ascontiguousarray(bgr[:,:,::-1])
    assert plane.any()
    samples={'p2':[],'p234':[]}
    for round_id,arms in enumerate((('p2','p234'),('p234','p2')),1):
        for arm in arms:
            with ExitStack() as stack:
                graph=open_graph(stack,1,2,arm)
                assert video.setup_frequencies()==10**9
                for i in range(35):
                    start=monotonic_ns()
                    feat=graph.prefix(rgb)
                    front_end=monotonic_ns()
                    heads=graph.suffix(feat,plane)
                    back_end=monotonic_ns()
                    video.nms(graph.decoder.run(None,heads)[0],conf=video.SCORE,iou=.7)
                    end=monotonic_ns()
                    if i>=5:
                        t=graph.timings[-1]
                        samples[arm].append(dict(round=round_id,front_ms=(front_end-start)/1e6,
                            back_ms=(back_end-front_end)/1e6,back_run_ms=(t['back_run_end']-t['back_run_start'])/1e6,
                            front_run_ms=(t['front_run_end']-t['front_run_start'])/1e6,
                            rgb_to_coarse_ms=(end-start)/1e6))
                assert video.setup_frequencies()==10**9
    result={}
    for arm,rows in samples.items():
        result[arm]={k:{'mean':float(np.mean([r[k] for r in rows])),
                        'p95':float(np.percentile([r[k] for r in rows],95))}
                     for k in rows[0] if k!='round'}
    (HERE/'isolated.json').write_text(json.dumps(dict(source=[p.name for p in images],npu_hz=10**9,
          residual_nonzero=int(np.count_nonzero(plane)),summary=result,samples=samples),indent=2)+'\n')
    print({arm:{k:round(v['mean'],2) for k,v in r.items()} for arm,r in result.items()})

if __name__=='__main__':
    main()
