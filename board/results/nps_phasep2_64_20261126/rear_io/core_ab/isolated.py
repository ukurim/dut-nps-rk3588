"""Run one warmed G0 frame at a time, with the same RGB and precomputed motion input."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic_ns

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]/'gate_ab')]
from nps_video import SCORE, nms, setup_frequencies, setup_motion
from native_heads import open_bound
from phase_graph import BUNDLE
sys.path.insert(0, str(BUNDLE))
from motion import Motion, residual_canvas, rgb_canvas

def stats(values):
    values = list(values)
    return dict(mean=float(np.mean(values)),p95=float(np.percentile(values,95)))

def main():
    setup_motion('h264')
    motion = Motion('lk')
    inputs = sorted((BUNDLE/'example').glob('*.jpg'))
    assert len(inputs) >= 2
    for path in inputs:
        bgr = cv2.imread(str(path))
        _, geometry = rgb_canvas(bgr)
        plane = np.rint(residual_canvas(motion.step(bgr),geometry)*255).astype(np.uint8)
    assert plane.any()
    rgb = np.ascontiguousarray(bgr[:,:,::-1])
    result = {arm:[] for arm in ['single','split']}
    reference = None
    for rd,arms in enumerate(((1,2),(2,1)),1):
        for rear in arms:
            arm = 'single' if rear==1 else 'split'
            with ExitStack() as stack:
                graph = open_bound(stack,1,rear)
                assert setup_frequencies() == 10**9
                for i in range(35):
                    start = monotonic_ns()
                    features = graph.prefix(rgb)
                    front = monotonic_ns()
                    heads = graph.suffix(features,plane)
                    back = monotonic_ns()
                    boxes = nms(graph.decoder.run(None,heads)[0],conf=SCORE,iou=.7)
                    end = monotonic_ns()
                    times = graph.timings[-1]
                    if i>=5:
                        f = (times['front_run_end']-times['front_run_start'])/1e6
                        b = (times['back_run_end']-times['back_run_start'])/1e6
                        result[arm].append(dict(round=rd,front_rknn=f,back_rknn=b,run_sum=f+b,
                            front_ms=(front-start)/1e6,back_ms=(back-front)/1e6,
                            input_to_heads_ms=(back-start)/1e6,input_to_boxes_ms=(end-start)/1e6))
                assert setup_frequencies() == 10**9
                dense={k:(graph.logical_head(k) if k in graph.head_mems else a) for k,a in heads.items()}
                hashes={k:hashlib.sha256(a.tobytes()).hexdigest() for k,a in dense.items()}
                observed=dict(sha256=hashes,boxes=boxes.tolist())
                if reference is None:
                    reference=observed
                else:
                    assert reference==observed
    summary={arm:{k:stats(r[k] for r in rows) for k in rows[0] if k!='round'} for arm,rows in result.items()}
    (HERE/'isolated.json').write_text(json.dumps(dict(source=[p.name for p in inputs],residual_nonzero=int(np.count_nonzero(plane)),
           counts={k:len(v) for k,v in result.items()},output_check=reference,summary=summary,samples=result),indent=2)+'\n')
    print(summary)
if __name__=='__main__':
    main()
