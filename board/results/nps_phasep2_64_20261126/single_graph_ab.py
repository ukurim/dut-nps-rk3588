"""Measure exported graph pairs without video queues, R0, or overlapped RGB and LK."""
from contextlib import ExitStack
import hashlib
import json
from time import monotonic_ns as now
import cv2
import numpy as np
from nps_video import setup_motion,setup_frequencies
from core_masks import open_nps_graph
from phase_graph import open_graph,HERE,BUNDLE
from motion import Motion,rgb_canvas,residual_canvas
from summarize_runs import dist

def main():
    setup_motion('h264')
    m=Motion('lk')
    for p in sorted((BUNDLE/'example').glob('*.jpg')):
        bgr=cv2.imread(str(p)); _,geo=rgb_canvas(bgr)
        residual=np.rint(residual_canvas(m.step(bgr),geo)*255).astype(np.uint8)
    rgb=np.ascontiguousarray(bgr[:,:,::-1])
    assert residual.any()
    cases=[('phase',1,1),('late',1,1),('phase',1,2),('phase',3,2),('phase',3,3),('late',3,3)]
    rows=[];hashes={}
    for rnd,order in enumerate((cases,list(reversed(cases))),1):
        for arm,fm,bm in order:
            with ExitStack() as stack:
                g=(open_graph if arm=='phase' else open_nps_graph)(stack,fm,bm)
                for i in range(13):
                    t0=now();features=g.prefix(rgb);t1=now();heads=g.suffix(features,residual);t2=now();v=g.timings[-1]
                    if i>=3:
                        fr=(v['front_run_end']-v['front_run_start'])/1e6;ba=(v['back_run_end']-v['back_run_start'])/1e6
                        rows.append(dict(model=arm,mask=[fm,bm],round=rnd,front_run=fr,back_run=ba,sum_run=fr+ba,
                            front_ms=(t1-t0)/1e6,back_ms=(t2-t1)/1e6,input_to_six_heads=(t2-t0)/1e6,freq_hz=setup_frequencies()))
                h={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in heads.items()}
                assert h==hashes.setdefault(arm,h), (arm,fm,bm)
    stats={}
    for arm,fm,bm in cases:
        group=[r for r in rows if r['model']==arm and r['mask']==[fm,bm]]
        stats[f'{arm}_{fm}_{bm}']={k:dist(r[k] for r in group) for k in ('front_run','back_run','sum_run','front_ms','back_ms','input_to_six_heads')}
    (HERE/'single_graph_ab.json').write_text(json.dumps(dict(input=str(p),residual_nonzero=int(np.count_nonzero(residual)),stats=stats,hashes=hashes,rows=rows),indent=2)+'\n')
    for k,s in stats.items():print(k,s['sum_run'],s['input_to_six_heads'],flush=True)
if __name__=='__main__':main()
