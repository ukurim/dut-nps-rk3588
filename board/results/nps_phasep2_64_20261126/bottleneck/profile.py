"""Break down PhaseP2's bound front/back calls, then enable per-operator RKNN profiling."""
from contextlib import ExitStack, nullcontext
import ctypes as C
import hashlib
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import cv2
import numpy as np

import phase_graph
from layers_masks import Perf, read_layers
from motion import Motion, rgb_canvas, residual_canvas
from nps_video import setup_motion, setup_frequencies
from query import LIB, CONTEXT, IOCount, query, check

DIR=Path(__file__).resolve().parent

class Profiled(phase_graph.Part):
    def __init__(self,path):
        self.ctx=CONTEXT();self.lib=C.CDLL(LIB)
        check(self.lib.rknn_init(C.byref(self.ctx),bytes(path),0,8,None),'RKNN per-op profiling')
        try:
            sizes=IOCount()
            check(self.lib.rknn_query(self.ctx,0,C.byref(sizes),C.sizeof(sizes)),'query counts')
            self.inputs=[query(self,i,1) for i in range(sizes.n_input)]
            self.outputs=[query(self,i,2) for i in range(sizes.n_output)]
        except BaseException:
            self.close();raise

def main():
    setup_motion('h264')
    motion=Motion('lk')
    for p in sorted((phase_graph.BUNDLE/'example').glob('*.jpg')):
        bgr=cv2.imread(str(p));_,geo=rgb_canvas(bgr)
        plane=np.rint(residual_canvas(motion.step(bgr),geo)*255).astype(np.uint8)
    assert plane.any()
    rgb=np.ascontiguousarray(bgr[:,:,::-1])
    marks={'front_run':('front_run_start','front_run_end'),'feature_bridge':('bridge_start','features_done'),
           'residual_bridge':('features_done','bridge_done'),'back_run':('back_run_start','back_run_end'),
           'back_read':('back_run_end','back_read_end')}
    stages=[];layers={'front':[],'back':[]};heads=None
    for measured in (False,True):
        with ExitStack() as stack:
            with patch.object(phase_graph,'Part',Profiled) if measured else nullcontext():
                g=phase_graph.open_graph(stack,1,2)
            for i in range(13):
                out=g.suffix(g.prefix(rgb),plane)
                if i<3:continue
                if not measured:
                    t=g.timings[-1]
                    stages.append({k:(t[b]-t[a])/1e6 for k,(a,b) in marks.items()})
                else:
                    for name,part in [('front',g.front),('back',g.back)]:
                        perf=Perf()
                        check(part.lib.rknn_query(part.ctx,3,C.byref(perf),C.sizeof(perf)),'read hardware profile')
                        assert perf.perf_data and 0<perf.data_len<16_000_000
                        text=C.string_at(perf.perf_data,perf.data_len).decode().strip('\0')
                        if i==3:(DIR/(name+'_operators.txt')).write_text(text)
                        layers[name].append(read_layers(name,text))
            h={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in out.items()}
            if heads is not None:assert h==heads
            heads=h
    def group(steps):
        records=[]
        for at in zip(*steps):
            row=at[0]
            assert all((v['idx'],v['op'],v['name'])==(row['idx'],row['op'],row['name']) for v in at)
            records.append(dict(index=row['idx'],op=row['op'],name=row['name'],target=row['target'],mean_ms=mean(v['us'] for v in at)/1000))
        return records
    result=dict(clock_at_end=setup_frequencies(),img=p.name,nonzero_pixels=int(np.count_nonzero(plane)),
                plain_samples=stages,plain_means={k:mean(r[k] for r in stages) for k in marks},
                layers={name:group(steps) for name,steps in layers.items()},heads_sha256=heads)
    (DIR/'profile.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['plain_means'])
    for name,seq in result['layers'].items():
        print(name,sorted(seq,key=lambda r:-r['mean_ms'])[:7])
if __name__=='__main__':main()
