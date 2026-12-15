"""Query both compiled graphs on the same real nonzero input with layer timing enabled."""
from contextlib import ExitStack
import ctypes as C
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch
import cv2
import numpy as np
from gate_graph import HERE, open_gate_graph
import phase_graph
from nps_video import setup_motion
from motion import Motion, rgb_canvas, residual_canvas
from layers_masks import Perf, read_layers
from query import check
sys.path.append(str(HERE.parent/'bottleneck'))
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('phase_profile',HERE.parent/'bottleneck/profile.py')
profile=module_from_spec(spec)
spec.loader.exec_module(profile)

def main():
    setup_motion('h264')
    motion=Motion('lk')
    for p in sorted((phase_graph.BUNDLE/'example').glob('*.jpg')):
        bgr=cv2.imread(str(p))
        _,geo=rgb_canvas(bgr)
        plane=np.rint(residual_canvas(motion.step(bgr),geo)*255).astype(np.uint8)
    assert plane.any()
    rgb=np.ascontiguousarray(bgr[:,:,::-1])
    out={}
    for name,factory in [('original',phase_graph.open_graph),('external',open_gate_graph)]:
        with ExitStack() as stack,patch.object(phase_graph,'Part',profile.Profiled):
            graph=factory(stack,1,2)
            runs=[]
            for i in range(12):
                graph.suffix(graph.prefix(rgb),plane)
                if i<2:continue
                perf=Perf()
                check(graph.back.lib.rknn_query(graph.back.ctx,3,C.byref(perf),C.sizeof(perf)),'layer timing')
                assert perf.perf_data and 0<perf.data_len<16_000_000
                raw=C.string_at(perf.perf_data,perf.data_len).decode().strip('\0')
                if i==2:(HERE/(name+'_back_ops.txt')).write_text(raw)
                runs.append(read_layers(name,raw))
            groups=[]
            for records in zip(*runs):
                first=records[0]
                assert all(r['idx']==first['idx'] and r['name']==first['name'] for r in records)
                groups.append(dict(op=first['op'],name=first['name'],target=first['target'],mean_ms=mean(r['us'] for r in records)/1000))
            out[name]=groups
    assert any(r['op']=='ReduceMax' for r in out['original'])
    assert not any(r['op']=='ReduceMax' for r in out['external'])
    (HERE/'operators.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
