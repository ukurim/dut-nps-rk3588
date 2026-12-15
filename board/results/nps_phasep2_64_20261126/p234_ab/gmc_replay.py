"""Use the scoped native motion library and record actual fixed worker dispatch counts."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
from functools import partial
import runpy
from unittest.mock import patch

from schedule_ab import video
import cross_pipeline

HERE=Path(__file__).resolve().parent

class ScopedMotion(cross_pipeline.FullMotion):
    def __init__(self,overlap,fast):
        if not fast:
            raise ValueError('the scoped library expects the existing fast affine kernel')
        library=os.environ.get('NPS_GMC_MOTION_LIB',HERE/'full_motion_scoped.so')
        super().__init__(overlap,fast,library=Path(library))

def setup_motion_cpu(cpu, setup, codec):
    setup(codec)
    available=os.sched_getaffinity(0)
    if cpu not in available or len(available)<2:
        raise RuntimeError(f'Cannot reserve CPU {cpu} from {sorted(available)}')
    os.sched_setaffinity(0,available-{cpu})

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out',required=True,type=Path)
    args,_=parser.parse_known_args()
    process=C.CDLL(None)
    calls=process.nps_fixed_gmc_calls
    calls.argtypes=[C.c_bool]
    calls.restype=C.c_ulong
    cpu=os.environ.get('NPS_RESIDUAL_CPU')
    setup=video.setup_motion if cpu is None else partial(setup_motion_cpu,int(cpu),video.setup_motion)
    with patch.object(cross_pipeline,'FullMotion',ScopedMotion), patch.object(video,'setup_motion',setup):
        runpy.run_path(str(HERE/'schedule_ab.py'),run_name='__main__')
    if os.environ.get('NPS_GMC_STACK'):
        (args.out/'maps.txt').write_text(Path('/proc/self/maps').read_text())
    (args.out/'gmc_dispatch.json').write_text(json.dumps(dict(lk_calls=calls(False),affine_calls=calls(True)))+'\n')
    if os.environ.get('NPS_GMC_MOTION_LIB'):
        resize=process.nps_serial_resize_calls
        resize.argtypes=[C.c_int]
        resize.restype=C.c_ulong
        (args.out/'resize_dispatch.json').write_text(json.dumps(dict(gray=resize(1),residual=resize(2)))+'\n')
