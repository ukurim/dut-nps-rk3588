"""Build FP16 cuts with the same RK3588 toolkit version as the package."""
from pathlib import Path
import os
from rknn.api import RKNN

HERE=Path(__file__).resolve().parent
work=Path('/tmp/nps_partition_compiler/work')
for part in ('encode','p2','p34'):
    temp=work/part
    temp.mkdir(parents=True,exist_ok=True)
    os.chdir(temp)
    r=RKNN(verbose=False)
    try:
        assert r.config(target_platform='rk3588',optimization_level=3)==0
        assert r.load_onnx(model=str(HERE/(part+'.onnx')))==0
        assert r.build(do_quantization=False)==0
        assert r.export_rknn(str(HERE/(part+'.rknn')))==0
        print('BUILT',part,flush=True)
    finally:
        r.release()
