"""Compile the supplied RGB/residual/active graph with the native ARM64 Toolkit2."""
from pathlib import Path
import sys

from rknn.api import RKNN

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / 'RK3588_DUT_G0_P345_E08_source/dut_g0_p345_e08_fp32.onnx'
TARGET = HERE / 'dut_g0_p345_e08_fp16.rknn'

def require(label, code):
    if code != 0:
        raise RuntimeError(f'{label} failed with return code {code}')

def compile_graph(source, target):
    compiler = RKNN(verbose=True)
    try:
        require('config', compiler.config(target_platform='rk3588', optimization_level=3))
        require('load_onnx', compiler.load_onnx(model=str(source)))
        require('build', compiler.build(do_quantization=False))
        require('export_rknn', compiler.export_rknn(str(target)))
        with target.open('rb') as f:
            if f.read(4) != b'RKNN':
                raise RuntimeError('Invalid RKNN magic')
    finally:
        compiler.release()

if __name__ == '__main__':
    if len(sys.argv) == 1:
        compile_graph(SOURCE, TARGET)
    elif len(sys.argv) == 2 and sys.argv[1] in ('front', 'rear'):
        base = HERE / sys.argv[1]
        compile_graph(base.with_suffix('.onnx'), base.with_suffix('.rknn'))
    else:
        raise SystemExit('Expected front or rear')
