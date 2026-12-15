"""Quantize the unchanged DUT RGB front graph with RGB from the detection train split."""
import argparse
from pathlib import Path
from rknn.api import RKNN

cli=argparse.ArgumentParser()
cli.add_argument('onnx',type=Path)
cli.add_argument('dataset',type=Path)
cli.add_argument('out',type=Path)
a=cli.parse_args()

rknn=RKNN(verbose=True)
try:
    for name, ret in (
        ('config',lambda:rknn.config(target_platform='rk3588',optimization_level=3,
                                     mean_values=None,std_values=None,float_dtype='float16',
                                     quantized_dtype='w8a8',quantized_algorithm='normal',
                                     quantized_method='channel')),
        ('load',lambda:rknn.load_onnx(model=str(a.onnx))),
        ('build',lambda:rknn.build(do_quantization=True,dataset=str(a.dataset))),
        ('export',lambda:rknn.export_rknn(str(a.out))),
    ):
        code=ret()
        if code!=0:
            raise RuntimeError(f'{name} failed: {code}')
finally:
    rknn.release()
