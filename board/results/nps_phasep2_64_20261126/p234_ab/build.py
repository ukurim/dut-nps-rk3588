"""Move the existing Late-Both frame-wide gate outside the RKNN graph."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[3] / 'RK3588_NPS_LateBoth64_AdaptedR0_20261126/models/g0_back.onnx'
EXTERNAL = HERE / 'external_gate.onnx'

def export():
    model = onnx.load(ORIGINAL)
    nodes = {n.name:n for n in model.graph.node}
    reduce, zero, greater, cast = (nodes['/fusion/'+name] for name in ('ReduceMax','Constant','Greater','Cast'))
    assert reduce.op_type=='ReduceMax' and list(reduce.input)==['residual']
    assert {a.name:helper.get_attribute_value(a) for a in reduce.attribute}=={'axes':[1,2,3],'keepdims':1}
    assert zero.op_type=='Constant' and numpy_helper.to_array(zero.attribute[0].t).item()==0
    assert greater.op_type=='Greater' and list(greater.input)==[reduce.output[0],zero.output[0]]
    assert cast.op_type=='Cast' and list(cast.input)==list(greater.output)
    assert helper.get_attribute_value(cast.attribute[0])==TensorProto.FLOAT
    for node in (reduce,zero,greater,cast):
        model.graph.node.remove(node)
    consumers=[]
    for node in model.graph.node:
        for i, name in enumerate(node.input):
            if name==cast.output[0]:
                node.input[i]='residual_present'
                consumers.append(node.name)
    assert len(consumers)==3, consumers
    model.graph.input.append(helper.make_tensor_value_info('residual_present',TensorProto.FLOAT,[1,1,1,1]))
    onnx.checker.check_model(model)
    onnx.save(model, EXTERNAL)
    return consumers

def verify(consumers):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    old, new = (ort.InferenceSession(str(p),opts,providers=['CPUExecutionProvider']) for p in (ORIGINAL,EXTERNAL))
    rng = np.random.default_rng(3588)
    inputs = {v.name:rng.normal(size=v.shape).astype(np.float32) for v in old.get_inputs() if v.name!='residual'}
    checks = []
    for case in ('empty','last_lsb','sparse','dense'):
        plane = np.zeros((640,640),np.uint8)
        if case=='last_lsb':
            plane[-1,-1]=1
        elif case=='sparse':
            plane[::31,::47]=127
        elif case=='dense':
            plane=rng.integers(0,256,plane.shape,dtype=np.uint8)
        inputs['residual']=plane[None,None].astype(np.float32)/255.
        expected=old.run(None,inputs)
        actual=new.run(None,dict(inputs,residual_present=np.full((1,1,1,1),plane.any(),np.float32)))
        checks.append(dict(case=case,differences=[int(np.count_nonzero(a!=b)) for a,b in zip(expected,actual)]))
        assert not any(checks[-1]['differences']), checks[-1]
    (HERE/'onnx_parity.json').write_text(json.dumps(dict(consumers=consumers,checks=checks),indent=2)+'\n')

def compile_rknn():
    from rknn.api import RKNN
    original_cwd=Path.cwd()
    with tempfile.TemporaryDirectory(prefix='nps_p234_build_') as tmp:
        os.chdir(tmp)
        compiler=RKNN(verbose=False)
        try:
            assert compiler.config(target_platform='rk3588',optimization_level=3)==0
            assert compiler.load_onnx(model=str(EXTERNAL))==0
            assert compiler.build(do_quantization=False)==0
            assert compiler.export_rknn(str(HERE/'external_gate.rknn'))==0
        finally:
            compiler.release()
            os.chdir(original_cwd)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--verify-only',action='store_true')
    args=cli.parse_args()
    verify(export())
    if not args.verify_only:
        compile_rknn()
