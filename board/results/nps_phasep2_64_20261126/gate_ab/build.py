"""Replace the verified max(residual)>0 branch with one scalar input."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
original = HERE.parents[3] / 'RK3588_NPS_PhaseP2_64_AdaptedR0_20261126/models/g0_back.onnx'
model = onnx.load(str(original))
nodes = {n.name:n for n in model.graph.node}
reduce, zero, greater, cast = [nodes[n] for n in ('/ReduceMax','/Constant','/Greater','/Cast')]
attrs = {a.name:helper.get_attribute_value(a) for a in reduce.attribute}
assert reduce.op_type == 'ReduceMax' and list(reduce.input) == ['residual']
assert attrs == {'axes':[1,2,3], 'keepdims':1}
assert numpy_helper.to_array(zero.attribute[0].t).item() == 0
assert greater.op_type == 'Greater' and list(greater.input) == [reduce.output[0],zero.output[0]]
assert cast.op_type == 'Cast' and list(cast.input) == list(greater.output)
assert helper.get_attribute_value(cast.attribute[0]) == TensorProto.FLOAT
for node in (reduce, zero, greater, cast):
    model.graph.node.remove(node)
for node in model.graph.node:
    for i, name in enumerate(node.input):
        if name == cast.output[0]:
            node.input[i] = 'residual_present'
model.graph.input.append(helper.make_tensor_value_info('residual_present',TensorProto.FLOAT,[1,1,1,1]))
onnx.checker.check_model(model)
variant = HERE/'external_gate.onnx'
onnx.save(model,str(variant))

options = ort.SessionOptions()
options.intra_op_num_threads = options.inter_op_num_threads = 1
baseline, candidate = [ort.InferenceSession(str(p),options,providers=['CPUExecutionProvider']) for p in (original,variant)]
rng = np.random.default_rng(261126)
feature = rng.normal(size=(1,24,160,160)).astype(np.float32)
checks = []
for sample in ('blank', 'last_pixel_one','sparse','dense'):
    plane = np.zeros((640,640),np.uint8)
    if sample == 'last_pixel_one': plane[-1,-1] = 1
    if sample == 'sparse': plane[::53,::41] = 7
    if sample == 'dense': plane[:] = rng.integers(0,256,plane.shape,dtype=np.uint8)
    inputs = dict(p2_feature=feature,residual=plane[None,None].astype(np.float32)/255)
    a = baseline.run(None,inputs)
    b = candidate.run(None,dict(inputs,residual_present=np.full((1,1,1,1),plane.any(),np.float32)))
    diffs = [int(np.count_nonzero(x!=y)) for x,y in zip(a,b)]
    checks.append(dict(case=sample,different_elements=diffs))
    assert not any(diffs),checks[-1]
(HERE/'onnx_checks.json').write_text(json.dumps(checks,indent=2)+'\n')

from rknn.api import RKNN
with tempfile.TemporaryDirectory(prefix='phasep2_gate_build_') as temp:
    os.chdir(temp)
    compiler=RKNN(verbose=False)
    try:
        assert compiler.config(target_platform='rk3588',optimization_level=3)==0
        assert compiler.load_onnx(model=str(variant))==0
        assert compiler.build(do_quantization=False)==0
        assert compiler.export_rknn(str(HERE/'external_gate.rknn'))==0
    finally:
        compiler.release()
        os.chdir(HERE)
for p in (original,variant,HERE/'external_gate.rknn'):
    print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
