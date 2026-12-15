"""Cut existing G0 back operations by data dependency without editing learned weights."""
import csv
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import onnx
from onnx import utils, shape_inference
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ORIGINAL=ROOT/'RK3588_NPS_LateBoth64_AdaptedR0_20261126/models/g0_back.onnx'
M2='/fusion/encoder/p2/p2.2/Mul_output_0'
GATE='/fusion/Cast_output_0'
R34=['reg_p3','cls_p3','reg_p4','cls_p4']
R2=['reg_p2','cls_p2']
COMMON=['p2_feature','p3_feature','p4_feature','residual']
PARTS={
    'encode':(['residual'],[M2]),
    'p2':(['p2_feature',M2,GATE],R2),
    'p34':(['p3_feature','p4_feature',M2,GATE],R34),
}
def export():
    model=shape_inference.infer_shapes(onnx.load(ORIGINAL))
    lookup={n.name:n for n in model.graph.node}
    assert lookup['/fusion/ReduceMax'].input[0]=='residual'
    assert onnx.numpy_helper.to_array(lookup['/fusion/Constant'].attribute[0].t).item()==0.
    extractor=utils.Extractor(model)
    names={M2:'m2',GATE:'gate'}
    for stem,(inputs,outputs) in PARTS.items():
        part=extractor.extract_model(inputs,outputs)
        for val in list(part.graph.input)+list(part.graph.output)+list(part.graph.value_info):
            if val.name in names: val.name=names[val.name]
        for node in part.graph.node:
            for tokens in (node.input,node.output):
                for i,name in enumerate(tokens): tokens[i]=names.get(name,name)
        onnx.checker.check_model(part)
        onnx.save(part,str(HERE/(stem+'.onnx')))

def run_check():
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    ref=ort.InferenceSession(str(ORIGINAL),opts,providers=['CPUExecutionProvider'])
    parts={k:ort.InferenceSession(str(HERE/(k+'.onnx')),opts,providers=['CPUExecutionProvider']) for k in PARTS}
    rng=np.random.RandomState(261126)
    data={n.name:rng.normal(0,.3,n.shape).astype(np.float32) for n in ref.get_inputs()}
    rows=[]
    for name in ('empty','one_lsb','sparse','dense'):
        u=np.zeros((640,640),np.uint8)
        if name=='one_lsb': u[639,639]=1
        if name=='sparse': u[10::103,20::119]=rng.randint(1,256,size=u[10::103,20::119].shape)
        if name=='dense': u[:]=rng.randint(0,256,size=u.shape)
        data['residual']=u.astype(np.float32)[None,None]/255.
        target=ref.run(None,data)
        z=dict(data, gate=np.array([[[[u.any()]]]],np.float32))
        z['m2']=parts['encode'].run(None,{'residual':data['residual']})[0]
        computed={}
        for k in ('p2','p34'):
            session=parts[k]
            outputs=session.run(None,{p.name:z[p.name] for p in session.get_inputs()})
            computed.update({p.name:x for p,x in zip(session.get_outputs(),outputs)})
        diffs=[float(np.abs(computed[p.name]-y).max()) for p,y in zip(ref.get_outputs(),target)]
        rows.append(dict(input=name,gate=float(z['gate'].item()),max_abs=dict(zip([p.name for p in ref.get_outputs()],diffs))))
        assert max(diffs)<.0001,(name,diffs)
    (HERE/'onnx_parity.json').write_text(json.dumps(rows,indent=2)+'\n')

def groups():
    path=HERE.parents[1]/'nps_lateboth64_cost_20261126/layers/operators.csv'
    groups={}
    for row in csv.DictReader(path.open()):
        if row['arm']!='mixed':continue
        n=row['name'];idx=int(row['idx']);ms=float(row['mean_ms'])
        if idx==5: key='unattributed residual-sized convolution'
        elif idx in (6,7,8,9,10,11):key='global gate and three scalar gains'
        elif idx in (12,13,14):key='residual encoder through M2'
        elif idx in (16,19): key='residual encoder M2 to M3 and M4'
        elif idx in (15,18,22,23,29,30):key='P2 RGB-motion fusion'
        elif idx in (17,21,25,26,39,40):key='P3 RGB-motion fusion'
        elif idx in (20,24,27,28,49,50):key='P4 RGB-motion fusion'
        elif n.startswith('Conv:/reg.'):key='P'+str(int(n[len('Conv:/reg.')])+2)+' regression'
        elif n.startswith('Conv:/cls.'):key='P'+str(int(n[len('Conv:/cls.')])+2)+' classification'
        else:
            assert row['op'] in ('InputOperator','OutputOperator'),row
            key='tensor endpoints'
        groups[key]=groups.get(key,0.)+ms
    (HERE/'back_groups_ms.json').write_text(json.dumps({k:round(v,4) for k,v in groups.items()},indent=2)+'\n')
if __name__=='__main__':
    export();groups();run_check()
