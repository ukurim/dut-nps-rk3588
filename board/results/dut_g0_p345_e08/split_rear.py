"""Extract independent P345 head groups and a residual-only encoder from rear.onnx."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from compile_fp16 import compile_graph

HERE = Path(__file__).resolve().parent
LEVELS = (3,4,5)


def extract(model, directory, boundary):
    model = onnx.shape_inference.infer_shapes(model)
    names = {f'/encoder/p{p}/p{p}.2/Mul_output_0':f'motion_p{p}' for p in LEVELS}
    for node in model.graph.node:
        for ports in (node.input,node.output):
            for i,name in enumerate(ports):
                ports[i] = names.get(name,name)
    for value in model.graph.value_info:
        value.name = names.get(value.name,value.name)
    groups = ((3,), (4,5)) if boundary == 3 else ((3,4), (5,))
    parts = [('encode',['residual'],list(names.values()))]
    for stem, group in zip(('head1','head2'),groups):
        sources = [f'{kind}_p{p}' for p in group for kind in ('rgb','motion')] + ['active']
        sinks = [f'{kind}_p{p}' for p in group for kind in ('reg','cls')]
        parts.append((stem,sources,sinks))
    extractor = onnx.utils.Extractor(model)
    for stem,sources,sinks in parts:
        part = extractor.extract_model(sources,sinks)
        onnx.checker.check_model(part)
        onnx.save(part,directory/f'{stem}.onnx')
    return parts


def validate(directory, parts):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    def session(path):
        return ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    reference = session(HERE/'rear.onnx')
    encoder,head1,head2 = [session(directory/f'{stem}.onnx') for stem,_,_ in parts]
    rng = np.random.default_rng(8)
    feed = {i.name:rng.random(i.shape,dtype=np.float32) for i in reference.get_inputs()}
    tested = {}
    for active in (0,1):
        if active == 0:
            original = feed['residual']
            feed['residual'] = np.zeros_like(original)
        else:
            feed['residual'] = original
        feed['active'].fill(active)
        baseline = dict(zip((v.name for v in reference.get_outputs()),reference.run(None,feed)))
        intermediate = dict(zip(parts[0][2],encoder.run(None,{'residual':feed['residual']})))
        actual = {}
        for runner, (_,sources,sinks) in zip((head1,head2),parts[1:]):
            actual.update(zip(sinks,runner.run(sinks,{name:feed[name] if name in feed else intermediate[name] for name in sources})))
        tested[active] = {name:float(np.max(np.abs(value-baseline[name]))) for name,value in actual.items()}
        for name,value in actual.items():
            np.testing.assert_array_equal(value,baseline[name])
    return tested


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    cli.add_argument('--boundary',type=int,choices=(3,4),default=3)
    a=cli.parse_args()
    folder=a.directory.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    parts=extract(onnx.load(HERE/'rear.onnx'),folder,a.boundary)
    (folder/'onnx_parity.json').write_text(json.dumps(dict(parts=parts,max_abs=validate(folder,parts)),indent=2)+'\n')
    for stem,_,_ in parts:
        compile_graph(folder/f'{stem}.onnx',folder/f'{stem}.rknn')
