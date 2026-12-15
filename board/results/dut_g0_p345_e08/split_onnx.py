"""Cut the DUT graph at the three RGB tensors that feed the motion fusion."""
from pathlib import Path
import json

import numpy as np
import onnx
import onnxruntime

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[2] / 'RK3588_DUT_G0_P345_E08_source/dut_g0_p345_e08_fp32.onnx'


def split():
    m = onnx.shape_inference.infer_shapes(onnx.load(ORIGINAL))
    cuts = {f'/model.{module}/cv2/act/Mul_output_0': (f'rgb_p{p}', [1, c, 640 >> p, 640 >> p])
            for module, p, c in [(15, 3, 64), (18, 4, 128), (21, 5, 256)]}
    for n in m.graph.node:
        for ports in (n.input, n.output):
            for i, name in enumerate(ports):
                if name in cuts:
                    ports[i] = cuts[name][0]
    seen = set()
    for v in m.graph.value_info:
        if v.name not in cuts:
            continue
        seen.add(v.name)
        v.name, shape = cuts[v.name]
        for dim, length in zip(v.type.tensor_type.shape.dim, shape):
            dim.dim_value = length
    assert seen == set(cuts)
    names = [name for name, _ in cuts.values()]
    outputs = [v.name for v in m.graph.output]
    for stem, sources, sinks in [('front', ['rgb'], names), ('rear', [*names, 'residual', 'active'], outputs)]:
        part = onnx.utils.Extractor(m).extract_model(sources, sinks)
        onnx.checker.check_model(part)
        onnx.save(part, HERE / (stem + '.onnx'))
    return names, outputs


def verify(names, outputs):
    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = 2
    def session(p):
        return onnxruntime.InferenceSession(str(p), opts, providers=['CPUExecutionProvider'])
    full, front, rear = [session(p) for p in (ORIGINAL, HERE/'front.onnx', HERE/'rear.onnx')]
    rng = np.random.default_rng(8)
    rgb = rng.random((1, 3, 640, 640), dtype=np.float32)
    rgb_tensors = dict(zip(names, front.run(names, {'rgb': rgb})))
    results = {}
    for active in (0, 1):
        residual = rng.random((1, 1, 640, 640), dtype=np.float32) * np.float32(active * .25)
        motion = dict(residual=residual, active=np.full((1, 1, 1, 1), active, np.float32))
        a = full.run(outputs, dict(rgb=rgb, **motion))
        b = rear.run(outputs, dict(**rgb_tensors, **motion))
        results[active] = {name: float(np.max(np.abs(x-y))) for name, x, y in zip(outputs, a, b)}
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)
    (HERE/'split_parity.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    verify(*split())
