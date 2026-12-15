"""Submit the front's logical P2 output directly using RKNN's NCHW input descriptor."""
from functools import partial

import numpy as np

from models import Input, check


def install(graph):
    """Configure an already loaded production G0 object for the NCHW input path."""
    source = graph.front.outputs['p2_feature']
    dest = graph.back.inputs['p2_feature']
    motion = graph.back.inputs['residual_p2']
    shape = tuple(source.dims[:source.n_dims])
    if (source.fmt, source.type, shape) != (0, 2, (1, 24, 160, 160)):
        raise ValueError('Expected the E3 logical NCHW INT8 P2 output')
    if (dest.fmt, dest.type, tuple(dest.dims[:dest.n_dims])) != (1, 2, (1, 160, 160, 24)):
        raise ValueError('Expected the E3 logical NHWC INT8 P2 input')
    if (motion.type, motion.fmt, tuple(motion.dims[:motion.n_dims])) != (2, 1, (1, 160, 160, 1)):
        raise ValueError('Unexpected residual input contract')
    codes = np.arange(-128, 128)
    mapped = np.clip(np.rint((codes - source.zp) * source.scale / dest.scale) + dest.zp, -128, 127)
    if not np.array_equal(codes, mapped):
        raise ValueError('P2 quantization differs across the graph boundary')
    graph.suffix = partial(_suffix, graph, dest, motion)
    return graph


def _suffix(graph, dest, motion, front, residual):
    feature = front['p2_feature']
    if feature.dtype != np.int8 or not feature.flags.c_contiguous or feature.shape != (1, 24, 160, 160):
        raise ValueError('Expected a contiguous logical P2 output from this frame')
    plane = graph.lut[residual].reshape(1, 160, 160, 1)
    desc = (Input * 2)()
    desc[dest.index] = Input(index=dest.index, buf=feature.ctypes.data, size=feature.nbytes,
                             type=2, fmt=0, pass_through=0)
    desc[motion.index] = Input(index=motion.index, buf=plane.ctypes.data, size=plane.nbytes,
                               type=2, fmt=motion.fmt, pass_through=0)
    check(graph.back.lib.rknn_inputs_set(graph.back.ctx, len(desc), desc), 'submit logical NCHW P2')
    back = graph.back.infer()
    return {**back, **{k: v for k, v in front.items() if k != 'p2_feature'}}
