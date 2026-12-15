"""Compile a latency prototype with an independently scheduled P2 residual input."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from rknn.api import RKNN

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'yolo640_z1_int8_pYSHAF'
FEATURE = '/model.18/cv2/act/Mul_output_0'
FEATURE_SHAPE = (1, 24, 160, 160)
RESIDUAL_SHAPE = (1, 1, 160, 160)
CONFIG = dict(target_platform='rk3588', quantized_dtype='w8a8',
              quantized_algorithm='normal', quantized_method='channel', optimization_level=3)


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                providers=['CPUExecutionProvider'])


def split_graphs():
    source = onnx.shape_inference.infer_shapes(onnx.load(str(BASE / 'z1_p234_heads_640.onnx')))
    heads = [output.name for output in source.graph.output]
    prefix = onnx.utils.Extractor(source).extract_model(['image'], [FEATURE, *heads[2:]])
    suffix = onnx.utils.Extractor(source).extract_model([FEATURE], heads[:2])
    for value in (prefix.graph.output[0], suffix.graph.input[0]):
        for dim, size in zip(value.type.tensor_type.shape.dim, FEATURE_SHAPE):
            dim.dim_value = size
    plain_suffix = onnx.ModelProto()
    plain_suffix.CopyFrom(suffix)

    # Fixed nonzero probe weights exercise the production-shaped branch. They have not been trained.
    rng = np.random.default_rng(3588)
    stem = np.zeros((8, 1, 3, 3), dtype=np.float32)
    stem[:, 0, 1, 1] = 1
    stem += rng.uniform(-.12, .12, stem.shape).astype(np.float32)
    projection = rng.uniform(-.35, .35, (24, 8, 1, 1)).astype(np.float32)
    suffix.graph.input.append(helper.make_tensor_value_info('motion', TensorProto.FLOAT, RESIDUAL_SHAPE))
    suffix.graph.initializer.extend((numpy_helper.from_array(stem, 'motion_stem'),
                                     numpy_helper.from_array(projection, 'motion_projection')))
    for node in suffix.graph.node:
        for i, name in enumerate(node.input):
            if name == FEATURE:
                node.input[i] = 'fused_feature'
    motion_nodes = [
        helper.make_node('Conv', ['motion', 'motion_stem'], ['motion_hidden'],
                         name='motion_stem', pads=[1, 1, 1, 1]),
        helper.make_node('Relu', ['motion_hidden'], ['motion_activated'], name='motion_activation'),
        helper.make_node('Conv', ['motion_activated', 'motion_projection'],
                         ['motion_delta'], name='motion_projection'),
        helper.make_node('Add', [FEATURE, 'motion_delta'], ['fused_feature'], name='p2_fusion'),
    ]
    head_nodes = list(suffix.graph.node)
    del suffix.graph.node[:]
    suffix.graph.node.extend([*motion_nodes, *head_nodes])
    for graph in (prefix, suffix):
        onnx.checker.check_model(graph)
    onnx.save(prefix, str(ROOT / 'prefix.onnx'))
    onnx.save(suffix, str(ROOT / 'suffix.onnx'))
    return prefix, suffix, plain_suffix


def motion_plane(gray, previous):
    if previous is None:
        return np.zeros(RESIDUAL_SHAPE, dtype=np.float32)
    prev_half = cv2.resize(previous, (320, 320))
    curr_half = cv2.resize(gray, (320, 320))
    keypoints = cv2.goodFeaturesToTrack(prev_half, 1000, .01, 1)
    motion = None
    if keypoints is not None:
        current, status, _ = cv2.calcOpticalFlowPyrLK(prev_half, curr_half, keypoints, None)
        valid = status[:, 0] != 0
        if np.count_nonzero(valid) >= 2:
            motion, _ = cv2.estimateAffinePartial2D(keypoints[valid], current[valid])
    if motion is None:
        motion = np.eye(2, 3, dtype=np.float64)
    motion[:, 2] *= 2
    warped = cv2.warpAffine(previous, motion, (640, 640))
    support = cv2.warpAffine(np.ones_like(previous), motion, (640, 640), flags=cv2.INTER_NEAREST)
    residual = cv2.absdiff(gray, warped) * support
    residual = cv2.GaussianBlur(residual, (5, 5), 1.5)
    residual = cv2.resize(residual, (160, 160))
    return np.ascontiguousarray(residual[None, None], dtype=np.float32) / np.float32(255)


def calibrate(prefix, suffix, plain_suffix):
    samples = (BASE / 'dataset.txt').read_text().splitlines()
    folder = ROOT / 'calibration'
    folder.mkdir(exist_ok=True)
    front, fused, reference = map(session, (prefix, suffix, plain_suffix))
    paths, zero_errors, nonzero_responses = [], [], []
    previous, previous_group = None, None
    for i, filename in enumerate(samples):
        image = np.load(filename, allow_pickle=False)
        feature = front.run([FEATURE], {'image': image})[0]
        rgb = np.rint(image[0].transpose(1, 2, 0) * 255).astype(np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        group = Path(filename).stem.rsplit('_', 1)[0]
        residual = motion_plane(gray, previous if previous_group == group else None)
        previous, previous_group = gray, group
        feat_path, res_path = (folder / f'{i:03d}_{k}.npy' for k in ('feature', 'motion'))
        np.save(feat_path, feature, allow_pickle=False)
        np.save(res_path, residual, allow_pickle=False)
        paths.append(f'{feat_path} {res_path}\n')
        if i % 12 != 1:
            continue
        original = reference.run(None, {FEATURE: feature})
        zero = fused.run(None, {FEATURE: feature, 'motion': np.zeros_like(residual)})
        nonzero = fused.run(None, {FEATURE: feature, 'motion': residual})
        zero_errors.append(max(float(np.max(np.abs(a - b))) for a, b in zip(original, zero)))
        nonzero_responses.append(max(float(np.max(np.abs(a - b))) for a, b in zip(zero, nonzero)))
    assert all(error == 0 for error in zero_errors) and any(nonzero_responses)
    (ROOT / 'suffix_dataset.txt').write_text(''.join(paths))
    return dict(calibration_frames=len(samples), zero_residual_max_error=zero_errors,
                real_residual_max_response=nonzero_responses)


def build(part, dataset):
    start = perf_counter()
    rknn = RKNN(verbose=True, verbose_file=str(ROOT / f'{part}.toolkit.log'))
    try:
        assert rknn.config(**CONFIG) == 0
        assert rknn.load_onnx(model=str(ROOT / f'{part}.onnx')) == 0
        assert rknn.build(do_quantization=True, dataset=str(dataset)) == 0
        assert rknn.export_rknn(str(ROOT / f'{part}.rknn')) == 0
    finally:
        rknn.release()
    return round(perf_counter() - start, 3)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    summary = calibrate(*split_graphs())
    print(summary, flush=True)
    summary['suffix_build_seconds'] = build('suffix', ROOT / 'suffix_dataset.txt')
    summary['prefix_build_seconds'] = build('prefix', BASE / 'dataset.txt')
    (ROOT / 'build.json').write_text(json.dumps(summary, indent=2) + '\n')
