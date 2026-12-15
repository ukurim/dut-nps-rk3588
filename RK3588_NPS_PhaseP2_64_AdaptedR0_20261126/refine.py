"""NPS detail-only refinement with native sampling and bounded box decoding."""
from pathlib import Path
import math

import numpy as np


def sample_patch(rgb, center, field, scale=1.):
    """Match grid_sample bilinear sampling, align_corners=False, on native RGB."""
    height, width = rgb.shape[:2]
    steps = (np.arange(96, dtype=np.float32) + np.float32(.5)) * np.float32(field / 96.)
    u = np.float32(center[0] - field / 2.) + steps
    v = np.float32(center[1] - field / 2.) + steps
    gx, gy = np.meshgrid(u, v)
    valid = (gx >= 0) & (gx <= width) & (gy >= 0) & (gy <= height)
    sx = np.float32(center[0]) + (gx - np.float32(center[0])) / np.float32(scale)
    sy = np.float32(center[1]) + (gy - np.float32(center[1])) / np.float32(scale)
    # Repeat the normalization round trip used by torch grid_sample.
    x = ((np.float32(2.) * sx / np.float32(width) - np.float32(1.)) + np.float32(1.)) * np.float32(width / 2.) - np.float32(.5)
    y = ((np.float32(2.) * sy / np.float32(height) - np.float32(1.)) + np.float32(1.)) * np.float32(height / 2.) - np.float32(.5)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    dx, dy = x - x0.astype(np.float32), y - y0.astype(np.float32)
    patch = np.zeros((96, 96, 3), np.float32)
    for ix, iy, weight in ((x0, y0, (1-dx)*(1-dy)), (x0+1, y0, dx*(1-dy)),
                            (x0, y0+1, (1-dx)*dy), (x0+1, y0+1, dx*dy)):
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        values = rgb[np.clip(iy, 0, height-1), np.clip(ix, 0, width-1)].astype(np.float32) / np.float32(255.)
        patch += values * (weight * inside)[..., None]
    patch[~valid] = np.float32(114./255.)
    return np.concatenate((patch.transpose(2, 0, 1), valid[None].astype(np.float32)), 0)


def prepare_inputs(rgb, boxes, geometry, scales=None):
    count = len(boxes)
    pixels = np.empty((count, 4, 96, 96), np.float32)
    rois = np.empty((count, 4), np.float32)
    features = np.empty((count, 4), np.float32)
    sx, sy = float(geometry['scale_x']), float(geometry['scale_y'])
    shift = np.array([geometry['left'], geometry['top']], np.float32)
    for index, box in enumerate(boxes):
        native = (np.asarray(box, np.float32).reshape(2, 2) - shift) / np.array([sx, sy], np.float32)
        width, height = np.maximum(native[1] - native[0], 1e-4)
        center = (native[0] + native[1]) / 2
        field = max(96., 4. * max(width, height, 1.))
        pixels[index] = sample_patch(rgb, center, field, 1. if scales is None else scales[index])
        half_roi = np.maximum([8., 8.], 2*np.array([width, height])) * (48. / field)
        rois[index] = np.r_[48.-half_roi, 48.+half_roi]
        features[index] = (math.log(width/field), math.log(height/field), sx, sy)
    return pixels, rois, features


def decode(boxes, offsets):
    box = np.asarray(boxes, np.float32)
    delta = np.tanh(np.asarray(offsets, np.float32))
    size = np.maximum(box[:, 2:] - box[:, :2], np.float32(1e-4))
    center = (box[:, :2] + box[:, 2:]) / np.float32(2.) + size * delta[:, :2]
    refined_size = size * np.exp(np.float32(math.log(3.)) * delta[:, 2:])
    return np.clip(np.concatenate((center-refined_size/2, center+refined_size/2), 1), 0., 640.).astype(np.float32)


def select_candidates(detections, budget=32):
    values = np.asarray(detections, np.float32)
    if len(values) == 0:
        return np.empty(0, dtype=np.int64)
    size = values[:, 2:4] - values[:, :2]
    center = (values[:, 2:4] + values[:, :2]) / 2
    valid = np.isfinite(values).all(1) & (size > 0).all(1) & ((center >= 0) & (center <= 640)).all(1)
    selected = np.flatnonzero(valid)
    return selected[np.argsort(-values[selected, 4], kind='stable')[:budget]]


class R0Refiner:
    def __init__(self, model_dir, backend='onnx', core_mask=None, backbone=None, threads=4, variant='bn'):
        import onnxruntime as ort
        self.model_dir = Path(model_dir)
        self.backend = backend
        self.variant = variant
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.npu = None
        self.backbone = backbone
        if backend == 'onnx':
            self.full = ort.InferenceSession(str(self.model_dir/f'r0_{variant}_full.onnx'), options,
                                            providers=['CPUExecutionProvider'])
        else:
            self.head = ort.InferenceSession(str(self.model_dir/f'r0_{variant}_head.onnx'), options,
                                            providers=['CPUExecutionProvider'])
            if backbone is None:
                from rknnlite.api import RKNNLite
                self.npu = RKNNLite()
                code = self.npu.load_rknn(str(self.model_dir/f'r0_{variant}_backbone_b1_fp16.rknn'))
                if code != 0:
                    raise RuntimeError(f'R0 load_rknn returned {code}')
                code = self.npu.init_runtime(core_mask=RKNNLite.NPU_CORE_2 if core_mask is None else core_mask)
                if code != 0:
                    raise RuntimeError(f'R0 init_runtime returned {code}')

    def raw(self, pixels, roi, geo):
        if self.backend == 'onnx':
            return self.full.run(['offsets'], dict(pixels=pixels, roi=roi, geo=geo))[0]
        outputs = []
        for begin in range(len(pixels)):
            patch = np.ascontiguousarray(pixels[begin:begin+1])
            if self.backbone is None:
                feature = self.npu.inference(inputs=[patch], data_format=['nchw'])[0]
            else:
                feature = self.backbone(patch)
            outputs.append(self.head.run(['offsets'], dict(feature=np.ascontiguousarray(feature, dtype=np.float32),
                           roi=roi[begin:begin+1], geo=geo[begin:begin+1]))[0])
        return np.concatenate(outputs)

    def refine(self, rgb, detections_640, geometry, budget=32):
        result = np.asarray(detections_640, np.float32).copy()
        if len(result) == 0:
            return result
        selected = select_candidates(result, budget)
        if len(selected):
            pixels, roi, geo = prepare_inputs(rgb, result[selected, :4], geometry)
            offsets = self.raw(pixels, roi, geo)
            if not np.isfinite(offsets).all():
                raise ValueError('Nonfinite R0 offsets')
            result[selected, :4] = decode(result[selected, :4], offsets)
        return result

    def close(self):
        if self.npu is not None:
            self.npu.release()
