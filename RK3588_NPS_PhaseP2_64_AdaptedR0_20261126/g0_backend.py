"""NPS square-640 split G0 inference with FP32 DFL decoding."""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class G0Runner:
    def __init__(self, models_dir, backend='onnx', precision='int8'):
        self.backend = backend
        self.engines = []
        models_dir = Path(models_dir)
        config_path = models_dir/'g0_config.json'
        config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
        self.p2_residual_size = config.get('p2_residual_size', 160)
        if self.p2_residual_size not in (160, 640):
            raise ValueError('P2 fusion requires a 160 or 640 pixel residual')
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
        self.decoder = ort.InferenceSession(str(models_dir/'g0_decoder.onnx'), options, providers=['CPUExecutionProvider'])
        if backend == 'onnx':
            self.front = ort.InferenceSession(str(models_dir/'g0_front.onnx'), options, providers=['CPUExecutionProvider'])
            self.back = ort.InferenceSession(str(models_dir/'g0_back.onnx'), options, providers=['CPUExecutionProvider'])
        elif backend == 'rknn':
            from rknnlite.api import RKNNLite
            for name, core in [('front', RKNNLite.NPU_CORE_0), ('back', RKNNLite.NPU_CORE_0)]:
                engine = RKNNLite()
                graph_precision = {'front': 'int8', 'back': 'fp16'}[name] if precision == 'mixed' else precision
                code = engine.load_rknn(str(models_dir/f'g0_{name}_{graph_precision}.rknn'))
                if code != 0:
                    raise RuntimeError(f'G0 {name} load returned {code}')
                code = engine.init_runtime(core_mask=core)
                if code != 0:
                    raise RuntimeError(f'G0 {name} initialization returned {code}')
                self.engines.append(engine)
            self.front, self.back = self.engines
        else:
            raise ValueError('Unknown G0 backend ' + backend)

    def predict(self, input_nchw_float32):
        value = np.asarray(input_nchw_float32)
        if value.dtype != np.float32 or value.shape != (1, 4, 640, 640):
            raise ValueError('G0 requires float32 [1,4,640,640] RGB plus residual /255')
        return self.finish(self.front_rgb(np.ascontiguousarray(value[:, :3])), value[0, 3])

    def front_rgb(self, rgb_float32_nchw):
        rgb = np.asarray(rgb_float32_nchw)
        if rgb.dtype != np.float32 or rgb.shape != (1, 3, 640, 640):
            raise ValueError('G0 RGB frontend requires float32 [1,3,640,640] /255')
        rgb = np.ascontiguousarray(rgb)
        if self.backend == 'onnx':
            return self.front.run(None, {'image': rgb})
        features = self.front.inference(inputs=[rgb], data_format=['nchw'])
        if features is None:
            raise RuntimeError('G0 RKNN frontend inference failed')
        return features

    def finish(self, features, residual_float32_640):
        residual_640 = np.asarray(residual_float32_640)
        if residual_640.dtype != np.float32 or residual_640.shape != (640, 640):
            raise ValueError('G0 motion backend requires float32 [640,640] residual /255')
        if len(features) == 3:
            # Late-Both fuses the full-resolution motion pyramid at all three RGB scales.
            input_names = ['p2_feature', 'p3_feature', 'p4_feature', 'residual']
            back_inputs = [*features, np.ascontiguousarray(residual_640[None, None])]
            front_predictions = []
        elif len(features) == 5:
            residual, residual_name = residual_640, 'residual'
            if self.p2_residual_size == 160:
                residual = cv2.resize(residual_640, (160, 160), interpolation=cv2.INTER_LINEAR)
                residual_name = 'residual_p2'
            input_names = ['p2_feature', residual_name]
            back_inputs = [features[0], np.ascontiguousarray(residual[None, None])]
            front_predictions = features[1:]
        else:
            raise ValueError(f'Unexpected G0 frontend output count: {len(features)}')
        if self.backend == 'onnx':
            back_predictions = self.back.run(None, dict(zip(input_names, back_inputs)))
        else:
            back_predictions = self.back.inference(inputs=back_inputs, data_format=['nchw'] * len(back_inputs))
            if back_predictions is None:
                raise RuntimeError('G0 RKNN motion backend inference failed')
        raw = [*back_predictions, *front_predictions]
        names = ['reg_p2', 'cls_p2', 'reg_p3', 'cls_p3', 'reg_p4', 'cls_p4']
        return self.decoder.run(None, dict(zip(names, raw)))[0]

    def close(self):
        for engine in self.engines:
            engine.release()
        self.engines.clear()
