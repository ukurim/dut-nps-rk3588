import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import monotonic_ns

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WEIGHTS = ROOT / 'RK3588_640_G0_INT8_R0_weights_20261125'
LIB = str(ROOT / 'board/vendor_runtime/librknnrt.so')
sys.path.insert(0, str(ROOT / 'r0_gn_bn_probe/roi_split/input_probe'))
from native_input import InputBackbone, NATIVE_INPUT, NHWC, SYNC_TO_DEVICE, TensorMemory
from bench_split import CONTEXT, IOCount, Input, Output, TensorAttr, check, cpu_session

class Graph:
    def __init__(self, name, raw_heads):
        path = WEIGHTS / 'g0' / (name + '.rknn')
        self.lib = C.CDLL(LIB)
        self.ctx = CONTEXT()
        self.pass_through = False
        check(self.lib.rknn_init(C.byref(self.ctx), bytes(path), 0, 0, None), 'open '+name)
        check(self.lib.rknn_set_core_mask(self.ctx, 1), 'G0 mask 1')
        n = IOCount()
        check(self.lib.rknn_query(self.ctx, 0, C.byref(n), C.sizeof(n)), 'G0 I/O counts')
        def attrs(cmd, count):
            result = {}
            for i in range(count):
                a = TensorAttr(index=i)
                check(self.lib.rknn_query(self.ctx, cmd, C.byref(a), C.sizeof(a)), 'G0 tensor attribute')
                assert a.type == 2 and a.scale > 0
                result[a.name.decode()] = a
            return result
        self.inputs = attrs(1, n.n_input)
        self.outputs = attrs(2, n.n_output)
        self.arrays = {}
        self.desc = (Output * n.n_output)()
        for name, a in self.outputs.items():
            # Preserve the P2 bridge in INT8. The supplied ONNX decoder consumes float heads.
            out = np.empty(tuple(a.dims[:a.n_dims]), np.int8 if raw_heads or name=='p2_feature' else np.float32)
            self.arrays[name] = out
            self.desc[a.index] = Output(want_float=int(out.dtype==np.float32), is_prealloc=1,
                                        index=a.index,buf=out.ctypes.data,size=out.nbytes)

    def run(self, feed):
        desc = (Input * len(self.inputs))()
        assert feed.keys() == self.inputs.keys()
        for name, a in self.inputs.items():
            x = feed[name]
            assert x.flags.c_contiguous and x.dtype==np.int8 and tuple(x.shape)==tuple(a.dims[:a.n_dims])
            desc[a.index] = Input(index=a.index,buf=x.ctypes.data,size=x.nbytes,type=2,fmt=a.fmt,pass_through=self.pass_through)
        check(self.lib.rknn_inputs_set(self.ctx,len(desc),desc), 'submit G0 input')
        return self.infer()

    def native_rgb_layout(self):
        logical = self.inputs['image']
        native = TensorAttr(index=logical.index)
        check(self.lib.rknn_query(self.ctx, NATIVE_INPUT, C.byref(native), C.sizeof(native)), 'query G0 RGB layout')
        shape = (1,640,640,3)
        if (tuple(native.dims[:native.n_dims]) != shape or native.fmt != NHWC or native.type != 2
                or native.w_stride not in (0,640) or native.h_stride not in (0,640)
                or native.size_with_stride != np.prod(shape) or native.zp != logical.zp
                or native.scale != logical.scale):
            raise ValueError('G0 native RGB requires contiguous native INT8 NHWC with matching quantization')
        return native

    def infer(self):
        check(self.lib.rknn_run(self.ctx,None), 'run G0')
        check(self.lib.rknn_outputs_get(self.ctx,len(self.desc),self.desc,None), 'get G0 outputs')
        check(self.lib.rknn_outputs_release(self.ctx,len(self.desc),self.desc), 'release G0 outputs')
        return self.arrays

    def close(self):
        check(self.lib.rknn_destroy(self.ctx), 'close G0')

class DmaRgbGraph(Graph):
    """Bind the single RGB input once. Output retrieval stays identical to Graph."""
    def __init__(self, raw_heads):
        super().__init__('late_front', raw_heads)
        self.memory = None
        try:
            native = self.native_rgb_layout()
            pointer = C.POINTER(TensorMemory)
            self.lib.rknn_create_mem.argtypes = [CONTEXT, C.c_uint32]
            self.lib.rknn_create_mem.restype = pointer
            self.lib.rknn_destroy_mem.argtypes = [CONTEXT, pointer]
            self.lib.rknn_set_io_mem.argtypes = [CONTEXT, pointer, C.POINTER(TensorAttr)]
            self.lib.rknn_mem_sync.argtypes = [CONTEXT, pointer, C.c_int]
            self.memory = self.lib.rknn_create_mem(self.ctx, native.size_with_stride)
            if not self.memory or not self.memory.contents.virt_addr or self.memory.contents.size < native.size_with_stride:
                raise RuntimeError('G0 RGB DMA allocation failed')
            native.pass_through = 1
            check(self.lib.rknn_set_io_mem(self.ctx, self.memory, C.byref(native)), 'bind G0 RGB DMA')
            address = C.cast(self.memory.contents.virt_addr, C.POINTER(C.c_int8))
            self.image = np.ctypeslib.as_array(address, shape=tuple(native.dims[:native.n_dims]))
        except BaseException:
            self.close()
            raise

    def run(self, feed):
        if feed['image'] is not self.image:
            raise ValueError('G0 RGB input must be prepared in the bound DMA buffer')
        check(self.lib.rknn_mem_sync(self.ctx, self.memory, SYNC_TO_DEVICE), 'sync G0 RGB DMA')
        return self.infer()

    def close(self):
        try:
            if self.memory:
                self.image = None
                check(self.lib.rknn_destroy_mem(self.ctx, self.memory), 'release G0 RGB DMA')
                self.memory = None
        finally:
            super().close()

class G0:
    def __init__(self, decoder_mode='onnx', rgb_input='api'):
        if rgb_input not in ('api','dma','passthrough'):
            raise ValueError(f'Unknown G0 RGB input mode: {rgb_input}')
        self.rgb_input = rgb_input
        self.decoder_mode = decoder_mode
        raw_heads = decoder_mode!='onnx'
        self.front = DmaRgbGraph(raw_heads) if rgb_input=='dma' else Graph('late_front',raw_heads)
        if rgb_input=='passthrough':
            self.front.native_rgb_layout()
            self.front.pass_through = True
        self.back = Graph('late_back',decoder_mode!='onnx')
        self.levels = []
        self.attrs = {**self.front.outputs, **self.back.outputs}
        self.scratch = np.empty((1,5,33600),np.float32)
        for level in (2,3,4):
            reg,cls = (self.attrs[f'{key}_p{level}'] for key in ('reg','cls'))
            logits = (np.arange(-128,128)-cls.zp)*cls.scale
            sigmoid = (1/(1+np.exp(-logits))).astype(np.float32)
            exponential = np.exp(-np.arange(256)*reg.scale).astype(np.float32)
            self.levels.append((level,sigmoid,exponential))
        self.decoder = cpu_session(WEIGHTS/'g0/decoder.onnx',4)
        src = self.front.outputs['p2_feature']
        dst = self.back.inputs['p2_feature']
        values = np.arange(-128,128)
        assert np.array_equal(values,np.clip(np.rint((values-src.zp)*src.scale/dst.scale)+dst.zp,-128,127))
        image = self.front.inputs['image']
        assert image.zp == -128 and abs(image.scale-1/255)<1e-8
        a = self.back.inputs['residual_p2']
        self.lut = np.clip(np.rint(np.arange(256)/255/a.scale)+a.zp,-128,127).astype(np.int8)
        self.canvas = np.empty((1,640,640,3),np.uint8)
        self.input_pixels = self.front.image if rgb_input=='dma' else self.canvas.view(np.int8)
        self._padding_geometry = None

    def prepare_rgb(self, rgb, direct=False):
        h,w = rgb.shape[:2]
        scale = 640 / max(w,h)
        rw,rh = [min(640,int(np.ceil(v*scale))) for v in (w,h)]
        x,y = (640-rw)//2,(640-rh)//2
        if direct:
            geometry = (rw,rh)
            pixels = self.input_pixels.view(np.uint8)
            if self._padding_geometry != geometry:
                pixels.fill(242)
                self._padding_geometry = geometry
            roi = self.canvas[0,y:y+rh,x:x+rw]
            cv2.resize(rgb,(rw,rh),dst=roi)
            np.bitwise_xor(roi,128,out=pixels[0,y:y+rh,x:x+rw])
            return
        self._padding_geometry = None
        self.canvas.fill(114)
        self.canvas[0,y:y+rh,x:x+rw] = cv2.resize(rgb,(rw,rh))
        np.bitwise_xor(self.canvas,128,out=self.input_pixels.view(np.uint8))

    def prefix(self, rgb):
        self.prepare_rgb(rgb)
        return self.front.run({'image':self.input_pixels})

    def suffix(self, front, residual):
        feature = np.ascontiguousarray(front['p2_feature'].transpose(0,2,3,1))
        back = self.back.run(dict(p2_feature=feature,residual_p2=self.lut[residual].reshape(1,160,160,1)))
        return {**back,**{k:v for k,v in front.items() if k!='p2_feature'}}

    def close(self):
        self.input_pixels = None
        self.back.close()
        self.front.close()

class RefinerBatch:
    def __init__(self, mask, head_threads, batch, backend='python', crop_kernel='original'):
        if head_threads not in (1, 2):
            raise ValueError("R0 head_threads must be 1 or 2")
        self.head_threads = head_threads
        self.mask = mask
        if backend not in ('python','cpp'):
            raise ValueError('Unknown R0 batch backend')
        self.backend = backend
        if crop_kernel not in ('original','neon'):
            raise ValueError('Unknown R0 crop kernel')
        self.crop_kernel = crop_kernel
        self.native_batch = None
        folder = WEIGHTS/'r0_bn_npu' if batch == 5 else HERE/f'batch{batch}'
        crop_path = HERE/'crop_ab'/f'fast_b{batch}.so' if crop_kernel=='neon' else None
        self.backbone = InputBackbone(folder/f'backbone_b{batch}_fp16.rknn',LIB,mask,'direct',crop_path)
        try:
            if self.backbone.batch != batch:
                raise ValueError('Unexpected R0 batch capacity')
            if backend=='cpp':
                from native_r0.adapter import NativeBatch, load_library
                self.native_batch = NativeBatch(load_library(),self)
            else:
                self.head = cpu_session(folder/f'cpu_head_b{batch}.onnx',head_threads)
        except BaseException:
            self.backbone.close()
            raise
        self.roi = np.empty((batch,4),np.float32)
        self.geo = np.empty_like(self.roi)

    def offsets(self, roi, geo):
        if self.native_batch is not None:
            return self.native_batch.offsets(roi,geo)
        return self.head.run(None,dict(features=self.backbone.feature,roi=roi,geo=geo))[0]

    def verify(self,pixels,roi,geo):
        self.backbone.run_pixels(pixels)
        return self.offsets(roi,geo)

    def chunk(self,rgb,boxes):
        if self.native_batch is not None:
            return self.native_batch.chunk(self.mask,rgb,boxes)
        start = monotonic_ns()
        n = len(boxes)
        self.backbone.run_crops(rgb,boxes,self.roi,self.geo)
        if n < self.backbone.batch:
            self.roi[n:] = self.roi[n-1]
            self.geo[n:] = self.geo[n-1]
        offsets = self.offsets(self.roi,self.geo)[:n]
        fine = self.decode_offsets(boxes,rgb.shape[:2],offsets)
        return fine,dict(mask=self.mask,valid=n,capacity=self.backbone.batch,start=start,end=monotonic_ns(),npu=self.backbone.last_run_span)

    @staticmethod
    def decode_offsets(boxes,shape,offsets):
        width = np.maximum(boxes[:,2:] - boxes[:,:2],1e-4)
        d = np.tanh(offsets)
        shift = width*d[:,:2]
        expand = width*np.expm1(d[:,2:]*np.float32(np.log(3)))/2
        fine = np.column_stack((boxes[:,:2]+shift-expand,boxes[:,2:]+shift+expand))
        h,w = shape
        fine = np.clip(fine,0,[w,h,w,h])
        assert np.isfinite(fine).all()
        return fine

    def close(self):
        if self.native_batch is not None:
            self.native_batch.close()
        self.backbone.close()


class Refiner(RefinerBatch):
    def __init__(self, mask, head_threads=2, small_batch=False, three_batch=False, backend='python', crop_kernel='original'):
        super().__init__(mask,head_threads,5,backend,crop_kernel)
        self.small = None
        try:
            self.small = RefinerBatch(mask,head_threads,2,backend,crop_kernel) if small_batch or three_batch else None
            self.three = RefinerBatch(mask,head_threads,3,backend,crop_kernel) if three_batch else None
        except BaseException:
            if self.small is not None:
                self.small.close()
            super().close()
            raise
        self.pool = ThreadPoolExecutor(1)

    def submit_chunk(self,rgb,boxes,multi_batch_lane):
        return self.pool.submit(self.chunk,rgb,boxes)

    def chunk(self,rgb,boxes):
        if self.small is not None and len(boxes) <= 2:
            return self.small.chunk(rgb,boxes)
        if self.three is not None and len(boxes) == 3:
            return self.three.chunk(rgb,boxes)
        return super().chunk(rgb,boxes)

    def close(self):
        self.pool.shutdown()
        if self.three is not None:
            self.three.close()
        if self.small is not None:
            self.small.close()
        super().close()

def check_small(refiners, batch=2):
    with np.load(WEIGHTS/'reference/inputs_80.npz') as data:
        feed = [data[k] for k in ('pixels','roi','geo')]
    values = []
    for r in refiners:
        baseline = np.concatenate([r.verify(*(x[i:i+5] for x in feed)) for i in range(0,80,5)])
        model = r.small if batch == 2 else r.three
        outputs = []
        for i in range(0,len(baseline),batch):
            indices = np.minimum(np.arange(i,i+batch),len(baseline)-1)
            outputs.append(model.verify(*(x[indices] for x in feed)))
        actual = np.concatenate(outputs)[:len(baseline)]
        values.append((baseline,actual))
    np.testing.assert_array_equal(values[0][1],values[1][1])
    error = float(np.max(np.abs(values[0][1]-values[0][0])))
    assert error < .005,error
    return error


def verify_pair(refiners):
    with np.load(WEIGHTS/'reference/inputs_80.npz') as data, np.load(WEIGHTS/'reference/bn_offsets_80.npz') as truth:
        output = [[],[]]
        for i in range(0,80,5):
            jobs = [r.pool.submit(r.verify,*(data[k][i:i+5] for k in ('pixels','roi','geo'))) for r in refiners]
            for rows,job in zip(output,jobs):
                rows.append(job.result())
        a,b = map(np.concatenate,output)
        errors = [float(np.max(np.abs(x-truth['simulator']))) for x in (a,b)]
        assert np.array_equal(a,b) and max(errors)<=.005,errors
        result = dict(cases=80,simulator_max_abs=errors,inter_core_max_abs=float(np.max(np.abs(a-b))))
        if any(r.small is not None for r in refiners):
            result['b2_vs_b5_max_abs'] = check_small(refiners)
        if any(r.three is not None for r in refiners):
            result['b3_vs_b5_max_abs'] = check_small(refiners,3)
        return result
