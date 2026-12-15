"""Benchmark the DUT P345 graph with the board's existing hardware capture and full LK residual."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
from time import monotonic_ns as now, thread_time_ns

import cv2
import numpy as np

from g0_pair import Output, allocate, array, cap, check, configure, details, dims, query, set_up_kernels
from models import cpu_session
from nps_sample import geo_for
from nps_video import setup_frequencies, setup_motion, settle_motion, video_info
from query import Part
from replay import Board
from source_window import prefix_pts, validate_window

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[2] / 'RK3588_DUT_G0_P345_E08_source'
MODEL = HERE / 'dut_g0_p345_e08_fp16.rknn'
ONNX = PACKAGE / 'dut_g0_p345_e08_fp32.onnx'
VIDEO = PACKAGE / 'video03_demo.mp4'
LEVELS = (3, 4, 5)
OPTIMIZATIONS = ('rgb', 'gate', 'output', 'dfl')


def native_kernels():
    lib = C.CDLL(str(HERE/'dut_kernels.so'))
    pointer = C.c_void_p
    lib.dut_pack_rgb2.argtypes = [pointer, C.c_size_t, pointer, C.c_int, C.c_int, C.c_int, pointer]
    lib.dut_pack_rgb2.restype = None
    lib.pack_with_presence.argtypes = [pointer, pointer, pointer, C.c_size_t, pointer]
    lib.pack_with_presence.restype = None
    lib.dut_candidates.argtypes = [pointer, pointer, *([C.c_int] * 6), C.c_float, pointer]
    lib.dut_candidates.restype = C.c_int
    lib.dut_gather.argtypes = [pointer, pointer, *([C.c_int] * 5), C.c_float, pointer, pointer]
    lib.dut_gather.restype = None
    return lib


def elapsed(begin, end):
    return (end - begin) / 1e6


class Detector:
    def __init__(self, stack, mask, score, split, opts=()):
        self.init_buffers(opts,score)
        g = self.graph = self.open_part(stack,HERE/'rear.rknn' if split else MODEL,mask)
        self.front = self.open_part(stack,HERE/'front.rknn',1) if split else None
        if self.front is not None:
            self.bind_features(stack)
        for part in (g,) if self.front is None else (self.front, g):
            self.bind_host_inputs(stack, part)
        assert set(self.buffers) == {'rgb','residual','active'}
        self.init_outputs(stack, (g,))

    def init_buffers(self, opts, score):
        self.opts = set(opts)
        self.optim = native_kernels() if opts else None
        self.dma_bytes = 0
        self.padding = None
        self.buffers = {}
        self.host_inputs = {}
        self.shared_features = {}
        self.samples = {}
        self.kernel = set_up_kernels()
        self.lut = (np.arange(256, dtype=np.float32) / 255).astype(np.float16)
        self.canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        self.score = score
        self.board_nms = None
        if os.environ.get('DUT_BOARD_NMS') == '1':
            library = C.CDLL(str(HERE/'dut_post.so'))
            self.board_nms = library.dut_nms
            self.board_nms.argtypes = [C.c_void_p, C.c_int, C.c_float, *([C.c_int]*6)]
            self.board_nms.restype = C.c_int

    @staticmethod
    def open_part(stack, path, mask):
        graph = stack.enter_context(closing(Part(path)))
        configure(graph)
        check(graph.lib.rknn_set_core_mask(graph.ctx, mask), f'G0 core mask {mask}')
        return graph

    def bind_host_inputs(self, stack, part):
        layouts = {'rgb': (1, 640, 640, 3), 'residual': (1, 640, 640, 1), 'active': (1, 1, 1, 1)}
        for logical in part.inputs:
            name = logical.name.decode()
            if name not in layouts:
                continue
            a = query(part, logical.index, 8)
            assert a.type == 1 and a.fmt == 1 and dims(a) == layouts[name]
            expected = int(np.prod(layouts[name])) * 2
            assert cap(a) == (16 if name == 'active' else expected)
            if name in self.buffers:
                p = self.buffers[name].contents
                memory = part.lib.rknn_create_mem_from_fd(part.ctx,p.fd,p.virt_addr,cap(a),p.offset)
                if not memory:
                    raise RuntimeError(f'Cannot import {name}')
            else:
                memory = allocate(part, a, cap(a))
                self.dma_bytes += memory.contents.size
                self.buffers[name] = memory
                self.samples[name] = array(memory)[:cap(a)].view(np.float16)
                self.samples[name].fill(0)
            self.host_inputs[part,name] = memory
            stack.callback(part.lib.rknn_destroy_mem, part.ctx, memory)
            a.pass_through = 1
            check(part.lib.rknn_set_io_mem(part.ctx, memory, C.byref(a)), 'bind ' + name)

    def init_outputs(self, stack, graphs):
        self.outputs, self.bound_outputs, self.output_attrs = {}, {}, {}
        g = graphs[0]
        self.desc = (Output * len(g.outputs))()
        shapes = {f'{head}_p{p}': (1, c, 640 >> p, 640 >> p)
                  for p in LEVELS for head, c in [('reg', 64), ('cls', 1)]}
        for graph in graphs:
            for a in graph.outputs:
                name = a.name.decode()
                assert a.fmt == 0 and a.type == 1 and dims(a) == shapes[name]
                native = query(graph, a.index, 9)
                self.output_attrs[name] = dict(logical=details(a), native=details(native))
                v = self.outputs[name] = np.empty(dims(a), np.float16)
                if 'output' in self.opts:
                    self.bind_output(stack, graph, a, native)
                    continue
                self.desc[a.index] = Output(index=a.index, is_prealloc=1, want_float=0,
                                            buf=v.ctypes.data, size=v.nbytes)
        assert set(self.outputs) == set(shapes)
        if 'dfl' in self.opts or self.bound_outputs:
            self.candidates = np.empty((sum((640 >> p)**2 for p in LEVELS), 5), np.float64)

    def bind_output(self, stack, graph, logical, native):
        shape = dims(native)
        _, channels, side, _ = dims(logical)
        if native.fmt != 2 or native.type != 1 or len(shape) != 5 or shape[0] != 1:
            raise ValueError(f'Unexpected native output {details(native)}')
        lanes = shape[-1]
        w = max(shape[3], native.w_stride)
        h = max(shape[2], native.h_stride)
        if (lanes != 8 or shape[1] * lanes < channels or w < side or h < side
                or cap(native) < 2 * shape[1] * w * h * lanes):
            raise ValueError(f'Unsafe native output {details(native)}')
        memory = allocate(graph, native, cap(native))
        self.dma_bytes += memory.contents.size
        stack.callback(graph.lib.rknn_destroy_mem, graph.ctx, memory)
        native.pass_through = 1
        check(graph.lib.rknn_set_io_mem(graph.ctx, memory, C.byref(native)), 'bind native output')
        self.bound_outputs[logical.name.decode()] = memory, shape[1], h, w, lanes, channels, side

    def logical_outputs(self):
        if not self.bound_outputs:
            return self.outputs
        out = {}
        for name, (memory, blocks, h, w, lanes, channels, side) in self.bound_outputs.items():
            data = array(memory)[:2*blocks*h*w*lanes].view(np.float16).reshape(blocks,h,w,lanes)
            out[name] = data.transpose(0,3,1,2).reshape(1,blocks*lanes,h,w)[:,:channels,:side,:side]
        return out

    def share_features(self, stack, front, rear, names):
        sources = {a.name.decode(): a.index for a in front.outputs}
        sinks = {a.name.decode(): a.index for a in rear.inputs}
        for name in names:
            src, dst = query(front, sources[name], 9), query(rear, sinks[name], 8)
            a, b = dims(src), dims(dst)
            # Borrow the valid prefix of the producer's native NC1HWC2 allocation.
            if (src.type != 1 or dst.type != 1 or src.fmt != 2 or dst.fmt != 2 or
                len(a) != 5 or len(b) != 5 or a[0] != 1 or b[0] != 1 or a[1] < b[1] or
                a[2:] != b[2:] or (src.w_stride or a[3]) != (dst.w_stride or b[3]) or
                (src.h_stride or a[2]) != (dst.h_stride or b[2]) or cap(src) < cap(dst)):
                raise ValueError(f'{name} native feature layout mismatch: {a} / {b}')
            producer = allocate(front, src, cap(src))
            self.dma_bytes += producer.contents.size
            stack.callback(front.lib.rknn_destroy_mem, front.ctx, producer)
            src.pass_through = 1
            check(front.lib.rknn_set_io_mem(front.ctx, producer, C.byref(src)), 'bind producer ' + name)
            p = producer.contents
            consumer = rear.lib.rknn_create_mem_from_fd(rear.ctx, p.fd, p.virt_addr, cap(dst), p.offset)
            if not consumer:
                raise RuntimeError('import feature DMA-BUF ' + name)
            stack.callback(rear.lib.rknn_destroy_mem, rear.ctx, consumer)
            dst.pass_through = 1
            check(rear.lib.rknn_set_io_mem(rear.ctx, consumer, C.byref(dst)), 'bind consumer ' + name)
            self.shared_features[name] = (front,rear,producer,consumer,details(src),details(dst),cap(dst))

    def feature_audit(self):
        shared = {}
        for name,(front,rear,producer,consumer,src,dst,valid) in self.shared_features.items():
            p,c = producer.contents,consumer.contents
            a,b = os.fstat(p.fd),os.fstat(c.fd)
            if (a.st_dev,a.st_ino,p.offset) != (b.st_dev,b.st_ino,c.offset):
                raise ValueError(f'{name} does not share the same DMA-BUF and offset')
            check(front.lib.rknn_mem_sync(front.ctx,producer,2),'inspect producer feature')
            check(rear.lib.rknn_mem_sync(rear.ctx,consumer,2),'inspect consumer feature')
            source = array(producer)[:valid].tobytes()
            target = array(consumer)[:valid].tobytes()
            if source != target:
                raise ValueError(f'{name} shared bytes differ')
            shared[name] = dict(same_dma_object=True, valid_bytes=valid, source_attr=src,
                                sink_attr=dst, sha256=hashlib.sha256(source).hexdigest())
        return shared

    def bind_features(self, stack):
        self.share_features(stack,self.front,self.graph,[f'rgb_p{p}' for p in LEVELS])

    def pack(self, name, pixels):
        self.kernel.pack_residual_half(pixels.ctypes.data, self.samples[name].ctypes.data,
                                       self.lut.ctypes.data, pixels.size)

    def prepare_rgb(self, rgb, geo):
        x, y = geo['left'], geo['top']
        w, h = geo['resized_width'], geo['resized_height']
        if ('rgb' in self.opts and rgb.shape[:2] == (2*h, 2*w) and w >= 8
                and rgb.dtype == np.uint8 and rgb.strides[1:] == (3, 1)):
            pixels = self.samples['rgb'].reshape(640,640,3)
            if self.padding != (w,h,x,y):
                pixels.fill(self.lut[114])
                self.padding = (w,h,x,y)
            region = pixels[y:y+h,x:x+w]
            self.optim.dut_pack_rgb2(rgb.ctypes.data, rgb.strides[0], region.ctypes.data,
                                    640*3, w, h, self.lut.ctypes.data)
            return
        if self.padding != (w,h,x,y):
            self.canvas.fill(114)
            self.padding = (w,h,x,y)
        cv2.resize(rgb, (w, h), dst=self.canvas[y:y+h, x:x+w], interpolation=cv2.INTER_LINEAR)
        self.pack('rgb', self.canvas)

    def prepare_residual(self, plane):
        if 'gate' in self.opts:
            self.optim.pack_with_presence(plane.ctypes.data, self.samples['residual'].ctypes.data,
                                          self.lut.ctypes.data, plane.size, self.samples['active'].ctypes.data)
            return bool(self.samples['active'][0])
        self.pack('residual', plane)
        active = bool(np.any(plane))
        self.samples['active'][0] = active
        return active

    def prefix(self):
        if self.front is None:
            return 0., 0.
        front = self.front
        a = now()
        check(front.lib.rknn_mem_sync(front.ctx, self.buffers['rgb'], 1), 'sync front RGB')
        b = now()
        check(front.lib.rknn_run(front.ctx, None), 'run RGB front')
        c = now()
        return elapsed(a, b), elapsed(b, c), b, c

    def execute(self, front=None):
        front_sync, front_npu, *front_span = self.prefix() if front is None else front
        a = now()
        g = self.graph
        for name, memory in self.buffers.items():
            if self.front is not None and name == 'rgb':
                continue
            check(g.lib.rknn_mem_sync(g.ctx, memory, 1), 'sync ' + name)
        b = now()
        check(g.lib.rknn_run(g.ctx, None), 'run G0')
        c = now()
        if self.bound_outputs:
            for memory, *_ in self.bound_outputs.values():
                check(g.lib.rknn_mem_sync(g.ctx, memory, 2), 'sync native output to CPU')
        else:
            check(g.lib.rknn_outputs_get(g.ctx, len(self.desc), self.desc, None), 'read G0 heads')
            check(g.lib.rknn_outputs_release(g.ctx, len(self.desc), self.desc), 'release G0 heads')
        d = now()
        return dict(input_sync_ms=front_sync+elapsed(a, b), npu_ms=front_npu+elapsed(b, c),
                    front_npu_ms=front_npu, rear_npu_ms=elapsed(b, c), output_read_ms=elapsed(c, d),
                    g0_submit_to_heads_ms=front_sync+front_npu+elapsed(a, d),
                    front_run_ns=front_span, rear_run_ns=[b,c])

    def decode(self, geo):
        if 'dfl' in self.opts:
            return self.decode_native(geo)
        scores, boxes = [], []
        outputs = self.outputs
        if self.bound_outputs:
            for p in LEVELS:
                reg, cls = f'reg_p{p}', f'cls_p{p}'
                rm, _, rh, rw, lanes, _, _ = self.bound_outputs[reg]
                cm, _, _, cw, _, _, _ = self.bound_outputs[cls]
                self.optim.dut_gather(rm.contents.virt_addr, cm.contents.virt_addr, 640 >> p,
                                      rw, rh, cw, lanes, float(np.float16(self.score)),
                                      outputs[reg].ctypes.data, outputs[cls].ctypes.data)
        for p in LEVELS:
            cls = outputs[f'cls_p{p}'].ravel()
            assert np.isfinite(cls).all() and cls.min() >= 0 and cls.max() <= 1
            ids = np.flatnonzero(cls > self.score)
            if not ids.size:
                continue
            reg = outputs[f'reg_p{p}'].reshape(4, 16, -1)[:, :, ids].astype(np.float32)
            weights = np.exp(reg - reg.max(axis=1, keepdims=True))
            distance = (weights * np.arange(16, dtype=np.float32)[None, :, None]).sum(axis=1) / weights.sum(axis=1)
            side = 640 >> p
            x, y = (ids % side + .5), (ids // side + .5)
            boxes.extend((np.column_stack((x-distance[0], y-distance[1],
                                            distance[0]+distance[2], distance[1]+distance[3])) * (1 << p)).tolist())
            scores.extend(cls[ids].astype(np.float32).tolist())
        return self.nms(boxes, scores, geo)

    def decode_native(self, geo):
        count = 0
        for p in LEVELS:
            reg, cls = f'reg_p{p}', f'cls_p{p}'
            side = 640 >> p
            if self.bound_outputs:
                rm, _, rh, rw, lanes, _, _ = self.bound_outputs[reg]
                cm, _, _, cw, _, _, _ = self.bound_outputs[cls]
                rp, cp = rm.contents.virt_addr, cm.contents.virt_addr
            else:
                rp, cp = self.outputs[reg].ctypes.data, self.outputs[cls].ctypes.data
                rw = rh = cw = lanes = 0
            n = self.optim.dut_candidates(rp, cp, side, 1 << p, rw, rh, cw, lanes,
                                          float(np.float16(self.score)), self.candidates[count:].ctypes.data)
            if n < 0:
                raise ValueError('Invalid DUT classification probability')
            count += n
        if self.board_nms is not None:
            kept = self.board_nms(self.candidates.ctypes.data,count,self.score,geo['left'],geo['top'],
                                  geo['resized_width'],geo['resized_height'],geo['native_width'],geo['native_height'])
            if kept < 0:
                raise RuntimeError('OpenCV NMS failed')
            return self.candidates[:kept].tolist()
        return self.nms(self.candidates[:count,:4].tolist(), self.candidates[:count,4].tolist(), geo)

    def nms(self, boxes, scores, geo):
        if not scores:
            return []
        selected = np.asarray(cv2.dnn.NMSBoxes(boxes, scores, self.score, .7)).ravel()[:300]
        out = []
        for index in selected:
            x, y, w, h = boxes[index]
            xyxy = np.array([x, y, x+w, y+h])
            xyxy[::2] = ((xyxy[::2]-geo['left']) / geo['scale_x']).clip(0, geo['native_width'])
            xyxy[1::2] = ((xyxy[1::2]-geo['top']) / geo['scale_y']).clip(0, geo['native_height'])
            if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
                out.append([*xyxy.tolist(), scores[index]])
        return out

    def verify(self, ort, rgb, geo, plane, active):
        # Compare to the original FP32 ONNX inputs outside the timed path.
        x,y,w,h = (geo[k] for k in ('left','top','resized_width','resized_height'))
        canvas = np.full((640,640,3),114,np.uint8)
        cv2.resize(rgb,(w,h),dst=canvas[y:y+h,x:x+w],interpolation=cv2.INTER_LINEAR)
        rgb = canvas.transpose(2,0,1)[None].astype(np.float32)/255
        feed = dict(rgb=rgb, residual=plane[None, None].astype(np.float32) / 255,
                    active=np.full((1, 1, 1, 1), active, np.float32))
        heads = ort.run(list(self.outputs), feed)
        result = {}
        for (name, actual), expected in zip(self.logical_outputs().items(), heads):
            delta = np.abs(actual.astype(np.float32) - expected)
            assert np.isfinite(delta).all()
            result[name] = dict(mean_abs=float(delta.mean()), max_abs=float(delta.max()))
        return result


def start_detection(g, rgb, pulled):
    cpu = thread_time_ns()
    started = now()
    geo = geo_for(rgb)
    g.prepare_rgb(rgb, geo)
    rgb_ready = now()
    front = g.prefix()
    prefix_done = now()
    return geo, started, rgb_ready, front, prefix_done, elapsed(cpu, thread_time_ns())


def finish_detection(g, rgb, stamps, pulled, ready, prep, ort, fingerprints):
    cpu = thread_time_ns()
    rear_started = now()
    early = getattr(g,'early_encode',False)
    if early:
        affine, plane, lk_start, lk_end = ready.result()
        residual_ready = now()
        active = g.prepare_residual(plane)
        packed = now()
        encoding = g.encode()
    geo, started, rgb_ready, front, prefix_done, front_cpu = prep.result()
    affine, plane, lk_start, lk_end = ready.result()
    joined = now()
    if not early:
        residual_ready = joined
        active = g.prepare_residual(plane)
        packed = now()
    infer = g.execute(front, encoding=encoding) if early else g.execute(front)
    heads_ready = now()
    boxes = g.decode(geo)
    coarse = now()
    pts, ingress, decoded, _ = stamps
    row = dict(pts=pts, ingress=ingress, decoded=decoded, pulled=pulled, coarse=coarse,
               lk_start=lk_start, lk_end=lk_end, gray_ready=ready.gray_ready,
               decode_mpp_ms=elapsed(ingress, decoded), queue_to_pull_ms=elapsed(decoded, stamps[3]),
               rga_ms=elapsed(stamps[3], pulled), detector_queue_ms=elapsed(pulled, started),
               rgb_prepare_ms=elapsed(started, rgb_ready),
               rear_queue_ms=elapsed(prefix_done, max(prefix_done, rear_started)),
               join_wait_ms=elapsed(max(prefix_done, rear_started), joined),
               wait_residual_ms=elapsed(max(prefix_done, rear_started), max(prefix_done, rear_started, lk_end)),
               residual_pack_ms=elapsed(residual_ready, packed), dfl_nms_ms=elapsed(heads_ready, coarse),
               mpp_to_coarse_ms=elapsed(ingress, coarse), mpp_out_to_coarse_ms=elapsed(decoded, coarse),
               front_cpu_ms=front_cpu, rear_cpu_ms=elapsed(cpu, thread_time_ns()), active=active, boxes=boxes, **infer)
    if fingerprints:
        digest = lambda a: hashlib.sha256(a.tobytes()).hexdigest()
        row['sha256'] = dict(rgb=digest(g.samples['rgb']), affine=digest(affine), residual=digest(plane),
                             **{name:digest(a) for name,a in g.logical_outputs().items()})
        if fingerprints=='features':
            row['shared_features']=g.feature_audit()
    if ort is not None:
        row['onnx_delta'] = g.verify(ort, rgb, geo, plane, active)
    return row


def detect(g, rgb, stamps, pulled, ready, ort, fingerprints):
    prep = Future()
    prep.set_result(start_detection(g, rgb, pulled))
    return finish_detection(g, rgb, stamps, pulled, ready, prep, ort, fingerprints)


def run_motion(motion, rgb, ready, traces):
    cpu = thread_time_ns()
    motion.step(rgb, ready, traces)
    return elapsed(cpu, thread_time_ns())


def replay(graphs, video, count, phase, motion_type, verify, fingerprints, cross, warm_shape=None):
    rows, pending = [], deque()
    traces_meta = []
    pts = prefix_pts(video, count)
    ort = cpu_session(ONNX, 2) if verify else None
    def finish():
        task, motion_task, traces = pending.popleft()
        row = task.result()
        settle_motion(motion_task, traces, row)
        row['motion_thread_cpu_ms'] = motion_task.result()
        rows.append(row)
    with ExitStack() as stack:
        board = stack.enter_context(closing(Board(cv_threads=2, overlap_corners=True, lk_input='rgb')))
        motion = stack.enter_context(closing(motion_type))
        worker = stack.enter_context(ThreadPoolExecutor(1))
        detector = stack.enter_context(ThreadPoolExecutor(1))
        rear = stack.enter_context(ThreadPoolExecutor(1)) if cross else None
        warm_ms = 0.0
        if warm_shape:
            if not cross:
                raise ValueError('Worker warm-up requires --cross')
            start = now()
            dummy = np.zeros((*warm_shape,3),np.uint8)
            plane = np.zeros((640,640),np.uint8)
            plane[320,320] = 1

            def warm_rear(g, prep):
                geo,_,_,front,_,_ = prep.result()
                g.prepare_residual(plane)
                g.execute(front)
                g.decode(geo)

            # Use the actual stage workers and slot contexts. The ordered
            # motion instance remains untouched before the first source frame.
            warm_jobs = []
            for _ in range(2):
                for g in graphs:
                    prep = detector.submit(start_detection,g,dummy,now())
                    warm_jobs.append(rear.submit(warm_rear,g,prep))
                for job in warm_jobs:
                    job.result()
                warm_jobs.clear()
            warm_ms = elapsed(start,now())
        board.call('mot_start_window', board.capture, bytes(video), count, int(phase == 'live'))
        previous = None
        for i in range(count):
            wait_started = now()
            if len(pending) == len(graphs):
                finish()
            slot_wait = elapsed(wait_started, now())
            slot = i % len(graphs)
            try:
                rgb, stamps = board.pull(slot)
            except RuntimeError as error:
                if phase == 'live' and 'MPP stream ended before requested prefix' in str(error):
                    break
                raise
            pulled = now()
            ready, traces = Future(), []
            job = worker.submit(run_motion, motion, rgb, ready, traces)
            active_ort = ort if i in (0, 1, 10) else None
            g = graphs[slot]
            if cross:
                prep = detector.submit(start_detection, g, rgb, pulled)
                task = rear.submit(finish_detection, g, rgb, stamps, pulled, ready, prep, active_ort, fingerprints)
            else:
                task = detector.submit(detect, g, rgb, stamps, pulled, ready, active_ort, fingerprints)
            traces_meta.append((previous, slot, slot_wait))
            previous = int(stamps[0])
            pending.append((task, job, traces))
            if abs(stamps[0] - pts[-1]) <= 2000:
                break
        while pending:
            finish()
        source = np.empty((count, 4), np.int64)
        board.call('mot_window_times', board.capture, count, source.ctypes.data)
        validate_window(rows, source, pts, phase == 'fixed')
    for row,(previous,slot,wait) in zip(rows,traces_meta):
        row.update(previous_pts=previous, slot=slot, slot_wait_ms=wait)
    return rows, source.tolist(), warm_ms


def summarize(values):
    a = np.asarray(values)
    return dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)),
                p99=float(np.percentile(a, 99)), max=float(a.max()))


def run(args):
    from motion_pair import FullMotion
    os.environ['NPS_OPENCV_THREADS'] = '2'
    video = args.video.resolve()
    info = video_info(video)
    setup_motion(info['codec_name'])
    with ExitStack() as stack:
        if (args.cross or args.partition) and not args.split:
            raise ValueError('--cross and --partition require --split')
        if args.early_encode and not (args.partition and args.cross):
            raise ValueError('--early-encode requires --partition and --cross')
        if args.partition:
            from partition_runtime import PartitionedDetector
            head_worker = stack.enter_context(ThreadPoolExecutor(1))
            make = lambda: PartitionedDetector(stack,args.score,args.optimize,args.partition,head_worker,args.early_encode)
        else:
            make = lambda: Detector(stack,args.mask,args.score,args.split,args.optimize)
        g = make()
        graphs = ([g] + [make() for _ in range(args.depth-1)] if args.cross else [g] * args.depth)
        for other in graphs[1:] if args.cross else []:
            other.execute()
        for _ in range(8):
            g.execute()
        before = setup_frequencies()
        warm_shape = (info['height'],info['width']) if args.warm_workers else None
        rows, source, warm_ms = replay(graphs, video, args.frames, args.phase, FullMotion(True, True),
                                      args.verify,'features' if args.feature_audit else args.fingerprints,
                                      args.cross,warm_shape)
        for _ in range(10):
            g.execute()
        isolated = [g.execute() for _ in range(args.samples)]
        after = setup_frequencies()
    result = dict(scope='MPP ingress to DUT G0 coarse detections', mask=[1,args.mask] if args.split else args.mask, precision='fp16',
                  phase=args.phase, video=str(video), score=args.score, frames_in=args.frames,
                  frames_out=len(rows), frequency_hz=[before, after], frames=rows, isolated_iterations=isolated)
    result.update(optimizations=args.optimize, cross=args.cross, depth=args.depth,
                  dma_bound_bytes=g.dma_bytes * (args.depth if args.cross else 1),
                  output_attrs=g.output_attrs, source_times=source,
                  partition=str(args.partition) if args.partition else None, early_encode=args.early_encode,
                  worker_warmup_ms=warm_ms)
    result['isolated'] = {name: summarize([r[name] for r in isolated]) for name in isolated[0]}
    result['replay'] = {name: summarize([r[name] for r in rows]) for name in rows[0] if name.endswith('_ms')}
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print('frames', len(rows), 'frequency', result['frequency_hz'], 'isolated NPU', result['isolated']['npu_ms'],
          'MPP to coarse', result['replay']['mpp_to_coarse_ms'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--video', type=Path, default=VIDEO)
    cli.add_argument('--phase', default='live', choices=('live', 'fixed'))
    cli.add_argument('--mask', type=int, default=1)
    cli.add_argument('--split', action='store_true')
    cli.add_argument('--frames', type=int, default=100)
    cli.add_argument('--samples', type=int, default=120)
    cli.add_argument('--score', type=float, default=.25)
    cli.add_argument('--verify', action='store_true')
    cli.add_argument('--fingerprints', action='store_true', help='Hash inputs and all six logical heads outside frame timing')
    cli.add_argument('--feature-audit', action='store_true', help='Also inspect shared FD identity and both FP16 views in fixed replay')
    cli.add_argument('--optimize', nargs='+', default=[], choices=OPTIMIZATIONS)
    cli.add_argument('--cross', action='store_true', help='Independent G0 contexts and stages across in-flight slots')
    cli.add_argument('--depth', type=int, choices=(2,3), default=2)
    cli.add_argument('--partition', type=Path, help='FP16 encoder and two branch models')
    cli.add_argument('--early-encode', action='store_true')
    cli.add_argument('--warm-workers', action='store_true', help='Warm both stage workers and all slot contexts before MPP starts')
    run(cli.parse_args())
