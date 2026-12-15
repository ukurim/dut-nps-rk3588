"""DUT front INT8 / FP16 control. Keep the FP16 encoder, heads and live schedule."""
from argparse import ArgumentParser, Namespace
from contextlib import ExitStack
import ctypes as C
from functools import partial
import json
import os
from pathlib import Path
from threading import get_native_id
from unittest.mock import patch

import cv2
import numpy as np

import replay_dut as dut
import partition_runtime
from partition_runtime import PartitionedDetector

HERE=Path(__file__).resolve().parent
INT8=HERE/'front_int8.rknn'
CHANNELS={'rgb_p3':64,'rgb_p4':128,'rgb_p5':256}


class Int8Front(PartitionedDetector):
    def __init__(self,*args,**kwargs):
        self.rgb_bridge=[]
        self.rgb_attrs={}
        self.front_attrs={}
        self.resize = C.CDLL(str(dut.HERE.parent/'rgb_input_fusion_640'/'pack.so')).pack_integer_rgb
        self.resize.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int]
        self.resize.restype=None
        super().__init__(*args,**kwargs)
        INT8_SLOTS.append(self)

    @staticmethod
    def open_part(stack,path,mask):
        if path == dut.HERE/'front.rknn':
            path=INT8
        return PartitionedDetector.open_part(stack,path,mask)

    def bind(self,stack,graph,attr,label):
        memory=dut.allocate(graph,attr,dut.cap(attr))
        self.dma_bytes+=memory.contents.size
        stack.callback(graph.lib.rknn_destroy_mem,graph.ctx,memory)
        attr.pass_through=1
        dut.check(graph.lib.rknn_set_io_mem(graph.ctx,memory,C.byref(attr)),label)
        return memory

    def bind_host_inputs(self,stack,part):
        if part is not self.front:
            return super().bind_host_inputs(stack,part)
        (logical,)=part.inputs
        a=dut.query(part,logical.index,8)
        self.rgb_attrs=dut.details(a)
        if (a.name.decode(),a.type,a.fmt,dut.dims(a),dut.cap(a)) != ('rgb',2,1,(1,640,640,3),640*640*3):
            raise ValueError(f'Unexpected INT8 rgb input {self.rgb_attrs}')
        if not a.scale>0:
            raise ValueError(f'Invalid scale {self.rgb_attrs}')
        m=self.buffers['rgb']=self.bind(stack,part,a,'bind int8 rgb')
        self.samples['rgb']=dut.array(m)[:dut.cap(a)]
        self.samples['rgb'].fill(a.zp)
        self.rgb_lut=np.clip(np.rint(np.arange(256,dtype=np.float64)/(255*a.scale))+a.zp,-128,127).astype(np.int8)
        self.xor_rgb=np.array_equal(self.rgb_lut,np.arange(-128,128,dtype=np.int8))

    def prepare_rgb(self,rgb,geo):
        x,y=geo['left'],geo['top']
        w,h=geo['resized_width'],geo['resized_height']
        pixels=self.samples['rgb'].reshape(640,640,3)
        if (self.xor_rgb and rgb.shape[:2]==(2*h,2*w)
                and rgb.dtype==np.uint8 and rgb.strides[1:]==(3,1)):
            if self.padding!=(x,y,w,h):
                pixels.fill(self.rgb_lut[114])
                self.padding=(x,y,w,h)
            patch=pixels[y:y+h,x:x+w]
            self.resize(rgb.ctypes.data,rgb.strides[0],patch.ctypes.data,patch.strides[0],w,h,2)
            return
        if self.padding!=(x,y,w,h):
            self.canvas.fill(114)
            self.padding=(x,y,w,h)
        cv2.resize(rgb,(w,h),dst=self.canvas[y:y+h,x:x+w],interpolation=cv2.INTER_LINEAR)
        pixels[:]=self.rgb_lut[self.canvas]

    def share_features(self,stack,front,rear,names):
        if front is not self.front:
            return super().share_features(stack,front,rear,names)
        sources={a.name.decode():a.index for a in front.outputs}
        sinks={a.name.decode():a.index for a in rear.inputs}
        for name in names:
            source=dut.query(front,sources[name],9)
            dest=dut.query(rear,sinks[name],8)
            side=640>>int(name[-1])
            channels=CHANNELS[name]
            shapes=dut.dims(source),dut.dims(dest)
            self.front_attrs[name]=dict(front=dut.details(source),head=dut.details(dest))
            a,b=shapes
            if (source.type!=2 or dest.type!=1 or source.fmt!=2 or dest.fmt!=2
                    or len(a)!=5 or a[0]!=1 or a[1]<channels//16 or a[2:]!=(side,side,16)
                    or b!=(1,channels//8,side,side,8)
                    or any(m.w_stride not in (0,side) or m.h_stride not in (0,side) for m in (source,dest))
                    or not source.scale>0 or dut.cap(source)<channels*side*side
                    or dut.cap(dest)<channels*side*side*2):
                raise ValueError(f'Raw feature layout for {name}: {self.front_attrs[name]}')
            sm=self.bind(stack,front,source,'bind '+name+' int8 producer')
            dm=self.bind(stack,rear,dest,'bind '+name+' fp16 head')
            self.rgb_bridge.append((rear,sm,dm,channels,side*side,source.zp,source.scale))

    def execute(self,front=None,*,encoding=None):
        # Bind buffers per slot. Convert each code directly from native C16
        # to native C8, in the already validated NPS NEON implementation.
        if front is None:
            front=self.prefix()
        begin=dut.now()
        for rear,src,dst,channels,cells,zp,scale in self.rgb_bridge:
            dut.check(self.front.lib.rknn_mem_sync(self.front.ctx,src,2),'get native int8 feature')
        synced=dut.now()
        for rear,src,dst,channels,cells,zp,scale in self.rgb_bridge:
            self.kernel.pack_feature(src.contents.virt_addr,dst.contents.virt_addr,
                                     channels,cells,zp,scale)
        converted=dut.now()
        for rear,src,dst,channels,cells,zp,scale in self.rgb_bridge:
            dut.check(rear.lib.rknn_mem_sync(rear.ctx,dst,1),'submit native fp16 feature')
        end=dut.now()
        result=super().execute(front,encoding=encoding)
        result.update(feature_bridge_ms=dut.elapsed(begin,end),
                      feature_read_sync_ms=dut.elapsed(begin,synced),
                      feature_dequant_ms=dut.elapsed(synced,converted),
                      feature_write_sync_ms=dut.elapsed(converted,end))
        return result


original_run_motion = dut.run_motion
original_settle_motion = dut.settle_motion


def traced_run_motion(motion, rgb, ready, traces):
    tid = get_native_id()
    cpu_time = original_run_motion(motion, rgb, ready, traces)
    traces.append(tid)
    return cpu_time


def traced_settle_motion(job, traces, row):
    original_settle_motion(job, traces, row)
    row['motion_profile'] = traces[0].record()
    row['motion_tid'] = traces[1]


cli=ArgumentParser(description=__doc__)
cli.add_argument('precision',choices=('fp16','int8'))
cli.add_argument('video',type=Path)
cli.add_argument('output',type=Path)
cli.add_argument('--frames',type=int,default=240)
cli.add_argument('--samples',type=int,default=32)
cli.add_argument('--motion-profile', action='store_true')
cli.add_argument('--phase', choices=('live', 'fixed'), default='live')
cli.add_argument('--fingerprints', action='store_true')
cli.add_argument('--motion-library', type=Path)
cli.add_argument('--residual-worker', action='store_true')
a=cli.parse_args()
if a.residual_worker and not a.motion_library:
    cli.error('--residual-worker requires a motion library built with residual worker support')
INT8_SLOTS=[]
graph=Int8Front if a.precision=='int8' else PartitionedDetector
with ExitStack() as stack:
    stack.enter_context(patch.object(partition_runtime, 'PartitionedDetector', graph))
    if a.motion_library:
        import motion_pair
        stack.enter_context(patch.object(motion_pair, 'FullMotion',
                                         partial(motion_pair.FullMotion, library=a.motion_library.resolve())))
    if a.residual_worker:
        stack.enter_context(patch.dict(os.environ, NPS_RESIDUAL_WORKER='1'))
    if a.motion_profile:
        stack.enter_context(patch.object(dut, 'run_motion', traced_run_motion))
        stack.enter_context(patch.object(dut, 'settle_motion', traced_settle_motion))
    dut.run(Namespace(video=a.video,out=a.output,frames=a.frames,phase=a.phase,
                      mask=2,split=True,samples=a.samples,score=.25,verify=False,fingerprints=a.fingerprints,
                      feature_audit=False,optimize=['rgb','output','dfl'],cross=True,depth=2,
                      partition=dut.HERE/'partition_p3_p45',early_encode=True,warm_workers=True))
loaded = json.loads(a.output.read_bytes())
loaded['core_masks'] = dict(rgb=1, motion_encode=2, p3=2, p45=4)
loaded['motion_library'] = str(a.motion_library.resolve()) if a.motion_library else 'bundled full_motion_fast.so'
loaded['persistent_residual_worker'] = a.residual_worker
if INT8_SLOTS:
    first=INT8_SLOTS[0]
    loaded.update(precision='INT8 RGB front / FP16 other graphs',rgb_native=first.rgb_attrs,
                  rgb_fused_int8_xor=first.xor_rgb,front_to_head_bridge=first.front_attrs)
if os.environ.get('DUT_LK_QUEUE_AUDIT'):
    calls = C.CDLL(None).nps_fixed_gmc_calls
    calls.argtypes = [C.c_bool]
    calls.restype = C.c_ulong
    loaded['lk_queue_dispatches'] = dict(flow=calls(False), affine_difference=calls(True))
a.output.write_text(json.dumps(loaded, indent=2) + '\n')
if maps := os.environ.get('DUT_LK_MAPS_FILE'):
    Path(maps).write_text(Path('/proc/self/maps').read_text())
