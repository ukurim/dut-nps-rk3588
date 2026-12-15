"""Run E3 and NPS graphs in the existing RK3588 replay. Each graph has a single detector owner."""
import ctypes as C
from contextlib import closing, ExitStack
from functools import partial
from pathlib import Path
import sys
from time import monotonic_ns as now
from types import SimpleNamespace

import numpy as np

from query import Part, MODELS, RESULTS, HERE, query
sys.path[:0] = [str(RESULTS/'rgb_input_fusion_640'), str(RESULTS/'system_lab_20261126/runtime_bridge/replay')]
from prepare import fused_prepare
from models import Input, Output, check
from raw import allocate, configure, array
from attrs import details

rb = SimpleNamespace(fused_prepare=fused_prepare)

LEVELS = (2,3,4)
CHANNELS = (24,64,128)

def dims(a):
    return tuple(a.dims[:a.n_dims])

def cap(a):
    return int(a.size_with_stride or a.size)

def set_up_kernels():
    kernel=C.CDLL(str(HERE/'g0_bridge.so'))
    ptr=C.c_void_p
    kernel.pack_feature.argtypes=[ptr,ptr,C.c_int,C.c_int,C.c_int,C.c_float]
    for fn in [kernel.pack_residual_half,kernel.pack_residual_int8]:
        fn.argtypes=[ptr,ptr,ptr,C.c_int]
    kernel.decode_half.argtypes=[ptr,ptr,C.c_int,C.c_int,ptr,C.c_int]
    for fn in [kernel.pack_feature,kernel.pack_residual_half,kernel.pack_residual_int8,kernel.decode_half]:
        fn.restype=None
    return kernel

class SparseHalfDecoder:
    # The replay Board's ORT-shaped interface passes this decoded buffer to the same C++ NMS.
    def __init__(self,kernel):
        self.kernel=kernel
        self.scratch=np.zeros((1,5,33600),np.float32)
    def run(self,unused,heads):
        offset=0
        for level in LEVELS:
            reg,cls=(heads[f'{tag}_p{level}'] for tag in ('reg','cls'))
            side=640>>level
            self.kernel.decode_half(reg.ctypes.data,cls.ctypes.data,side,1<<level,self.scratch.ctypes.data,offset)
            offset+=side*side
        return [self.scratch]

class LateBoth:
    rgb_input='dma'
    def __init__(self,stack,mixed,*,back_path=None,core_masks=None):
        self.timings=[]
        self.mixed=mixed
        self.kernel=set_up_kernels()
        front=self.front=stack.enter_context(closing(Part(MODELS/'g0_front_int8.rknn')))
        suffix='fp16' if mixed else 'int8'
        back=self.back=stack.enter_context(closing(Part(back_path or MODELS/('g0_back_'+suffix+'.rknn'))))
        for graph in (front,back):
            configure(graph)
        if core_masks is not None:
            for graph,mask in zip((front,back),core_masks):
                check(graph.lib.rknn_set_core_mask(graph.ctx,mask),'set G0 core mask')
        def bind(graph,attr,owned=None):
            size=cap(attr)
            mem=allocate(graph,attr,size) if owned is None else owned
            stack.callback(self.release,graph,mem)
            attr.pass_through=1
            check(graph.lib.rknn_set_io_mem(graph.ctx,mem,C.byref(attr)),'bind '+attr.name.decode())
            return mem
        rgb=query(front,0,8)
        if (dims(rgb)!=(1,640,640,3) or rgb.type!=2 or rgb.fmt!=1 or cap(rgb)!=1228800 or
                rgb.zp!=-128 or abs(rgb.scale-1/255)>1e-8):
            raise ValueError(details(rgb))
        front.memory=bind(front,rgb)
        self.input_pixels=array(front.memory)[:cap(rgb)].reshape(dims(rgb))
        self._padding_geometry=None
        self.canvas=np.empty((1,640,640,3),np.uint8)
        self.prepare_rgb=partial(rb.fused_prepare,self)
        front_by_name={a.name.decode():a for a in front.outputs}
        back_by_name={a.name.decode():a for a in back.inputs}
        self.features=[]
        for level,channels in zip(LEVELS,CHANNELS):
            name=f'p{level}_feature'
            src=query(front,front_by_name[name].index,9)
            dst=query(back,back_by_name[name].index,8)
            side=640>>level
            cells=side*side
            if (dims(src)!=(1,(channels+15)//16,side,side,16) or src.fmt!=2 or src.type!=2
                    or cap(src)<cells*((channels+15)//16)*16):
                raise ValueError(details(src))
            src_mem=bind(front,src)
            if mixed:
                if dims(dst)!=(1,channels//8,side,side,8) or dst.fmt!=2 or dst.type!=1 or cap(dst)!=channels*cells*2:
                    raise ValueError(details(dst))
                dst_mem=bind(back,dst)
            else:
                codes=np.arange(-128,128)
                if (dims(src)!=dims(dst) or cap(src)<cap(dst) or dst.type!=2 or dst.fmt!=2 or
                        not np.array_equal(codes,np.clip(np.rint((codes-src.zp)*src.scale/dst.scale)+dst.zp,-128,127))):
                    raise ValueError('INT8 input cannot alias '+name)
                s=src_mem.contents
                imp=back.lib.rknn_create_mem_from_fd(back.ctx,s.fd,s.virt_addr,cap(dst),s.offset)
                if not imp:
                    raise RuntimeError('DMA-BUF import failed '+name)
                dst_mem=bind(back,dst,imp)
            self.features.append((src_mem,dst_mem,channels,cells,src.zp,src.scale))
        ra=query(back,back_by_name['residual'].index,8)
        if dims(ra)!=(1,640,640,1) or ra.fmt!=1 or ra.type!=(1 if mixed else 2) or cap(ra)!=640*640*(2 if mixed else 1):
            raise ValueError(details(ra))
        self.res_mem=bind(back,ra)
        pix=np.arange(256,dtype=np.float32)/np.float32(255.)
        self.lut=pix.astype(np.float16) if mixed else np.clip(np.rint(pix/ra.scale)+ra.zp,-128,127).astype(np.int8)
        self.arrays={}
        self.desc=(Output*len(back.outputs))()
        self.attrs={a.name.decode():a for a in back.outputs}
        for a in back.outputs:
            if a.fmt!=0 or a.type!=(1 if mixed else 2):
                raise ValueError(details(a))
            key=a.name.decode()
            data=np.empty(dims(a),np.float16 if mixed else np.int8)
            self.arrays[key]=data
            self.desc[a.index]=Output(want_float=0,is_prealloc=1,index=a.index,buf=data.ctypes.data,size=data.nbytes)
        expected={f'{tag}_p{level}' for tag in ('reg','cls') for level in LEVELS}
        if expected!=set(self.arrays):
            raise ValueError(self.arrays.keys())
        self.decoder_mode='onnx' if mixed else 'sparse'
        self.decode_implementation='native_sparse_fp16' if mixed else 'native_sparse_int8'
        if mixed:
            self.decoder=SparseHalfDecoder(self.kernel)
        else:
            self.levels=[]
            self.scratch=np.empty((1,5,33600),np.float32)
            for level in LEVELS:
                reg,cls=(self.attrs[f'{tag}_p{level}'] for tag in ('reg','cls'))
                sig=(1/(1+np.exp(-(np.arange(-128,128)-cls.zp)*cls.scale))).astype(np.float32)
                exp=np.exp(-np.arange(256)*reg.scale).astype(np.float32)
                self.levels.append((level,sig,exp))
        self.front.run=self.run_front

    @staticmethod
    def release(graph,memory):
        check(graph.lib.rknn_destroy_mem(graph.ctx,memory),'destroy bound buffer')

    def run_front(self,feed):
        if feed['image'] is not self.input_pixels:
            raise ValueError('expected bound image')
        self.t={'front_sync_start':now()}
        f=self.front
        check(f.lib.rknn_mem_sync(f.ctx,f.memory,1),'sync RGB')
        self.t['front_run_start']=now()
        check(f.lib.rknn_run(f.ctx,None),'run front')
        self.t['front_run_end']=now()
        if self.mixed:
            for src,*_ in self.features:
                check(f.lib.rknn_mem_sync(f.ctx,src,2),'sync features to CPU')
        self.t['front_read_end']=now()
        return self.features

    def pack_residual_input(self,plane):
        pack=self.kernel.pack_residual_half if self.mixed else self.kernel.pack_residual_int8
        pack(plane.ctypes.data,self.res_mem.contents.virt_addr,self.lut.ctypes.data,plane.size)

    def suffix(self,features,plane):
        if features is not self.features or plane.shape!=(640,640) or plane.dtype!=np.uint8 or not plane.flags.c_contiguous:
            raise ValueError('expected local three features and a contiguous 640x640 uint8 plane')
        t=self.t
        t['bridge_start']=now()
        b=self.back
        if self.mixed:
            for src,dst,channels,cells,zp,scale in self.features:
                self.kernel.pack_feature(src.contents.virt_addr,dst.contents.virt_addr,channels,cells,zp,scale)
                check(b.lib.rknn_mem_sync(b.ctx,dst,1),'sync converted feature')
        t['features_done']=now()
        self.pack_residual_input(plane)
        check(b.lib.rknn_mem_sync(b.ctx,self.res_mem,1),'sync residual')
        t['bridge_done']=t['back_run_start']=now()
        check(b.lib.rknn_run(b.ctx,None),'run rear')
        t['back_run_end']=now()
        check(b.lib.rknn_outputs_get(b.ctx,len(self.desc),self.desc,None),'get rear heads')
        check(b.lib.rknn_outputs_release(b.ctx,len(self.desc),self.desc),'release rear heads')
        t['back_read_end']=now()
        self.timings.append(t)
        return self.arrays

    def prefix(self,rgb):
        self.prepare_rgb(rgb)
        return self.run_front({'image':self.input_pixels})

class SDKMixedGraph:
    """Logical SDK feature bridge with a production DMA RGB input and sparse FP16 decoder."""
    rgb_input='dma'
    decoder_mode='onnx'
    decode_implementation='native_sparse_fp16'

    def __init__(self,stack):
        self.timings=[]
        self.decoder=SparseHalfDecoder(set_up_kernels())
        self.front=f=stack.enter_context(closing(Part(MODELS/'g0_front_int8.rknn')))
        self.back=b=stack.enter_context(closing(Part(MODELS/'g0_back_fp16.rknn')))
        configure(f)
        rgb=query(f,0,8)
        if dims(rgb)!=(1,640,640,3) or rgb.type!=2 or rgb.fmt!=1 or cap(rgb)!=1228800 or rgb.zp!=-128 or abs(rgb.scale-1/255)>1e-8:
            raise ValueError(details(rgb))
        f.memory=allocate(f,rgb,cap(rgb))
        stack.callback(LateBoth.release,f,f.memory)
        rgb.pass_through=1
        check(f.lib.rknn_set_io_mem(f.ctx,f.memory,C.byref(rgb)),'bind RGB DMA')
        self.input_pixels=array(f.memory)[:cap(rgb)].reshape(dims(rgb))
        self.canvas=np.empty((1,640,640,3),np.uint8)
        self._padding_geometry=None
        self.prepare_rgb=partial(rb.fused_prepare,self)
        def outputs(part,dtype,want_float):
            arrays={}
            desc=(Output*len(part.outputs))()
            for a in part.outputs:
                key=a.name.decode()
                v=np.empty(dims(a),dtype)
                arrays[key]=v
                desc[a.index]=Output(index=a.index,buf=v.ctypes.data,size=v.nbytes,is_prealloc=1,want_float=want_float)
            return arrays,desc
        self.features,self.fdesc=outputs(f,np.float32,1)
        self.heads,self.bdesc=outputs(b,np.float16,0)
        self.residual=np.empty((1,1,640,640),np.float32)
        self.res_lut=np.arange(256,dtype=np.float32)/np.float32(255.)
        self.ins=(Input*len(b.inputs))()
        for a in b.inputs:
            name=a.name.decode()
            v=self.residual if name=='residual' else self.features[name]
            self.ins[a.index]=Input(index=a.index,buf=v.ctypes.data,size=v.nbytes,type=0,fmt=0,pass_through=0)
        f.run=self.run_front

    def run_front(self,feed):
        if feed['image'] is not self.input_pixels:raise ValueError('expected bound image')
        f=self.front
        self.t={'front_sync_start':now()}
        check(f.lib.rknn_mem_sync(f.ctx,f.memory,1),'sync RGB')
        self.t['front_run_start']=now()
        check(f.lib.rknn_run(f.ctx,None),'front')
        self.t['front_run_end']=now()
        check(f.lib.rknn_outputs_get(f.ctx,len(self.fdesc),self.fdesc,None),'read SDK float features')
        check(f.lib.rknn_outputs_release(f.ctx,len(self.fdesc),self.fdesc),'release front')
        self.t['front_read_end']=now()
        return self.features

    def suffix(self,features,plane):
        if features is not self.features or plane.shape!=(640,640) or plane.dtype!=np.uint8:raise ValueError('invalid input')
        t=self.t
        t['bridge_start']=now()
        t['features_done']=t['bridge_start']
        self.residual[0,0]=self.res_lut[plane]
        b=self.back
        check(b.lib.rknn_inputs_set(b.ctx,len(self.ins),self.ins),'submit SDK FP32 inputs')
        t['bridge_done']=t['back_run_start']=now()
        check(b.lib.rknn_run(b.ctx,None),'back')
        t['back_run_end']=now()
        check(b.lib.rknn_outputs_get(b.ctx,len(self.bdesc),self.bdesc,None),'read heads')
        check(b.lib.rknn_outputs_release(b.ctx,len(self.bdesc),self.bdesc),'release back')
        t['back_read_end']=now()
        self.timings.append(t)
        return self.heads

    def prefix(self,rgb):
        self.prepare_rgb(rgb)
        return self.run_front({'image':self.input_pixels})

def instrument_current(g):
    real_front,real_suffix=g.front.run,g.suffix
    t={}
    def rk_run(graph,key):
        run=graph.lib.rknn_run
        def timed(*a):
            t[key+'_run_start']=now()
            if key=='back':
                t['bridge_done']=t['back_run_start']
            ret=run(*a)
            t[key+'_run_end']=now()
            return ret
        graph.lib.rknn_run=timed
    for part,name in [(g.front,'front'),(g.back,'back')]:
        rk_run(part,name)
    def front(feed):
        t.clear()
        t['front_sync_start']=now()
        out=real_front(feed)
        t['front_read_end']=now()
        return out
    def suffix(feat,plane):
        t['bridge_start']=t['features_done']=now()
        out=real_suffix(feat,plane)
        t['back_read_end']=now()
        g.timings.append(dict(t))
        return out
    g.front.run,g.suffix=front,suffix
    g.timings=[]
    g.decode_implementation='native_sparse_int8'
    return g

def open_graph(stack,arm):
    if arm in ('current','native_fd'):
        from run_bridge import setup
        return instrument_current(setup(stack,'native_fd'))
    if arm not in ('lateboth','lateboth_int8','lateboth_sdk'):
        raise ValueError(arm)
    g=SDKMixedGraph(stack) if arm=='lateboth_sdk' else LateBoth(stack,mixed=arm=='lateboth')
    dummy=np.full((640,640,3),114,np.uint8)
    g.suffix(g.prefix(dummy),np.zeros(dummy.shape[:2],np.uint8))
    g.timings.clear()
    return g
