"""PhaseP2 mixed-precision G0 using the deployed RGB preparation and RKNN feature bridge."""
import ctypes as C
from contextlib import closing
from functools import partial
from pathlib import Path
from time import monotonic_ns as now

import numpy as np
from g0_pair import Part, LateBoth, Output, allocate, array, cap, check, configure, dims, query, rb, set_up_kernels

HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parents[2]/'RK3588_NPS_PhaseP2_64_AdaptedR0_20261126'
MODELS=BUNDLE/'models'
INT8_DECODER=HERE.parent/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so'

class MixedDecoder:
    def __init__(self,front,kernel):
        self.kernel=kernel
        self.lib=C.CDLL(str(INT8_DECODER))
        pointer=C.c_void_p
        self.lib.decode_level.argtypes=[pointer,pointer,C.c_int,C.c_int,pointer,pointer,pointer,C.c_int]
        self.lib.decode_level.restype=None
        self.scratch=np.zeros((1,5,33600),np.float32)
        attrs={a.name.decode():a for a in front.outputs}
        self.tables=[]
        for level in (3,4):
            cls,reg=(attrs[f'{kind}_p{level}'] for kind in ('cls','reg'))
            exp=np.exp(-np.arange(256)*reg.scale).astype(np.float32)
            sigmoid=(1/(1+np.exp(-(np.arange(-128,128)-cls.zp)*cls.scale))).astype(np.float32)
            self.tables.append((level,sigmoid,exp))

    def run(self,unused,heads):
        dst=self.scratch.ctypes.data
        self.kernel.decode_half(heads['reg_p2'].ctypes.data,heads['cls_p2'].ctypes.data,160,4,dst,0)
        offset=160*160
        for level,sigmoid,exp in self.tables:
            size=640>>level
            self.lib.decode_level(heads[f'reg_p{level}'].ctypes.data,heads[f'cls_p{level}'].ctypes.data,
                                  size,1<<level,sigmoid.ctypes.data,exp.ctypes.data,dst,offset)
            offset+=size*size
        return [self.scratch]

class PhaseGraph(LateBoth):
    """Reuse the existing INT8→FP16 P2 bridge, residual pack and FP16 rear-output read."""
    def __init__(self,stack,front_mask,back_mask,*,back_path=None):
        if not ({front_mask,back_mask}<={1,2,3}):
            raise ValueError('Core 2 is reserved for R0')
        self.timings=[]
        self.mixed=True
        self.kernel=set_up_kernels()
        self.front=stack.enter_context(closing(Part(MODELS/'g0_front_int8.rknn')))
        self.back=stack.enter_context(closing(Part(back_path or MODELS/'g0_back_fp16.rknn')))
        for graph,mask in ((self.front,front_mask),(self.back,back_mask)):
            configure(graph)
            check(graph.lib.rknn_set_core_mask(graph.ctx,mask),'set G0 core mask')

        def bind(graph,attr,*,native=True,size=None):
            mem=allocate(graph,attr,cap(attr) if size is None else size)
            stack.callback(self.release,graph,mem)
            attr.pass_through=int(native)
            check(graph.lib.rknn_set_io_mem(graph.ctx,mem,C.byref(attr)),'bind '+attr.name.decode())
            return mem

        f,b=self.front,self.back
        rgb=query(f,0,8)
        if (dims(rgb),rgb.fmt,rgb.type,cap(rgb),rgb.zp)!=((1,640,640,3),1,2,1228800,-128) or abs(rgb.scale-1/255)>1e-8:
            raise ValueError('Unexpected PhaseP2 RGB input')
        f.memory=bind(f,rgb)
        self.input_pixels=array(f.memory)[:cap(rgb)].reshape(dims(rgb))
        self.canvas=np.empty((1,640,640,3),np.uint8)
        self._padding_geometry=None
        self.prepare_rgb=partial(rb.fused_prepare,self)
        front={a.name.decode():a for a in f.outputs}
        rear={a.name.decode():a for a in b.inputs}
        src=query(f,front['p2_feature'].index,9);dst=query(b,rear['p2_feature'].index,8)
        if (dims(src),src.fmt,src.type)!=( (1,2,160,160,16),2,2) or (dims(dst),dst.fmt,dst.type)!=((1,3,160,160,8),2,1):
            raise ValueError('Unexpected P2 native tensor')
        self.features=[(bind(f,src),bind(b,dst),24,160*160,src.zp,src.scale)]
        residual=query(b,rear['residual'].index,8)
        if (dims(residual),residual.fmt,residual.type,cap(residual))!=((1,640,640,1),1,1,640*640*2):
            raise ValueError('Unexpected phase residual')
        self.res_mem=bind(b,residual)
        self.lut=(np.arange(256,dtype=np.float32)/255).astype(np.float16)
        self.arrays={};self.front_heads=[]
        for level in (3,4):
            size=640>>level
            for kind,channels in (('reg',64),('cls',1)):
                name=f'{kind}_p{level}'
                a=front[name]
                if (dims(a),a.fmt,a.type)!=((1,channels,size,size),0,2):
                    raise ValueError('Unexpected '+name)
                mem=bind(f,a,native=False,size=max(cap(a),cap(query(f,a.index,9))))
                self.front_heads.append(mem)
                self.arrays[name]=array(mem)[:a.n_elems].reshape(dims(a))
        self.desc=(Output*len(b.outputs))()
        for a in b.outputs:
            name=a.name.decode()
            if name not in ('reg_p2','cls_p2') or a.type!=1 or a.fmt!=0:
                raise ValueError('Unexpected '+name)
            v=np.empty(dims(a),np.float16)
            self.arrays[name]=v
            self.desc[a.index]=Output(index=a.index,buf=v.ctypes.data,size=v.nbytes,want_float=0,is_prealloc=1)
        self.decoder=MixedDecoder(f,self.kernel)

    def run_front(self,feed):
        result=super().run_front(feed)
        for mem in self.front_heads:
            check(self.front.lib.rknn_mem_sync(self.front.ctx,mem,2),'read front detection head')
        self.t['front_read_end']=now()
        return result

def open_graph(stack,front_mask,back_mask):
    g=PhaseGraph(stack,front_mask,back_mask)
    rgb=np.full((640,640,3),114,np.uint8)
    g.suffix(g.prefix(rgb),np.zeros((640,640),np.uint8))
    g.timings.clear()
    return g
