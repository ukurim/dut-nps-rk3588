"""FP16 NHWC input paths for static two- and five-crop RKNN backbones."""
import ctypes as ct
from pathlib import Path
import sys
from time import perf_counter_ns, thread_time_ns

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from bench_split import Backbone, TensorAttr, Input, CONTEXT, check, attr_dict

FP16=1
NHWC=1
SYNC_TO_DEVICE=1
NATIVE_INPUT=8


class TensorMemory(ct.Structure):
    _fields_=[('virt_addr',ct.c_void_p),('phys_addr',ct.c_uint64),('fd',ct.c_int32),('offset',ct.c_int32),
              ('size',ct.c_uint32),('flags',ct.c_uint32),('priv_data',ct.c_void_p)]


class InputBackbone(Backbone):
    def __init__(self,model,library,mask,mode,crop_library_path=None):
        self.memory=None
        self.mode=mode
        if mode not in ('legacy','packed','dma','direct'):
            raise ValueError(f'Unknown input path {mode}')
        super().__init__(model,library,mask)
        try:
            native=self.query(NATIVE_INPUT,TensorAttr(index=0))
            logical=self.query(1,TensorAttr(index=0))
            self.info['native_input']=attr_dict(native)
            self.info['input_path']=mode
            libc=ct.CDLL(None)
            self.getcpu=libc.sched_getcpu
            self.getcpu.argtypes=[]
            self.getcpu.restype=ct.c_int
            if mode=='legacy':
                return
            shape=(self.batch,96,96,4)
            native_bytes=self.batch*96*96*4*2
            if (tuple(native.dims[:native.n_dims])!=shape or native.type!=FP16 or native.fmt!=NHWC
                or native.size_with_stride!=native_bytes or native.w_stride not in (0,96)
                or logical.size!=native_bytes):
                raise ValueError(f'Unsuitable native FP16 input layout: {attr_dict(native)}')
            code=ct.CDLL(str(HERE/'pack_fp16.so'))
            self.pack=code.pack_r0_fp16_batch
            self.pack.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
            self.pack.restype=None
            if mode=='packed':
                self.host_buffer=np.empty(shape,dtype=np.float16)
                self.address=self.host_buffer.ctypes.data
                self.packed_input=Input(index=0,buf=self.address,size=native_bytes,pass_through=1,type=FP16,fmt=NHWC)
            else:
                pointer=ct.POINTER(TensorMemory)
                self.lib.rknn_create_mem.argtypes=[CONTEXT,ct.c_uint32]
                self.lib.rknn_create_mem.restype=pointer
                self.lib.rknn_destroy_mem.argtypes=[CONTEXT,pointer]
                self.lib.rknn_destroy_mem.restype=ct.c_int
                self.lib.rknn_set_io_mem.argtypes=[CONTEXT,pointer,ct.POINTER(TensorAttr)]
                self.lib.rknn_set_io_mem.restype=ct.c_int
                self.lib.rknn_mem_sync.argtypes=[CONTEXT,pointer,ct.c_int]
                self.lib.rknn_mem_sync.restype=ct.c_int
                self.memory=self.lib.rknn_create_mem(self.ctx,native_bytes)
                if not self.memory or not self.memory.contents.virt_addr or self.memory.contents.size<native_bytes:
                    raise RuntimeError('Unable to allocate RKNN input DMA memory')
                native.pass_through=1
                check(self.lib.rknn_set_io_mem(self.ctx,self.memory,ct.byref(native)),'bind native RKNN input')
                self.address=self.memory.contents.virt_addr
                if mode=='direct':
                    crop_name = 'crop_fp16.so' if self.batch == 5 else f'crop_b{self.batch}_fp16.so'
                    crop_library=ct.CDLL(str(crop_library_path or HERE/crop_name))
                    self.crop=crop_library.crop_r0_fp16
                    self.crop.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,
                                        ct.c_void_p,ct.c_void_p,ct.c_void_p]
                    self.crop.restype=ct.c_int
        except BaseException:
            self.close()
            raise

    def run_pixels(self,pixels):
        n=len(pixels)
        if not 1<=n<=self.batch or pixels.shape!=(n,4,96,96) or pixels.dtype!=np.float32 or not pixels.flags.c_contiguous:
            raise ValueError('Expected normalized NCHW crops within the model batch capacity')
        desc=None
        native_pack_ms=0.0
        if self.mode=='legacy':
            desc=self.prepare(pixels)
        else:
            pack_start=perf_counter_ns()
            self.pack(pixels.ctypes.data,self.address,n,self.batch)
            native_pack_ms=(perf_counter_ns()-pack_start)/1e6
            if self.mode=='packed':
                desc=self.packed_input
        return self._execute(desc,native_pack_ms)

    def run_crops(self,image,boxes,roi,geo):
        if not 1 <= len(boxes) <= self.batch:
            raise ValueError('Crop count exceeds the bound input capacity')
        height,width=image.shape[:2]
        start=perf_counter_ns()
        status=self.crop(image.ctypes.data,height,width,boxes.ctypes.data,len(boxes),
                         self.address,roi.ctypes.data,geo.ctypes.data)
        if status:
            raise RuntimeError('Direct R0 crop failed')
        return self._execute(None,(perf_counter_ns()-start)/1e6)

    def _execute(self,desc,native_pack_ms):
        cpu_id=self.getcpu()
        cpu_start=thread_time_ns()
        start=perf_counter_ns()
        if self.memory:
            check(self.lib.rknn_mem_sync(self.ctx,self.memory,SYNC_TO_DEVICE),'sync native RKNN input')
        else:
            check(self.lib.rknn_inputs_set(self.ctx,1,ct.byref(desc)),'submit RKNN input')
        submitted=perf_counter_ns()
        cpu_elapsed=(thread_time_ns()-cpu_start)/1e6
        check(self.lib.rknn_run(self.ctx,None),'run backbone')
        end_npu=perf_counter_ns()
        self.last_run_span=(submitted,end_npu)
        check(self.lib.rknn_outputs_get(self.ctx,1,ct.byref(self.output),None),'read backbone features')
        check(self.lib.rknn_outputs_release(self.ctx,1,ct.byref(self.output)),'release backbone output')
        end=perf_counter_ns()
        return native_pack_ms,(submitted-start)/1e6,cpu_elapsed,(end_npu-submitted)/1e6,(end-end_npu)/1e6,cpu_id

    def close(self):
        try:
            if self.memory:
                check(self.lib.rknn_destroy_mem(self.ctx,self.memory),'destroy native RKNN input')
                self.memory=None
        finally:
            super().close()
