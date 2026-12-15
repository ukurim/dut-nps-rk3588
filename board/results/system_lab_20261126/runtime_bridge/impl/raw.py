"""Verify the actual mapped representation of the front P2 on multiple real images."""
import argparse
import ctypes as C
import json
from pathlib import Path
import numpy as np
from attrs import query, details
from models import G0, CONTEXT, TensorMemory, TensorAttr, Output, check

HERE=Path(__file__).resolve().parent
FIXTURES=HERE.parents[1]/'scheduler/lean_run/inputs.npz'
PTR=C.POINTER(TensorMemory)

def configure(graph):
    lib=graph.lib
    lib.rknn_create_mem.argtypes=[CONTEXT,C.c_uint32];lib.rknn_create_mem.restype=PTR
    lib.rknn_destroy_mem.argtypes=[CONTEXT,PTR]
    lib.rknn_set_io_mem.argtypes=[CONTEXT,PTR,C.POINTER(TensorAttr)]
    lib.rknn_mem_sync.argtypes=[CONTEXT,PTR,C.c_int]
    lib.rknn_create_mem_from_fd.argtypes=[CONTEXT,C.c_int32,C.c_void_p,C.c_uint32,C.c_int32]
    lib.rknn_create_mem_from_fd.restype=PTR

def allocate(g,a,size):
    mem=g.lib.rknn_create_mem(g.ctx,size)
    if not mem or not mem.contents.virt_addr or mem.contents.size<size:
        raise RuntimeError('invalid allocation')
    return mem

def array(mem):return np.ctypeslib.as_array(C.cast(mem.contents.virt_addr,C.POINTER(C.c_int8)),shape=(mem.contents.size,))

def counts(a,b):return int(np.count_nonzero(a!=b))

def check_mode(mode):
    ref=G0('sparse','dma');g=G0('sparse','dma');part=g.front;configure(part);owned=[]
    result=dict(mode=mode,fixtures=[]);qcmd,pt,allout=map(int,mode.split('-'))
    try:
        attrs={name:query(part,a.index,qcmd) for name,a in part.outputs.items()}
        for name,a in attrs.items():
            if name!='p2_feature' and not allout:continue
            a.pass_through=pt
            capacity=max(a.size_with_stride,query(part,a.index,9).size_with_stride)
            m=allocate(part,a,capacity);owned.append((name,m));array(m).fill(71)
            check(part.lib.rknn_mem_sync(part.ctx,m,1),'init native output')
            check(part.lib.rknn_set_io_mem(part.ctx,m,C.byref(a)),'bind front '+name)
        extra=[part.desc[a.index] for name,a in part.outputs.items() if name!='p2_feature']
        four=(Output*len(extra))(*extra)
        with np.load(FIXTURES) as z:
            for i in range(4):
                expected=ref.front.run({'image':np.copyto(ref.front.image,z[f'rgb{i}']) or ref.front.image})
                part.image[:]=z[f'rgb{i}'];check(part.lib.rknn_mem_sync(part.ctx,part.memory,1),'submit')
                check(part.lib.rknn_run(part.ctx,None),'front run')
                trial={};result['fixtures'].append(trial)
                for name,m in owned:
                    check(part.lib.rknn_mem_sync(part.ctx,m,2),'sync from device')
                    d=array(m); chan=expected[name].shape[1];h=expected[name].shape[2];w=expected[name].shape[3]
                    want=expected[name][0];pixels=h*w;total=want.size
                    cmp={'nchw':counts(d[:total].reshape(chan,h,w),want),
                         'nhwc':counts(d[:total].reshape(h,w,chan).transpose(2,0,1),want)}
                    for stride in (16,32,64):
                        groups=(chan+15)//16
                        if groups*pixels*stride>d.size:continue
                        x=d[:groups*pixels*stride].reshape(groups,h,w,stride)[:,:,:,:16]
                        v=x.transpose(0,3,1,2).reshape(groups*16,h,w)[:chan]
                        cmp['block_x'+str(stride)]=counts(v,want)
                    trial[name]=cmp
                if not allout:
                    ret=part.lib.rknn_outputs_get(part.ctx,4,four,None);trial['4get']=ret
                    if ret==0:
                        trial['heads']={n:counts(expected[n],part.arrays[n]) for n in expected if n!='p2_feature'}
                        check(part.lib.rknn_outputs_release(part.ctx,4,four),'release four')
        return result
    finally:
        for _,m in reversed(owned):check(part.lib.rknn_destroy_mem(part.ctx,m),'release bound output')
        g.close();ref.close()
if __name__=='__main__':
    import sys
    for mode in sys.argv[1:]:
        result=check_mode(mode)
        Path(f'raw_{mode}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(mode,result['fixtures'][0],flush=True)
