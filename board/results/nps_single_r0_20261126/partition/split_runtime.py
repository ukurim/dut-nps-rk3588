"""Native FP16 shared motion encoder followed by two independent multiscale head graphs."""
import ctypes as C
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import monotonic_ns as now
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'nps_lateboth64_cost_20261126'))
from g0_pair import Part,configure,query,dims,cap,allocate,array,LateBoth,Output,check,details

def sig(a): return (dims(a),a.fmt,a.type,cap(a),a.w_stride)

class Stage:
    def __init__(self,stack,name,mask):
        graph=self.graph=stack.enter_context(closing(Part(HERE/(name+'.rknn'))))
        configure(graph)
        check(graph.lib.rknn_set_core_mask(graph.ctx,mask),'assign '+name)
        self.stack=stack
        self.inputs={a.name.decode():query(graph,a.index,8) for a in graph.inputs}
        self.outputs={a.name.decode():query(graph,a.index,9) for a in graph.outputs}
        self.mem={}
        self.arrays={}
        self.desc=(Output*len(graph.outputs))()
        for a in graph.outputs:
            d=np.empty(dims(a),np.float16)
            if a.type!=1: raise ValueError(details(a))
            self.arrays[a.name.decode()]=d
            self.desc[a.index]=Output(index=a.index,buf=d.ctypes.data,size=d.nbytes,want_float=0,is_prealloc=1)
    def slot(self,name,source=None):
        g=self.graph
        a=(self.inputs if name in self.inputs else self.outputs)[name]
        if source is not None:
            attr,mem=source
            src_shape,dst_shape=dims(attr),dims(a)
            if attr.fmt==a.fmt==2 and len(src_shape)==len(dst_shape)==5:
                # RKNN pads the producer's C1, a trailing sequence of full feature planes.
                # Import the valid prefix when the consumer has fewer trailing blocks.
                compatible=(src_shape[0]==dst_shape[0]==1 and src_shape[1]>=dst_shape[1] and
                            src_shape[2:]==dst_shape[2:] and attr.type==a.type==1 and
                            (attr.w_stride or src_shape[-2])==(a.w_stride or dst_shape[-2]) and
                            (attr.h_stride or src_shape[-3])==(a.h_stride or dst_shape[-3]) and cap(attr)>=cap(a))
            else:
                compatible=sig(a)==sig(attr)
            if not compatible:
                raise ValueError(('incompatible native slots',name,details(a),details(attr)))
            buf=mem.contents
            slot=g.lib.rknn_create_mem_from_fd(g.ctx,buf.fd,buf.virt_addr,cap(a),buf.offset)
            if not slot: raise ValueError('failed importing '+name)
        else:
            slot=allocate(g,a,cap(a))
        self.stack.callback(LateBoth.release,g,slot)
        a.pass_through=1
        check(g.lib.rknn_set_io_mem(g.ctx,slot,C.byref(a)),'bind '+name)
        self.mem[name]=slot
        return a,slot
    def sync(self,name):
        g=self.graph;check(g.lib.rknn_mem_sync(g.ctx,self.mem[name],1),'sync '+name)
    def run(self,read,submit_notice=None,complete_notice=None):
        g=self.graph
        t0=now()
        if submit_notice is not None:
            submit_notice.set_result(t0)
        check(g.lib.rknn_run(g.ctx,None),'split stage');t1=now()
        if complete_notice is not None:
            complete_notice.set_result(t1)
        if read:
            self.read_heads()
        return t0,t1,now()

    def read_heads(self):
        g=self.graph
        check(g.lib.rknn_outputs_get(g.ctx,len(self.desc),self.desc,None),'split heads')
        check(g.lib.rknn_outputs_release(g.ctx,len(self.desc),self.desc),'release split heads')

class SplitBackend:
    def __init__(self,stack,base,concurrent=True,*,stage_factory=Stage,masks=(2,1,2)):
        self.base=base
        self.enc,self.p2,self.p34=(stage_factory(stack,name,mask)
            for name,mask in zip(('encode','p2','p34'),masks))
        self.pool=stack.enter_context(ThreadPoolExecutor(1)) if concurrent else None
        e=self.enc
        base_inputs={a.name.decode():query(base.back,a.index,8) for a in base.back.inputs}
        e.slot('residual',(base_inputs['residual'],base.res_mem))
        m2=e.slot('m2')
        self.partages=[]
        for stage,names in ((self.p2,('p2_feature',)),(self.p34,('p3_feature','p4_feature'))):
            stage.slot('m2',m2)
            attr,buf=stage.slot('gate')
            if attr.type!=1: raise ValueError(details(attr))
            gate=array(buf)[:cap(attr)].view(np.float16)
            gate.fill(0.)
            self.partages.append((stage,gate))
            for name in names:
                _,slot,_,_,_,_=base.features[int(name[1])-2]
                stage.slot(name,(base_inputs[name],slot))
    def prepare_features(self,features):
        b=self.base
        if features is not b.features:
            raise ValueError('expected local bound RGB features')
        for src,dst,c,cells,zp,scale in b.features:
            b.kernel.pack_feature(src.contents.virt_addr,dst.contents.virt_addr,c,cells,zp,scale)
            check(b.back.lib.rknn_mem_sync(b.back.ctx,dst,1),'sync RGB features')

    def prepare_residual(self,plane,*,sync_encoder=False):
        if plane.dtype!=np.uint8 or plane.shape!=(640,640) or not plane.flags.c_contiguous:
            raise ValueError('expected contiguous 640x640 uint8 plane')
        b=self.base
        b.kernel.pack_residual_half(plane.ctypes.data,b.res_mem.contents.virt_addr,b.lut.ctypes.data,plane.size)
        if sync_encoder:
            self.enc.sync('residual')
        else:
            check(b.back.lib.rknn_mem_sync(b.back.ctx,b.res_mem,1),'sync residual')
        return bool(np.any(plane))

    def set_gate(self,active):
        for stage,gate in self.partages:
            gate[0]=active;stage.sync('gate')

    def run(self,features,plane):
        t=self.base.t;t['bridge_start']=now()
        self.prepare_features(features)
        t['features_done']=now()
        self.set_gate(self.prepare_residual(plane))
        t['bridge_done']=t['back_run_start']=now()
        en=self.enc.run(False)
        return self.run_heads(en)

    def run_heads(self,en,complete_notice=None):
        b=self.base
        t=b.t
        other=self.pool.submit(self.p34.run,True) if self.pool else None
        a=self.p2.run(True,getattr(b,'p2_submit_notice',None),complete_notice)
        z=other.result() if other else self.p34.run(True)
        t.update(back_run_end=max(a[1],z[1]),back_read_end=now(),motion_encoder=en,
                 p2_run=a,p34_run=z,parallel_us=max(0,min(a[1],z[1])-max(a[0],z[0]))/1000)
        b.timings.append(t)
        return {**self.p2.arrays,**self.p34.arrays}
