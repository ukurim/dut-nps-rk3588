"""Experimental G0 cross-context DMA-BUF bridge for the fixed 640 INT8 graph pair."""
import ctypes as C
import numpy as np
from attrs import query
from models import check
from raw import allocate, array, configure


def install(g, arm):
    """Bind E3's synchronous G0 front and rear graphs for one detector worker.

    Consume a front result with this instance's suffix before submitting the
    next RGB frame. The four CPU-visible heads and device-only P2 buffer belong
    to this instance and are reused on every submission.
    """
    if arm != 'native_fd' or g.rgb_input!='dma' or g.decoder_mode=='onnx':
        raise ValueError('native_fd requires G0 with native RGB and logical INT8 detection heads')
    front,back=g.front,g.back
    configure(front);configure(back)
    allocs=[]
    def release():
        while allocs:
            p,mem=allocs.pop()
            check(p.lib.rknn_destroy_mem(p.ctx,mem),'release bridge handle')
    def bind(p,a,mem,kind):
        allocs.append((p,mem))
        check(p.lib.rknn_set_io_mem(p.ctx,mem,C.byref(a)),kind)
    try:
        src=query(front,front.outputs['p2_feature'].index,9)
        dst=query(back,back.inputs['p2_feature'].index,8)
        shape=(1,2,160,160,16)
        if (tuple(src.dims[:src.n_dims])!=shape or tuple(dst.dims[:dst.n_dims])!=shape
                or src.fmt!=2 or dst.fmt!=2 or src.type!=2 or dst.type!=2
                or src.size_with_stride!=3276800 or dst.size_with_stride!=819200 or src.zp!=dst.zp):
            raise ValueError('unsupported native P2 layout')
        codes=np.arange(-128,128)
        if not np.array_equal(codes,np.clip(np.rint((codes-src.zp)*src.scale/dst.scale)+dst.zp,-128,127)):
            raise ValueError('P2 quantization needs conversion')
        src.pass_through=1;dst.pass_through=1
        producer=allocate(front,src,src.size_with_stride)
        bind(front,src,producer,'bind front P2')
        m=producer.contents
        # The producer owns the allocation. The consumer's tested native P2
        # occupies its first 819200 bytes and closes its import before the owner.
        consumer=back.lib.rknn_create_mem_from_fd(back.ctx,m.fd,m.virt_addr,dst.size_with_stride,m.offset)
        if not consumer:raise RuntimeError('import front P2 fd into back graph')
        bind(back,dst,consumer,'bind back P2 alias')
        residual_a=query(back,back.inputs['residual_p2'].index,8)
        if (tuple(residual_a.dims[:residual_a.n_dims])!=(1,160,160,1) or residual_a.type!=2
                or residual_a.fmt!=1 or residual_a.size_with_stride!=25600):
            raise ValueError('unsupported residual layout')
        residual_a.pass_through=1
        residual_mem=allocate(back,residual_a,residual_a.size_with_stride)
        bind(back,residual_a,residual_mem,'bind back residual')
        residual_dma=array(residual_mem)[:25600].reshape(160,160)
        heads={}; head_mems=[]
        for k,logical in front.outputs.items():
            if k=='p2_feature':continue
            a=query(front,logical.index,2);a.pass_through=0
            native=query(front,logical.index,9)
            memory=allocate(front,a,max(native.size_with_stride,a.size_with_stride))
            bind(front,a,memory,'bind logical NCHW head '+k)
            head_mems.append(memory)
            dims=tuple(a.dims[:a.n_dims]);heads[k]=array(memory)[:np.prod(dims)].reshape(dims)
    except BaseException:
        release()
        raise
    def infer():
        check(front.lib.rknn_run(front.ctx,None),'G0 front run')
        # Only the four detection heads have application-side CPU consumers.
        for mem in head_mems:
            check(front.lib.rknn_mem_sync(front.ctx,mem,2),'read logical head')
        return heads
    def suffix(results,residual):
        if results is not heads:raise ValueError('G0 bridge must consume its own latest front result')
        residual_dma[:]=g.lut[residual]
        check(back.lib.rknn_mem_sync(back.ctx,residual_mem,1),'submit residual')
        return {**back.infer(),**heads}
    previous_close=g.close
    def close():
        try:release()
        finally:previous_close()
    front.infer=infer;g.suffix=suffix;g.close=close
    g._bridge_p2=(producer,consumer)
    return g
