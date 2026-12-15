"""Bind native FP16 rear outputs per frame slot and gather only the P2 cells the decoder reads."""
import ctypes as C
from pathlib import Path
from time import monotonic_ns as now

import numpy as np
from gate_graph import GateGraph
from phase_graph import allocate, array, cap, check, dims, query

HERE = Path(__file__).resolve().parent

class NativeHeads:
    def bind_heads(self, stack, levels):
        self.levels_to_gather = tuple(levels)
        self.head_mems = {}
        self.blocked = {}
        for out in self.back.outputs:
            name = out.name.decode()
            a = query(self.back, out.index, 9)
            shape = dims(a)
            channels = dims(out)[1]
            side = 640 >> int(name[-1])
            if (a.type != 1 or a.fmt != 2 or len(shape) != 5 or shape[0] != 1
                    or shape[2:] != (side, side, 8) or shape[1]*8 < channels
                    or a.w_stride not in (0,side) or a.h_stride not in (0,side)
                    or cap(a) < 2*int(np.prod(shape))):
                raise ValueError((name, shape, a.fmt, a.type, cap(a)))
            m = allocate(self.back, a, cap(a))
            stack.callback(self.release, self.back, m)
            a.pass_through = 1
            check(self.back.lib.rknn_set_io_mem(self.back.ctx, m, C.byref(a)), 'bind ' + name)
            self.head_mems[name] = m
            self.blocked[name] = array(m)[:2 * int(np.prod(shape))].view(np.float16).reshape(shape)
        self.gather = C.CDLL(str(HERE/'gather.so')).gather_p2
        self.gather.argtypes = [C.c_void_p]*4 + [C.c_int]
        self.gather.restype = None
        self.gather_args = [
            (tuple(a[f'{kind}_p{level}'].ctypes.data
                   for a in (self.blocked,self.arrays) for kind in ('reg','cls')), (640 >> level)**2)
            for level in self.levels_to_gather
        ]

    def logical_head(self, name):
        # Dense reconstruction only for the fixed-frame verification.
        _,channels,h,w = self.arrays[name].shape
        v = self.blocked[name].transpose(0,1,4,2,3).reshape(1,-1,h,w)
        return v[:,:channels]

    def read_heads(self):
        b = self.back
        for name,mem in self.head_mems.items():
            check(b.lib.rknn_mem_sync(b.ctx,mem,2),'sync ' + name)
        for args,cells in self.gather_args:
            self.gather(*args,cells)

    def suffix(self, features, plane):
        if features is not self.features or plane.shape != (640,640) or plane.dtype != np.uint8 or not plane.flags.c_contiguous:
            raise ValueError('Unexpected PhaseP2 inputs')
        b = self.back
        t = self.t
        t['bridge_start'] = now()
        for src,dst,channels,cells,zp,scale in features:
            self.kernel.pack_feature(src.contents.virt_addr,dst.contents.virt_addr,channels,cells,zp,scale)
            check(b.lib.rknn_mem_sync(b.ctx,dst,1),'sync converted feature')
        t['features_done'] = now()
        self.pack_residual_input(plane)
        check(b.lib.rknn_mem_sync(b.ctx,self.res_mem,1),'sync residual')
        t['bridge_done'] = t['back_run_start'] = now()
        check(b.lib.rknn_run(b.ctx,None),'run rear')
        t['back_run_end'] = now()
        self.read_heads()
        t['back_read_end'] = now()
        self.timings.append(t)
        return self.arrays

class BoundHeads(NativeHeads, GateGraph):
    def __init__(self, stack, front_mask, back_mask):
        super().__init__(stack, front_mask, back_mask)
        self.bind_heads(stack, (2,))

def open_bound(stack, fm, bm):
    graph = BoundHeads(stack, fm, bm)
    graph.suffix(graph.prefix(np.full((640,640,3),114,np.uint8)),np.zeros((640,640),np.uint8))
    graph.timings.clear()
    return graph
