"""PhaseP2 external gate bound to each in-flight context's own DMA buffer."""
import ctypes as C
from pathlib import Path
import numpy as np
from phase_graph import PhaseGraph, allocate, cap, dims, query, check

HERE = Path(__file__).resolve().parent

class ExternalGate:
    def bind_gate(self, stack):
        graph = self.back
        logical, = [a for a in graph.inputs if a.name.decode() == 'residual_present']
        attr = query(graph,logical.index,8)
        if attr.type != 1 or logical.n_elems != 1 or np.prod(dims(attr)) < 1:
            raise RuntimeError('Expected one logical FP16 gate')
        self.gate = allocate(graph,attr,cap(attr))
        stack.callback(self.release,graph,self.gate)
        C.memset(self.gate.contents.virt_addr,0,cap(attr))
        attr.pass_through = 1
        check(graph.lib.rknn_set_io_mem(graph.ctx,self.gate,C.byref(attr)),'bind gate')
        self.pack = C.CDLL(str(HERE/'pack.so')).pack_with_presence
        self.pack.argtypes = [C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p]
        self.pack.restype = None

    def pack_residual_input(self,plane):
        self.pack(plane.ctypes.data,self.res_mem.contents.virt_addr,self.lut.ctypes.data,
                  plane.size,self.gate.contents.virt_addr)
        check(self.back.lib.rknn_mem_sync(self.back.ctx,self.gate,1),'sync gate')

class GateGraph(ExternalGate, PhaseGraph):
    def __init__(self, stack, front_mask, back_mask):
        super().__init__(stack, front_mask, back_mask, back_path=HERE/'external_gate.rknn')
        self.bind_gate(stack)

def open_gate_graph(stack,front_mask,back_mask):
    graph = GateGraph(stack,front_mask,back_mask)
    graph.suffix(graph.prefix(np.full((640,640,3),114,np.uint8)),np.zeros((640,640),np.uint8))
    graph.timings.clear()
    return graph
