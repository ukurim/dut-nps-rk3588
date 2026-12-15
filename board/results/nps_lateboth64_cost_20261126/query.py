"""List the logical and native model I/O before choosing the feature bridge."""
import ctypes as C
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = RESULTS.parents[1]
sys.path[:0] = [str(RESULTS/'g0_dual_r0_640'),str(RESULTS/'system_lab_20261126/runtime_bridge/impl')]
from models import CONTEXT, LIB, IOCount, check
from attrs import query, details

MODELS = ROOT/'RK3588_NPS_LateBoth64_AdaptedR0_20261126/models'

class Part:
    def __init__(self,path):
        self.ctx = CONTEXT()
        self.lib = C.CDLL(LIB)
        check(self.lib.rknn_init(C.byref(self.ctx), bytes(path), 0, 0, None), 'init '+str(path))
        try:
            check(self.lib.rknn_set_core_mask(self.ctx,1),'bind core0')
            count=IOCount()
            check(self.lib.rknn_query(self.ctx,0,C.byref(count),C.sizeof(count)),'query count')
            self.inputs = [query(self,i,1) for i in range(count.n_input)]
            self.outputs = [query(self,i,2) for i in range(count.n_output)]
        except BaseException:
            self.close()
            raise

    def close(self):
        check(self.lib.rknn_destroy(self.ctx),'destroy')

if __name__=='__main__':
    info={}
    for name in ['g0_front_int8','g0_back_fp16','g0_back_int8']:
        g=Part(MODELS/(name+'.rknn'))
        try:
            info[name] = {side:[{str(q):details(query(g,a.index,q)) for q in cmds} for a in aa]
                for side,aa,cmds in [('inputs',g.inputs,(1,8,10)),('outputs',g.outputs,(2,9,11))]}
        finally:
            g.close()
    (HERE/'tensor_attrs.json').write_text(json.dumps(info,indent=2)+'\n')
