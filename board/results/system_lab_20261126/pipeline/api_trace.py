import csv
import ctypes as C
from contextlib import contextmanager
from time import monotonic_ns
from unittest.mock import patch

@contextmanager
def api_trace(graph, rows):
    """Time actual ctypes calls without patching the library binary or its global symbols."""
    lib=graph.lib
    first='rknn_mem_sync' if hasattr(graph,'memory') else 'rknn_inputs_set'
    class Traced:
        def __getattr__(self,name):
            return getattr(lib,name)
    proxy=Traced()
    def logged(name):
        real=getattr(lib,name)
        def call(*args):
            if name==first:
                rows.append({})
            a=monotonic_ns()
            status=real(*args)
            b=monotonic_ns()
            rows[-1][name]=(b-a)/1e6
            if name=='rknn_outputs_release' and status==0:
                us=C.c_int64()
                ok=lib.rknn_query(graph.ctx,4,C.byref(us),C.sizeof(us))
                rows[-1]['driver_run_ms']=us.value/1000 if ok==0 else None
            return status
        return call
    for name in (first,'rknn_run','rknn_outputs_get','rknn_outputs_release'):
        setattr(proxy,name,logged(name))
    with patch.object(graph,'lib',proxy):
        yield

def write_api(folder,frames,front,back):
    assert len(frames)==len(front)==len(back)
    with (folder/'api_calls.csv').open('w') as f:
        rows=[dict(frame=row['frame'],**{'front_'+k:v for k,v in a.items()},**{'back_'+k:v for k,v in b.items()}) for row,a,b in zip(frames,front,back)]
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
