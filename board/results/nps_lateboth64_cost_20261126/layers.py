"""Time the shipped back graphs on core 0 and save RKNN's named operator rows.

The fixed synthetic tensors exercise the static graphs. Video-stage wall times
are measured separately by panel.py with profiling disabled.
"""
import ctypes as C
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'r0_gn_bn_probe'))
from bench import CONTEXT, IOCount, Input, Output, Perf, TensorAttr, Version, attr_dict, check

FREQ = Path('/sys/class/devfreq/fdab0000.npu/cur_freq')
OLD = ROOT/'RK3588_640_G0_INT8_R0_weights_20261125/g0/late_back.rknn'
NEW = ROOT/'RK3588_NPS_LateBoth64_AdaptedR0_20261126/models'
MODELS = {'current': OLD, 'mixed': NEW/'g0_back_fp16.rknn', 'all_int8': NEW/'g0_back_int8.rknn'}
DTYPES = {0:np.float32, 1:np.float16, 2:np.int8, 3:np.uint8}
OUT = HERE/'layers'
LIB = ROOT/'board/vendor_runtime/librknnrt.so'

def measure(arm, profile, repeat):
    lib = C.CDLL(str(LIB))
    ctx = CONTEXT()
    def query(cmd, obj):
        check(lib.rknn_query(ctx, cmd, C.byref(obj), C.sizeof(obj)), 'query '+str(cmd))
        return obj
    check(lib.rknn_init(C.byref(ctx), bytes(MODELS[arm]), 0, 8 if profile else 0, None), 'load')
    try:
        check(lib.rknn_set_core_mask(ctx, 1), 'bind')
        counts = query(0, IOCount())
        version = query(5, Version())
        inputs = [query(1, TensorAttr(index=i)) for i in range(counts.n_input)]
        outputs = [query(2, TensorAttr(index=i)) for i in range(counts.n_output)]
        rng = np.random.RandomState(261126)
        data = []
        for a in inputs:
            shape = tuple(a.dims[:a.n_dims])
            if a.type in (0,1):
                x = rng.uniform(-1., 1., shape).astype(DTYPES[a.type])
            else:
                x = rng.randint(-128,128,shape).astype(DTYPES[a.type])
            data.append(x)
        outs = [np.empty(tuple(a.dims[:a.n_dims]), DTYPES[a.type]) for a in outputs]
        di = (Input * len(inputs))(*[Input(index=a.index,buf=x.ctypes.data,size=x.nbytes,type=a.type,fmt=a.fmt)
                                      for a,x in zip(inputs,data)])
        do = (Output * len(outputs))(*[Output(index=a.index,want_float=0,is_prealloc=1,buf=x.ctypes.data,size=x.nbytes)
                                        for a,x in zip(outputs,outs)])
        tag = f'{arm}_{int(profile)}_{repeat}'
        records = []
        for frame in range(7):
            check(lib.rknn_inputs_set(ctx,len(di),di), 'set')
            start = perf_counter_ns()
            check(lib.rknn_run(ctx,None), 'run')
            end = perf_counter_ns()
            check(lib.rknn_outputs_get(ctx,len(do),do,None), 'read')
            stats = query(4,C.c_int64())
            if profile and frame >= 2:
                detail=query(3,Perf())
                if not detail.perf_data or not 0 < detail.data_len < 8_000_000:
                    raise ValueError('missing layer detail for '+arm)
                (OUT/f'{tag}_{frame}.txt').write_bytes(C.string_at(detail.perf_data,detail.data_len))
            check(lib.rknn_outputs_release(ctx,len(do),do), 'release')
            records.append(dict(frame=frame, warmup=frame<2, elapsed_us=(end-start)/1000, rk_us=stats.value,
                                clock_hz=int(FREQ.read_text())))
        (OUT/f'{tag}.json').write_text(json.dumps(dict(weights=str(MODELS[arm]),runtime=version.api_version.decode(),
            driver=version.drv_version.decode(),core=0,profile=profile,inputs=[attr_dict(a) for a in inputs],
            outputs=[attr_dict(a) for a in outputs],records=records),indent=2)+'\n')
    finally:
        check(lib.rknn_destroy(ctx), 'destroy')

def summarize():
    summary={}
    rows=[]
    for arm in MODELS:
        buckets=defaultdict(list)
        for p in sorted(OUT.glob(arm+'_1_*.txt')):
            seen=[]
            for line in p.read_text(errors='replace').splitlines():
                if 'Total Operator Elapsed Per Frame' in line:
                    break
                fields=line.split()
                if not fields or not fields[0].isdigit(): continue
                i=next((j for j,f in enumerate(fields) if re.fullmatch(r'\d+/\d+/\d+',f)),None)
                if i is None: raise ValueError(line)
                name=fields[-1] if ':' in fields[-1] else '(unnamed)'
                key=(int(fields[0]),name,fields[1],fields[3])
                buckets[key].append(float(fields[i+1])); seen.append(key)
            if not seen: raise ValueError('no operators: '+str(p))
        groups=defaultdict(float)
        for (idx,name,op,target),times in sorted(buckets.items()):
            if arm=='current':
                fusion=('/motion_branch/' in name or name=='Add:/Add')
            else:
                fusion='/fusion/' in name
            group='fusion' if fusion else 'other'
            avg=statistics.mean(times)/1000.
            groups[group]+=avg
            rows.append(dict(arm=arm,idx=idx,name=name,op=op,target=target,group=group,samples=len(times),mean_ms=avg))
        plain=[f for p in OUT.glob(arm+'_0_*.json') for f in json.loads(p.read_text())['records'] if not f['warmup']]
        summary[arm]=dict(profiled_group_ms=dict(groups),ordinary_run_ms=statistics.mean(f['elapsed_us'] for f in plain)/1000,
                          ordinary_n=len(plain),clock_hz=sorted(set(f['clock_hz'] for f in plain)))
    with (OUT/'operators.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for rep,order in enumerate([list(MODELS),list(reversed(MODELS))]):
        for prof in (False,True):
            for arm in order: measure(arm,prof,rep)
    summarize()
