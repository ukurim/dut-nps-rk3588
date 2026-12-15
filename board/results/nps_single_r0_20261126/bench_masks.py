"""Single-frame RKNN mask A/B on one frozen NPS input; isolated from video and R0."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
from time import monotonic_ns
import numpy as np
import cv2

from core_masks import HERE, open_nps_graph
from g0_pair import MODELS
import sys
sys.path.insert(0, str(MODELS.parent))
from motion import Motion, rgb_canvas, residual_canvas

CASES = [(1,1),(1,2),(1,3),(3,2),(3,3)]
FREQ = Path('/sys/class/devfreq/fdab0000.npu/cur_freq')

def inputs():
    photos = sorted((MODELS.parent/'example').glob('*.jpg'))
    if len(photos) != 2:
        raise ValueError(f'Expected the two adjacent NPS example frames, found {photos}')
    registration = Motion('lk')
    for pic in photos:
        bgr = cv2.imread(str(pic))
        _,geo = rgb_canvas(bgr)
        plane = np.rint(residual_canvas(registration.step(bgr),geo)*255).astype(np.uint8)
    if np.count_nonzero(plane) == 0:
        raise ValueError('Second example has a zero residual')
    return np.ascontiguousarray(bgr[:,:,::-1]), np.ascontiguousarray(plane), photos

def counters():
    """Map the same three SPIs as the existing RK3588 driver traces (142, 143, 144)."""
    lines=Path('/proc/interrupts').read_text().splitlines()
    cores={}
    n=len(lines[0].split())
    for line in lines[1:]:
        if 'fdab0000.npu' not in line: continue
        irq,rest=line.split(':',1)
        fields=rest.split()
        spi=int(fields[n+1])
        if spi not in (142,143,144): raise RuntimeError('unrecognized NPU IRQ '+line)
        cores[spi-142]=dict(irq=int(irq),count=sum(map(int,fields[:n])))
    if set(cores)!={0,1,2}:raise RuntimeError('three RK3588 NPU IRQ lines missing')
    return cores

def irq_probe(g,rgb,plane):
    before=counters()
    feat=g.prefix(rgb)
    mid=counters()
    g.suffix(feat,plane)
    after=counters()
    return dict(front=[mid[k]['count']-before[k]['count'] for k in range(3)],
                back=[after[k]['count']-mid[k]['count'] for k in range(3)],
                irq=[before[k]['irq'] for k in range(3)])

def trial(masks,rgb,plane,warm,measured,reference):
    with ExitStack() as stack:
        g=open_nps_graph(stack,*masks)
        rows=[]
        for n in range(warm+measured):
            start=monotonic_ns()
            feat=g.prefix(rgb)
            middle=monotonic_ns()
            heads=g.suffix(feat,plane)
            end=monotonic_ns()
            t=g.timings[-1]
            if n>=warm:
                rows.append(dict(iteration=n-warm,front_run=(t['front_run_end']-t['front_run_start'])/1e6,
                              back_run=(t['back_run_end']-t['back_run_start'])/1e6,
                              rgb_prepare_and_front=(middle-start)/1e6,bridge_and_back=(end-middle)/1e6,
                              serial_graphs=(end-start)/1e6,clock=int(FREQ.read_text())))
        if reference is None:
            reference={k:v.copy() for k,v in heads.items()}
        diff={}
        for k,v in heads.items():
            d=v.astype(np.float32)-reference[k].astype(np.float32)
            diff[k]=dict(elements=v.size, different=int(np.count_nonzero(d)),max_abs=float(np.abs(d).max()),
                         sha256=hashlib.sha256(memoryview(v)).hexdigest())
        irqs=[irq_probe(g,rgb,plane) for _ in range(3)]
        return dict(rows=rows,irqs=irqs,comparison=diff,mask_rc=[g.front.mask_rc,g.back.mask_rc]),reference

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE/'mask_ab.json')
    p.add_argument('--measure',type=int,default=10)
    p.add_argument('--warmup',type=int,default=3)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    cv2.setNumThreads(4)
    os.sched_setaffinity(0,{4,5,6,7})
    rgb,plane,photos=inputs()
    output={'input_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in photos},
            'rgb_sha256':hashlib.sha256(rgb).hexdigest(),'residual_sha256':hashlib.sha256(plane).hexdigest(),
            'residual_nonzero':int(np.count_nonzero(plane)),'cpu':sorted(os.sched_getaffinity(0)),
            'warmup':args.warmup,'measure':args.measure,'runs':[]}
    ref=None
    for index,order in enumerate((CASES,tuple(reversed(CASES)))):
        for pair in order:
            run={'round':index,'masks':pair}
            try:
                raw,ref=trial(pair,rgb,plane,args.warmup,args.measure,ref)
                run.update(raw)
            except (RuntimeError, ValueError) as e:
                if pair==(1,1):raise
                run['error']=str(e)
            output['runs'].append(run)
            print(pair,'error='+str(run.get('error')) if 'error' in run else
                  (round(np.mean([r['serial_graphs'] for r in run['rows']]),3),run['irqs'][0]),flush=True)
            args.out.write_text(json.dumps(output,indent=2)+'\n')
    summary={}
    for case in CASES:
        match=[r for r in output['runs'] if tuple(r['masks'])==case]
        rows=[s for r in match for s in r.get('rows',[])]
        irqs=[r for run in match for r in run.get('irqs',[])]
        stats={}
        for key in ('front_run','back_run','serial_graphs','rgb_prepare_and_front','bridge_and_back'):
            values=[r[key] for r in rows]
            if values:stats[key]={q:round(float(v),4) for q,v in [('mean',np.mean(values)),('p50',np.median(values)),('p95',np.percentile(values,95))]}
        summary[str(case)]=dict(n=len(rows),stats=stats,errors=[r['error'] for r in match if 'error' in r],
            clocks=sorted({s['clock'] for s in rows}),irq_patterns={k:sorted({tuple(probe[k]) for probe in irqs}) for k in ('front','back')},
            outputs_exact=bool(rows) and all(t['different']==0 for r in match for t in r.get('comparison',{}).values()))
    output['summary']=summary
    args.out.write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':main()
