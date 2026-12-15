"""Read per-operator hardware workload for the NPS FP16 back graph at masks 1 and 3."""
import argparse
from collections import defaultdict
import ctypes as C
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import re
import sys
import numpy as np
from unittest.mock import patch

from bench_masks import HERE, inputs
from core_masks import g0_pair
from query import LIB, CONTEXT, IOCount, query, check
from bench_split import Perf

def read_layers(stage, text):
    per=[]
    lines=text.splitlines()
    for line in lines:
        if 'Total Operator Elapsed Per Frame' in line:break
        fields=line.split()
        if not fields or not fields[0].isdigit():continue
        i=next(k for k,x in enumerate(fields) if re.fullmatch(r'\d+/\d+/\d+',x))
        load=next(x for x in fields[i+2:] if re.fullmatch(r'(?:[\d.]+%/){2}[\d.]+%',x))
        per.append(dict(idx=int(fields[0]),op=fields[1],target=fields[3],
                        name=fields[-1] if ':' in fields[-1] else '(unnamed)',
                        us=float(fields[i+1]),load=[float(x.strip('%')) for x in load.split('/')]))
    if not per:raise RuntimeError('Empty RKNN operator table '+stage)
    return per

def run_case(mask,round_,out,rgb,plane,all_rows):
    base=g0_pair.Part
    class MeasuredPart(base):
        def __init__(self,path):
            if path.stem=='g0_front_int8':
                super().__init__(path)
                return
            self.ctx=CONTEXT();self.lib=C.CDLL(LIB)
            check(self.lib.rknn_init(C.byref(self.ctx),bytes(path),0,8,None),'profiled backend')
            try:
                check(self.lib.rknn_set_core_mask(self.ctx,mask),'profile mask')
                n=IOCount()
                check(self.lib.rknn_query(self.ctx,0,C.byref(n),C.sizeof(n)),'io counts')
                self.inputs=[query(self,i,1) for i in range(n.n_input)]
                self.outputs=[query(self,i,2) for i in range(n.n_output)]
            except BaseException:
                self.close();raise
    with ExitStack() as s:
        with patch.object(g0_pair,'Part',MeasuredPart):graph=g0_pair.open_graph(s,'lateboth')
        features=graph.prefix(rgb)
        for i in range(5):
            graph.suffix(features,plane)
            if i<2:continue
            perf=Perf()
            check(graph.back.lib.rknn_query(graph.back.ctx,3,C.byref(perf),C.sizeof(perf)),'read perf detail')
            if not perf.perf_data or not 1<perf.data_len<16_000_000:raise RuntimeError('Missing report')
            text=C.string_at(perf.perf_data,perf.data_len).decode(errors='replace').strip('\0')
            tag=f'{mask}_{round_}_{i}'
            (out/f'{tag}.txt').write_text(text)
            for r in read_layers(tag,text):
                all_rows.append(dict(mask=mask,round=round_,frame=i,**r))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'mask_layers')
    args=parser.parse_args();out=args.out
    out.mkdir(exist_ok=False)
    rgb,plane,_=inputs()
    all_rows=[]
    for j,order in enumerate([(1,3),(3,1)]):
        for mask in order:run_case(mask,j,out,rgb,plane,all_rows)
    with (out/'rows.csv').open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=all_rows[0].keys());wr.writeheader();wr.writerows(all_rows)
    per=defaultdict(list)
    for r in all_rows:per[(r['mask'],r['idx'])].append(r)
    sums={1:defaultdict(float),3:defaultdict(float)}
    counts=defaultdict(int)
    for (m,i),items in sorted(per.items()):
        opposite=per[(3 if m==1 else 1,i)]
        assert len(items)==len(opposite)==6 and items[0]['name']==opposite[0]['name']
        dual=items if m==3 else opposite
        assert len({tuple(v['load']) for v in dual})==1
        category='cpu' if items[0]['target']=='CPU' else ('dual_core' if dual[0]['load'][1]>0 else 'single_or_io')
        sums[m][category]+=sum(v['us'] for v in items)/len(items)/1000
        if m==3:counts[category]+=1
    (out/'summary.json').write_text(json.dumps(dict(counts=counts,mean_ms=sums),indent=2)+'\n')

if __name__=='__main__':main()
