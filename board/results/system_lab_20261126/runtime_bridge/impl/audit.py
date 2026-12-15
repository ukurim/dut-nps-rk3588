"""Repeated construction/destruction and big-core timings with CPU placement at each rknn_run."""
import argparse
import csv
import ctypes as C
import gc
import json
import os
from pathlib import Path
from statistics import mean
from time import monotonic_ns
import numpy as np
from models import G0
from bridge import install
from raw import FIXTURES

CPU=C.CDLL(None).sched_getcpu
CPU.restype=C.c_int
CPU.argtypes=[]

def fds():
    # The /proc/self/fd directory is closed before reading entries, so the transient scanning fd is excluded.
    result={}
    for p in Path('/proc/self/fd').iterdir():
        try: result[p.name]=os.readlink(str(p))
        except FileNotFoundError: pass
    return result

def read_number(path):
    try:return int(Path(path).read_text().strip())
    except (OSError,ValueError):return None

def create(arm):
    g=G0('sparse','dma')
    try:return install(g,arm) if arm=='native_fd' else g
    except BaseException:g.close();raise

def trial(g,rgb,res):
    g.input_pixels[:]=rgb
    t0=monotonic_ns();front=g.front.run({'image':g.input_pixels});t1=monotonic_ns()
    outputs=g.suffix(front,res);t2=monotonic_ns()
    return outputs,(t0,t1,t2)

def fd_checks(fixtures):
    out=[]
    for j in range(8):
        arm=('base','native_fd')[j%2];gc.collect();before=fds()
        g=create(arm)
        try:
            pair=g._bridge_p2 if arm=='native_fd' else None
            info=None if not pair else [dict(fd=h.contents.fd,size=h.contents.size,inode=os.fstat(h.contents.fd).st_ino) for h in pair]
            trial(g,*fixtures[j%4]);opened=fds()
        finally:g.close()
        del g
        gc.collect();after=fds()
        out.append(dict(step=j,arm=arm,before=before,opened=opened,after=after,p2_handles=info))
    return out

def record_runs(part,side,spans):
    real=part.lib.rknn_run
    def traced(*args):
        cpu0=CPU();t0=monotonic_ns();rc=real(*args);t1=monotonic_ns();cpu1=CPU()
        spans[side]=(cpu0,cpu1,t0,t1)
        return rc
    part.lib.rknn_run=traced

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('big'));args=p.parse_args();dest=args.out
    dest.mkdir(exist_ok=True,parents=True);allowed=os.sched_getaffinity(0)
    with np.load(FIXTURES) as z:fixtures=[(z[f'rgb{i}'],z[f'res{i}']) for i in range(4)]
    life=fd_checks(fixtures)
    (dest/'fd_lifetime.json').write_text(json.dumps(life,indent=2)+'\n')
    print('fds before/open/after',[(r['arm'],len(r['before']),len(r['opened']),len(r['after'])) for r in life],flush=True)
    graphs={};spans={};rows=[]
    try:
        for arm in ('base','native_fd'):
            g=create(arm);graphs[arm]=g;spans[arm]={}
            for side in ('front','back'):record_runs(getattr(g,side),side,spans[arm])
        big=allowed.intersection(range(4,8))
        if not big:raise RuntimeError('no A76 available')
        os.sched_setaffinity(0,big)
        for rep in range(4):
            for arm in (('base','native_fd') if rep%2==0 else ('native_fd','base')):
                for j in range(28):
                    i=j%len(fixtures);heads,(t0,t1,t2)=trial(graphs[arm],*fixtures[i])
                    r=dict(rep=rep,arm=arm,j=j,i=i,warm=j<4,front=(t1-t0)/1e6,back=(t2-t1)/1e6,total=(t2-t0)/1e6)
                    for side,(cpu0,cpu1,start,end) in spans[arm].items():
                        r.update({side+'_cpu_start':cpu0,side+'_cpu_end':cpu1,side+'_run_ms':(end-start)/1e6,
                                  side+'_end_cpu_khz_after_frame':read_number(f'/sys/devices/system/cpu/cpu{cpu1}/cpufreq/scaling_cur_freq')})
                    r['npu_hz_after_frame']=read_number('/sys/class/devfreq/fdab0000.npu/cur_freq')
                    rows.append(r)
        with (dest/'timings.csv').open('w') as fp:
            w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        d={}
        for arm in graphs:
            ss=[r for r in rows if r['arm']==arm and not r['warm']]
            d[arm]={k:dict(mean=mean(r[k] for r in ss),p95=float(np.percentile([r[k] for r in ss],95))) for k in ('front','back','front_run_ms','back_run_ms','total')}
            d[arm]['cpus']=sorted({r[k] for r in ss for k in ('front_cpu_start','front_cpu_end','back_cpu_start','back_cpu_end')})
            d[arm]['npu_hz']=sorted({r['npu_hz_after_frame'] for r in ss})
        (dest/'summary.json').write_text(json.dumps(d,indent=2)+'\n');print(d)
    finally:
        os.sched_setaffinity(0,allowed)
        for g in reversed(list(graphs.values())):g.close()
if __name__=='__main__':main()
