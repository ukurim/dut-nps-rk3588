"""Isolated full-MOT replay panel, using production functions and the original three RGB slots."""
import argparse
import csv
import ctypes as C
import hashlib
import gc
import inspect
import json
import os
import sys
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch
from telemetry import Sample
from api_trace import api_trace, write_api

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
sys.path.insert(0,str(RESULTS/'rgb_input_fusion_640'))
from run_panel import TRACKER, WINDOWS, fused_prepare, online, realtime_640, replay

def runner(depth, threads):
    # Keep the archived implementation and Board class, including its in-context native library.
    # Fail closed if its slot reuse or backpressure logic changes.
    source = inspect.getsource(replay.run)
    needle = 'if len(held)==3:'
    assert source.count(needle)==1 and 'ordinal%3' in source and 1<=depth<=3
    body = source.replace(needle,'if len(held)==experiment_depth:')
    ns = dict(vars(replay),experiment_depth=depth)
    exec(compile(body,str(HERE/'<bounded replay>'),'exec'),ns)
    def call(*args,**kwargs):
        kwargs['cv_threads']=threads
        return ns['run'](*args,**kwargs)
    return call

def check_pack(neon):
    np=replay.np
    rng=np.random.default_rng(20261126)
    for size in (1,2,127,256):
        x=rng.integers(0,size,(1,24,160,160),dtype=np.uint8)
        out=np.empty((1,160,160,24),dtype=np.uint8)
        neon(x.ctypes.data,out.ctypes.data)
        np.testing.assert_array_equal(out,x.transpose(0,2,3,1))

class TimedSuffix:
    def __init__(self,g,vector,arm):
        self.g=g
        self.vector=vector
        self.fast=(arm=='p2neon')
        self.dst=replay.np.empty((1,160,160,24),replay.np.int8)
        self.stamps=[]
    def __call__(self,front,residual):
        x=front['p2_feature']
        start=monotonic_ns()
        if self.fast:
            assert x.shape==(1,24,160,160) and x.dtype==self.dst.dtype and x.flags.c_contiguous
            self.vector(x.ctypes.data,self.dst.ctypes.data)
            feature=self.dst
        else:
            feature=replay.np.ascontiguousarray(x.transpose(0,2,3,1))
        packed=monotonic_ns()
        plane=self.g.lut[residual].reshape(1,160,160,1)
        ready=monotonic_ns()
        back=self.g.back.run(dict(p2_feature=feature,residual_p2=plane))
        self.stamps.append((start,packed,ready,monotonic_ns()))
        return {**back,**{k:v for k,v in front.items() if k!='p2_feature'}}

def footprint():
    fields=Path('/proc/self/stat').read_text().split(') ')[1].split()
    return dict(rss_kib=int(fields[21])*os.sysconf('SC_PAGE_SIZE')//1024,
                fds=len(os.listdir('/proc/self/fd')),threads=int(fields[17]))

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--suite',choices=['panel','screen','memory','api','queue','archive39','depthcheck','smoke'],default='panel')
    args.add_argument('--out',type=Path,default=HERE/'raw')
    options=args.parse_args()
    vector=C.CDLL(str(HERE/'transpose.so')).pack_p2_640
    vector.argtypes=[C.c_void_p,C.c_void_p]
    vector.restype=None
    check_pack(vector)
    os.environ['LK_STRIPE_FIRST_REFRESH']='1'
    replay.cv2.setNumThreads(4)
    cases={'base':(3,4),'p2neon':(3,4),'depth1':(1,4),'depth2':(2,4),'cv2':(3,2),'cv1':(3,1),'g0mask7':(3,4),'queue2':(3,4),'queue4':(3,4)}
    if options.suite=='panel':
        phases=['fixed','live1','live2']
        windows=WINDOWS
        arms=['base','p2neon']
    elif options.suite=='screen':
        phases=['screen1','screen2']
        windows={k:WINDOWS[k] for k in ('39','87','07')}
        arms=['base','depth1','depth2','cv2','cv1','g0mask7']
    elif options.suite=='depthcheck':
        phases=['depthcheck1','depthcheck2']
        windows={k:WINDOWS[k] for k in ('39','87','07')}
        arms=['base','depth2']
    elif options.suite=='archive39':
        phases=['archive39a','archive39b']
        windows={'39':120}
        arms=['base']
    elif options.suite=='queue':
        phases=['queue1','queue2']
        windows={k:WINDOWS[k] for k in ('39','87')}
        arms=['base','queue2','queue4']
    elif options.suite=='api':
        phases=['api']
        windows={k:WINDOWS[k] for k in ('39','87','07')}
        arms=['base']
    elif options.suite=='memory':
        phases=['memory'+str(i) for i in range(1,9)]
        windows={'87':48}
        arms=['base']
    else:
        phases=['smoke']
        windows={'39':8}
        arms=['base','p2neon']
    with ExitStack() as s:
        g=s.enter_context(closing(replay.G0('sparse','dma')))
        refs=[s.enter_context(closing(replay.Refiner(mask,1,True,True))) for mask in (2,4)]
        g.prepare_rgb=partial(fused_prepare,g)
        g.suffix(g.prefix(replay.np.full((640,640,3),114,replay.np.uint8)),replay.np.zeros((160,160),replay.np.uint8))
        for rep,phase in enumerate(phases):
            for j,(clip,n) in enumerate(windows.items()):
                active=arms+['g0mask7'] if phase=='fixed' and clip in ('39','87','07') else arms
                order=active[:] if (j+rep)%2==0 else active[::-1]
                if len(order)>2:
                    rotate=j%len(order)
                    order=order[rotate:]+order[:rotate]
                for arm in order:
                    folder=options.out/phase/clip/arm
                    folder.mkdir(exist_ok=True,parents=True)
                    if (folder/'done.json').exists():
                        continue
                    depth,threads=cases[arm]
                    os.environ['LK87_FALLBACK_AUDIT']=str(folder/'fallback.csv')
                    suffix=TimedSuffix(g,vector,arm)
                    print(phase,clip,arm,flush=True)
                    g0_mask=7 if arm=='g0mask7' else 1
                    for part in (g.front,g.back):
                        if part.lib.rknn_set_core_mask(part.ctx,g0_mask)!=0:
                            raise RuntimeError(f'Unsupported G0 core mask {g0_mask}')
                    queue_depth={'queue2':2,'queue4':4}.get(arm,1)
                    if options.suite=='queue':
                        os.environ['MOT_LAB_APPSINK_DEPTH']=str(queue_depth)
                        os.environ['MOT_LAB_QUEUE_LOG']=str(folder/'queue.csv')
                    video=TRACKER/'risk_ablation/video'/('UAVSwarm-'+clip+'.mp4')
                    if options.suite=='archive39':
                        video=RESULTS/'p2_residual_quality_20261121/UAVSwarm-39.mp4'
                    before=footprint()
                    front_calls,back_calls=[],[]
                    with ExitStack() as taps, realtime_640(refs,parallel_rescue=True) as split, patch.object(online,'run',runner(depth,threads)), patch.object(g,'suffix',suffix), Sample(folder/'resources.csv'):
                        if options.suite=='api':
                            taps.enter_context(api_trace(g.front,front_calls))
                            taps.enter_context(api_trace(g.back,back_calls))
                        online.replay(g,refs,clip,folder,n,TRACKER/'cpp_640_ab/backend_protocol.json',source=video,fixed=phase=='fixed',backend='cpp',r0_split_at=split)
                    after=footprint()
                    data=json.loads((folder/(clip+'.json')).read_bytes())
                    if options.suite=='queue':
                        assert (folder/'queue.csv').read_text().splitlines()[1]==f'1,{queue_depth},1'
                    if options.suite=='api':
                        write_api(folder,data['frames'],front_calls,back_calls)
                    if g0_mask!=1:
                        # The archived recorder hardcodes its original mask. Save the mask actually set.
                        data['g0_mask']=g0_mask
                        (folder/(clip+'.json')).write_text(json.dumps(data))
                    assert len(data['frames'])==len(suffix.stamps) and data['f2'] is False
                    with (folder/'bridge.csv').open('w') as f:
                        w=csv.writer(f)
                        w.writerow(('frame','pack_start_ns','pack_end_ns','residual_ready_ns','back_return_ns'))
                        for row,ns in zip(data['frames'],suffix.stamps):
                            w.writerow((row['frame'],*ns))
                    source=Path(data['source'])
                    meta=dict(phase=phase,clip=clip,arm=arm,depth=depth,cv_threads=threads,
                              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),hz=os.sysconf('SC_CLK_TCK'),
                              frames=len(data['frames']),first_half_stripe=True,g0_mask=g0_mask,appsink_depth=queue_depth,before=before,after=after)
                    if options.suite=='memory':
                        smaps=Path('/proc/self/smaps_rollup').read_text()
                        meta['smaps_close_kib']={line.split(':')[0]:int(line.split()[1]) for line in smaps.splitlines() if line.startswith(('Anonymous:','Pss_Anon:','Pss_File:','Rss:','Private_Dirty:','Swap:'))}
                        if phase=='memory8':
                            meta['collected_objects']=gc.collect()
                            meta['after_gc']=footprint()
                            trim=C.CDLL(None).malloc_trim
                            trim.argtypes=[C.c_size_t]
                            meta['trim_return']=trim(0)
                            meta['after_trim']=footprint()
                    (folder/'done.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    main()
