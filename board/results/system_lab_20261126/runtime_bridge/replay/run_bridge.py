"""Production 640 G0/E3 + dual R0 full-MOT A/B with an isolated native bridge candidate."""
import argparse
from contextlib import ExitStack, closing
import csv
import ctypes as C
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/'impl'),str(LAB/'front_focus'),str(LAB/'pipeline')]
from replay_front import TRACKER,WINDOWS,fused_prepare,online,realtime_640,replay,Sample,set_mask
from analyze_bridge import verify_fixed, analyze

CLIPS=('39','87','07')
HEADS=[f'{kind}_p{level}' for level in (2,3,4) for kind in ('reg','cls')]
WEIGHTS=LAB.parents[2]/'RK3588_640_G0_INT8_R0_weights_20261125'

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def setup(stack,arm):
    g=stack.enter_context(closing(replay.G0('sparse','dma')))
    g.prepare_rgb=partial(fused_prepare,g)
    for part in (g.front,g.back):set_mask(part,1)
    if arm=='p2neon':
        from panel import TimedSuffix,check_pack
        lib=C.CDLL(str(LAB/'pipeline/transpose.so'))
        func=lib.pack_p2_640
        func.argtypes=[C.c_void_p,C.c_void_p]
        func.restype=None
        check_pack(func)
        g.suffix=TimedSuffix(g,func,arm)
    elif arm=='nchw':
        sys.path.insert(0,str(HERE.parent/'nchw'))
        from input_format import install
        install(g)
    elif arm!='base':
        from bridge import install
        bound=install(g,arm)
        if bound is not g:raise ValueError('Bridge must install into the supplied G0 graph')
    g.suffix(g.prefix(replay.np.full((640,640,3),114,replay.np.uint8)),replay.np.zeros((160,160),replay.np.uint8))
    return g

def fixed_outputs(g):
    records=[]
    real=g.suffix
    def read(front,residual):
        tensors=real(front,residual)
        if sorted(tensors)!=sorted(HEADS):raise ValueError('Missing E3 logical heads')
        hashes={}
        for k in HEADS:
            x=tensors[k];c=64 if k.startswith('reg') else 1;s=640//(2**int(k[-1]))
            if x.shape!=(1,c,s,s) or x.dtype!=replay.np.int8 or not x.flags.c_contiguous:
                raise ValueError(f'Unexpected logical E3 head {k} {x.shape} {x.dtype}')
            hashes[k]=hashlib.sha256(memoryview(x)).hexdigest()
        records.append(hashes)
        return tensors
    return patch.object(g,'suffix',read),records

def run_window(g,refs,arm,phase,clip,n,dest,pos,hashes):
    fixed=phase=='fixed'
    video=TRACKER/'risk_ablation/video'/f'UAVSwarm-{clip}.mp4'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').is_file():raise FileExistsError(dest)
    os.environ['LK87_FALLBACK_AUDIT']=str(dest/'fallback.csv')
    with ExitStack() as s:
        s.enter_context(Sample(dest/'resources.csv'))
        split=s.enter_context(realtime_640(refs,parallel_rescue=True))
        if fixed:
            watch,rows=fixed_outputs(g)
            s.enter_context(watch)
        online.replay(g,refs,clip,dest,n,TRACKER/'cpp_640_ab/backend_protocol.json',source=video,
                      fixed=fixed,backend='cpp',r0_split_at=split)
    data=json.loads((dest/(clip+'.json')).read_bytes())
    assert data['f2'] is False and data['r0_masks']==[2,4] and data['g0_mask']==1
    assert data['source_frames']==n and data['r0_head_threads']==[1,1]
    if fixed:
        assert len(rows)==n==len(data['frames'])
        with (dest/'heads.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['frame']+HEADS);w.writeheader()
            for i,(r,h) in enumerate(zip(data['frames'],rows),1):
                assert r['frame']==i
                w.writerow(dict(frame=i,**h))
    write(dest/'done.json',dict(phase=phase,clip=clip,arm=arm,source_sha256=digest(video),
        frames=len(data['frames']),source_frames=n,position=pos,models=hashes,depth=3,g0_mask=1,
        cpu_clock_ticks_per_second=os.sysconf('SC_CLK_TCK')))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate',required=True,help='Arm accepted by bridge.install or p2neon')
    p.add_argument('--out',type=Path,default=HERE/'raw')
    p.add_argument('--live-rounds',type=int,default=2)
    args=p.parse_args()
    alt=args.candidate
    if alt=='base' or not re.fullmatch('[a-zA-Z0-9_-]+',alt):p.error('Invalid candidate name')
    if args.live_rounds<2:p.error('A/B requires at least two counterbalanced live rounds')
    args.out=args.out.resolve()
    if args.out.exists():raise FileExistsError(f'Choose a fresh output directory: {args.out}')
    replay.cv2.setNumThreads(4);os.environ['LK_STRIPE_FIRST_REFRESH']='1'
    files=['g0/late_front.rknn','g0/late_back.rknn','g0/decoder.onnx']
    hashes={f:digest(WEIGHTS/f) for f in files}
    with ExitStack() as s:
        graphs={a:setup(s,a) for a in ('base',alt)}
        refs=[s.enter_context(closing(replay.Refiner(mask,1,True,True))) for mask in (2,4)]
        args.out.mkdir(parents=True)
        phases=['fixed']+[f'live{i}' for i in range(1,args.live_rounds+1)]
        for ip,phase in enumerate(phases):
            for j,clip in enumerate(CLIPS):
                order=['base',alt]
                if (ip+j)%2:order.reverse()
                for pos,arm in enumerate(order):
                    print(phase,clip,arm,flush=True)
                    run_window(graphs[arm],refs,arm,phase,clip,WINDOWS[clip],args.out/phase/clip/arm,pos,hashes)
            if phase=='fixed':
                fixed=verify_fixed(args.out,alt)
                write(args.out/'fixed.json',fixed)
                if not all(v['passed'] for v in fixed.values()):
                    raise RuntimeError('Fixed-output checks failed, see fixed.json')
    analyze(args.out,alt,args.live_rounds)

if __name__=='__main__':main()
