"""Control only the front RKNN core mask while the production rear graph and both refiners run."""
import argparse
import csv
import hashlib
import json
import os
import sys
import threading
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/'pipeline'),str(RESULTS/'rgb_input_fusion_640')]
from run_panel import TRACKER, WINDOWS, fused_prepare, online, realtime_640, replay
from api_trace import api_trace
from telemetry import Sample

def hash_five(outputs):
    assert len(outputs)==5
    h=hashlib.sha256()
    for name,x in sorted(outputs.items()):
        assert x.flags.c_contiguous
        h.update(name.encode()+b'\0')
        h.update(str((x.shape,x.dtype.str)).encode()+b'\0')
        h.update(memoryview(x).cast('B'))
    return h.hexdigest()

def set_mask(obj,mask):
    rc=obj.lib.rknn_set_core_mask(obj.ctx,mask)
    if rc:
        raise RuntimeError(f'RKNN rejected mask {mask}: {rc}')

def dmc_samples(stop,path):
    # Separate process counters include the samplers in every arm; always use a little core.
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    node=Path('/sys/class/devfreq/dmc/cur_freq')
    with path.open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['ns','dmc_hz'])
        while not stop.is_set():
            writer.writerow([monotonic_ns(),int(node.read_text())])
            stop.wait(.10)

def csv_rows(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'raw')
    args=ap.parse_args()
    phases=('fixed','live1','live2','live3')
    clips=('39','87','07')
    masks=(1,3,7)
    replay.cv2.setNumThreads(4)
    os.environ['LK_STRIPE_FIRST_REFRESH']='1'
    protocol=TRACKER/'cpp_640_ab/backend_protocol.json'
    with ExitStack() as close:
        graph=close.enter_context(closing(replay.G0('sparse','dma')))
        refs=[close.enter_context(closing(replay.Refiner(mask,1,True,True))) for mask in (2,4)]
        graph.prepare_rgb=partial(fused_prepare,graph)
        set_mask(graph.back,1)
        graph.suffix(graph.prefix(replay.np.full((640,640,3),114,replay.np.uint8)),replay.np.zeros((160,160),replay.np.uint8))
        for i,phase in enumerate(phases):
            for j,clip in enumerate(clips):
                pivot=(i+j)%3
                order=masks[pivot:]+masks[:pivot]
                for position,mask in enumerate(order):
                    dest=args.out/phase/clip/f'm{mask}'
                    dest.mkdir(parents=True,exist_ok=True)
                    if (dest/'done.json').is_file():continue
                    set_mask(graph.front,mask)
                    os.environ['LK87_FALLBACK_AUDIT']=str(dest/'fallback.csv')
                    print(phase,clip,mask,flush=True)
                    calls,hashes=[],[]
                    def observe(feed,run=graph.front.run):
                        outputs=run(feed)
                        hashes.append(hash_five(outputs))
                        return outputs
                    fixed=phase=='fixed'
                    video=TRACKER/'risk_ablation/video'/f'UAVSwarm-{clip}.mp4'
                    stop=threading.Event()
                    monitor=threading.Thread(target=dmc_samples,args=(stop,dest/'dmc.csv'))
                    with ExitStack() as stack:
                        monitor.start()
                        stack.callback(monitor.join)
                        stack.callback(stop.set)
                        stack.enter_context(Sample(dest/'resources.csv'))
                        split=stack.enter_context(realtime_640(refs,parallel_rescue=True))
                        stack.enter_context(api_trace(graph.front,calls))
                        if fixed:
                            stack.enter_context(patch.object(graph.front,'run',observe))
                        online.replay(graph,refs,clip,dest,WINDOWS[clip],protocol,fixed=fixed,
                                      source=video,backend='cpp',r0_split_at=split)
                    path=dest/(clip+'.json')
                    rec=json.loads(path.read_bytes())
                    frames=rec['frames']
                    assert len(frames)==len(calls) and rec['r0_masks']==[2,4] and not rec['f2']
                    rec['g0_mask']={'front':mask,'back':1}
                    path.write_text(json.dumps(rec)+'\n')
                    csv_rows(dest/'front_api.csv',[dict(frame=r['frame'],**c) for r,c in zip(frames,calls)])
                    if fixed:
                        assert len(hashes)==len(frames)==WINDOWS[clip]
                        csv_rows(dest/'front_hashes.csv',[dict(frame=r['frame'],sha256=h) for r,h in zip(frames,hashes)])
                    meta=dict(clip=clip,phase=phase,front_mask=mask,back_mask=1,r0_masks=[2,4],position=position,
                              source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),source_frames=WINDOWS[clip],published=len(frames))
                    (dest/'done.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__': main()
