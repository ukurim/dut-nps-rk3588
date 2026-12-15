"""NPS original H.264/MP4 replay on MPP/RGA with frame-ordered motion and a single independent R0 worker."""
import argparse
import csv
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
import ctypes as C
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import monotonic_ns as now
import numpy as np
import cv2

from nps_sample import HERE, FullMotion, R0, geo_for, nms, native_boxes, SCORE, distribution, open_nps_graph
from replay import Board
from source_window import prefix_pts, validate_window, PTS_TOLERANCE_NS

def video_info(path):
    z=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=codec_name,codec_tag_string,width,height,avg_frame_rate,r_frame_rate,nb_frames,start_time,duration',
        '-of','json',str(path)])
    result=json.loads(z)['streams'][0]
    if result['codec_name'] not in ('h264','mpeg4'): raise ValueError(f'Unsupported MPP stream: {result}')
    return result

def setup_frequencies():
    p=Path('/sys/class/devfreq/fdab0000.npu/cur_freq')
    return int(p.read_text().strip()) if p.exists() else None

def setup_motion(codec):
    for e in ('LK87_SKIP_GRID','LK87_PAIR_FALLBACK','LK87_STRIPE_RESCUE','LK_OVERLAP_FULL_PYRAMID',
              'LK_RESCUE_OWN_LANES','LK_RESCUE_BIG','LK_STRIPE_FIRST_REFRESH'):
        os.environ[e]='1'
    if os.environ.get('NPS_CPU_AFFINITY')!='uavswarm':
        os.sched_setaffinity(0,{4,5,6,7})
    cv2.setNumThreads(int(os.environ.get('NPS_OPENCV_THREADS','4')))
    Board.capture_library=(HERE/'capture_mpeg4.so' if codec=='mpeg4' else HERE.parent/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so')
    if not Board.capture_library.exists(): raise FileNotFoundError(Board.capture_library)

def first_stage(g, motion, pool, rgb):
    start=now()
    ready=Future(); traces=[]
    motion_job=pool.submit(motion.step,rgb,ready,traces)
    front=g.prefix(rgb)
    front_end=now()
    return (start,ready,traces,motion_job,front,front_end)

def detect(g,stage):
    start,ready,traces,motion_job,front,front_end=stage
    if motion_job.done() and not ready.done():motion_job.result()
    _,plane,lk_start,lk_end=ready.result()
    join=now()
    heads=g.suffix(front,plane)
    back_end=now()
    boxes=nms(g.decoder.run(None,heads)[0],conf=SCORE,iou=.7)
    coarse=now()
    info=g.timings[-1]
    row=dict(rgb_start=start,coarse=coarse,front_end=front_end,join=join,back_end=back_end,
             rgb_front_ms=(front_end-start)/1e6,wait_residual_ms=(join-front_end)/1e6,
             bridge_and_back_ms=(back_end-join)/1e6,decode_ms=(coarse-back_end)/1e6,lk_start=lk_start,lk_end=lk_end,
             gray_ready=ready.gray_ready,
             front_run_ms=(info['front_run_end']-info['front_run_start'])/1e6,
             back_run_ms=(info['back_run_end']-info['back_run_start'])/1e6)
    if 'motion_encoder' in info:
        for label in ('motion_encoder','p2_run','p34_run'):
            times=info[label];row[label+'_ms']=(times[1]-times[0])/1e6
        row['parallel_head_overlap_ms']=info['parallel_us']/1000
    return boxes,row

def refine_frame(r0,rgb,geo,boxes,row):
    start=now()
    boxes=boxes.copy()
    if len(boxes):
        valid,parts=r0.refine(rgb,boxes[:32],geo)
        boxes[:len(valid)]=valid
    else: parts=[]
    final=native_boxes(boxes,geo,SCORE)
    end=now()
    row.update(r0_start=start,final=end,boxes=len(boxes),r0_boxes=len(parts),detections=final,
               crop_ms=sum(part['crop_ms'] for part in parts),r0_npu_ms=sum(part['backbone_ms'] for part in parts),
               r0_head_ms=sum(part['head_decode_ms'] for part in parts),r0_queue_ms=(start-row['coarse'])/1e6,
               r0_service_ms=(end-start)/1e6,r0_queue_and_service_ms=(end-row['coarse'])/1e6,
               mpp_to_coarse_ms=(row['coarse']-row['ingress'])/1e6,mpp_to_final_ms=(end-row['ingress'])/1e6,
               pull_to_coarse_ms=(row['coarse']-row['pulled'])/1e6,pull_to_final_ms=(end-row['pulled'])/1e6)
    return row

def settle_motion(job,traces,row):
    job.result()
    trace=traces[0]
    ms=lambda a,b:(b-a)/1e6
    marks=list(trace.residual_marks)
    row.update(lk_after_gray_ms=ms(row['gray_ready'],trace.affine_ready),residual_ms=ms(trace.residual_start,trace.residual_done),
               diff_mask_ms=ms(marks[0],marks[4]),blur_ms=ms(marks[4],marks[5]),resize_ms=ms(marks[5],marks[6]),
               motion_ms=ms(row['lk_start'],row['lk_end']),lk_inliers=trace.inliers)

def serial_g0_window(stack,g,r0,path,count,phase,fast,expected_pts):
    sourcefreq=setup_frequencies()
    cap=stack.enter_context(closing(Board(cv_threads=4,overlap_corners=True,lk_input='rgb')))
    motion=stack.enter_context(closing(FullMotion(True,fast)))
    motion_pool=stack.enter_context(ThreadPoolExecutor(1))
    r0_pool=stack.enter_context(ThreadPoolExecutor(1))
    slots=deque();rows=[]
    cap.call('mot_start_window',cap.capture,bytes(path),count,int(phase=='live'))
    index=0
    while len(rows)<count:
        if len(slots)==3:slots.popleft().result()
        try: rgb,(pts,ingress,decoded,pulled)=cap.pull(index%3)
        except RuntimeError as exc:
            if 'MPP stream ended before requested prefix' not in str(exc):raise
            break
        if pts > expected_pts[-1] + PTS_TOLERANCE_NS:break
        if rows and pts<=rows[-1]['pts']:raise ValueError(f'PTS order {pts} {rows[-1]["pts"]}')
        if not rows: geo=geo_for(rgb)
        stage=first_stage(g,motion,motion_pool,rgb)
        boxes,row=detect(g,stage)
        row.update(pts=pts,ingress=ingress,decoded=decoded,pulled=pulled,queue_to_pull_ms=(pulled-decoded)/1e6,
                   decode_mpp_ms=(decoded-ingress)/1e6,rga_ms=(row['rgb_start']-pulled)/1e6)
        slots.append(r0_pool.submit(refine_frame,r0,rgb,geo,boxes,row))
        # Current affine/residual was returned early. Next motion sample remains ordered in its worker.
        rows.append(row)
        row['_motion']=(stage[3],stage[2])
        index+=1
        if abs(pts - expected_pts[-1]) <= PTS_TOLERANCE_NS:break
    for job in slots:job.result()
    for row in rows:
        job,traces=row.pop('_motion');settle_motion(job,traces,row)
    stamps=np.empty((count,4),np.int64)
    cap.call('mot_window_times',cap.capture,count,stamps.ctypes.data)
    validate_window(rows,stamps,expected_pts,phase=='fixed')
    return rows,stamps.tolist(),[sourcefreq,setup_frequencies()]

def main(graph_factory=open_nps_graph,refiner_factory=R0,model_name="LateBoth64"):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input',type=Path,required=True); cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--frames',type=int,default=120)
    cli.add_argument('--masks',nargs='+',default=['1,1','1,2','3,3'])
    cli.add_argument('--phases',nargs='+',choices=('fixed','live'),default=['fixed','live'])
    cli.add_argument('--rounds',type=int,default=1)
    cli.add_argument('--classic-residual',action='store_true')
    cli.add_argument('--split',action='store_true',help='Independent motion encoder with two parallel detection graphs on cores 0,1')
    cli.add_argument('--serial-split',action='store_true',help='Same split graphs executed one after another')
    cli.add_argument('--cross',action='store_true',help='Submit the next RGB front independently of the ordered rear and R0 workers')
    cli.add_argument('--inflight',type=int,choices=(2,3),help='Independent G0 frame slots for --cross (default 3)')
    cli.add_argument('--prioritize-current',action='store_true',help='Wait for the preceding P2 submission before pulling the next latest frame')
    args=cli.parse_args();path=args.input.resolve()
    if model_name!="LateBoth64" and (args.split or args.serial_split): cli.error("--split is specific to the LateBoth64 P2/P3/P4 backend")
    if args.serial_split and (args.split or args.cross): cli.error('--serial-split requires the serial frame scheduler')
    if args.inflight is not None and not args.cross: cli.error('--inflight applies to --cross')
    if args.prioritize_current and not (args.split and args.cross and args.inflight==2):
        cli.error('--prioritize-current requires --split --cross --inflight 2')
    if not 1<=args.frames or args.rounds<1:raise ValueError('window size')
    meta=video_info(path);args.out.mkdir(exist_ok=True,parents=True);setup_motion(meta['codec_name'])
    expected_pts=prefix_pts(path,args.frames)
    results={}
    for rnd in range(args.rounds):
        for pnum,phase in enumerate(args.phases):
            for arm in args.masks[::1 if (rnd+pnum)%2==0 else -1]:
                stem=f'{phase}_{rnd+1}_{arm.replace(",","_")}'
                dest=args.out/(stem+'.json')
                if dest.exists():raise FileExistsError(dest)
                fm,bm=map(int,arm.split(','))
                with ExitStack() as stk:
                    slots=(args.inflight or 3) if args.cross else 1
                    graphs=[graph_factory(stk,fm,bm) for _ in range(slots)]
                    if args.split or args.serial_split:
                        from partition.split_runtime import SplitBackend
                        dummy=np.full((640,640,3),114,np.uint8)
                        plane=np.zeros((640,640),np.uint8)
                        for g in graphs:
                            split=SplitBackend(stk,g,concurrent=args.split)
                            g.suffix=split.run
                            g.suffix(g.prefix(dummy),plane)
                    r0=refiner_factory(stk)
                    # Warm each model before starting the capture clock.
                    dummy=np.zeros((640,640,3),np.uint8)
                    r0.refine(dummy,np.array([[288,288,304,304,.5,0]],dtype=np.float32),geo_for(dummy))
                    with ExitStack() as window:
                        if args.cross:
                            from cross_pipeline import cross_window
                            rows,stamps,freq=cross_window(window,graphs,r0,path,args.frames,phase,not args.classic_residual,
                                expected_pts=expected_pts,first_stage=first_stage,detect=detect,refine_frame=refine_frame,settle_motion=settle_motion,frequency=setup_frequencies,
                                prioritize_current=args.prioritize_current)
                        else:
                            rows,stamps,freq=serial_g0_window(window,graphs[0],r0,path,args.frames,phase,not args.classic_residual,expected_pts)
                summary={k:distribution([r[k] for r in rows]) for k in rows[0] if k.endswith('_ms')}
                actual=[r for r in rows if r['r0_boxes']]
                stats=dict(source_frames=args.frames,outputs=len(rows),drops=args.frames-len(rows),eligible_boxes=sum(r['r0_boxes'] for r in rows),
                         box_histogram=dict(Counter(r['r0_boxes'] for r in rows)),frame_ids=[r['frame'] for r in rows],
                         frequency_hz=freq,ms=summary,actual_refined_frames=len(actual),
                         mpp_to_actual_refined_ms=distribution([r['mpp_to_final_ms'] for r in actual]) if actual else None,
                         source_pts_fps=(len(stamps)-1)*1e9/(stamps[-1][0]-stamps[0][0]) if len(stamps)>1 else None)
                result=dict(model=model_name,mp4=str(path),source_meta=meta,nps_score=SCORE,r0_mask=4,front_mask=fm,back_mask=bm,
                            split_backend='parallel' if args.split else 'serial' if args.serial_split else 'monolithic',
                            split_core_masks=({'motion_encoder':2,'p2':1,'p34':2} if args.split or args.serial_split else None),
                            capture_library=str(Board.capture_library),cross_frame=bool(args.cross),g0_context_pairs=slots,
                            cross_inflight=slots if args.cross else None,prioritize_current=args.prioritize_current,
                            full_motion_fast=not args.classic_residual,scope='MPP in to frame results including R0 as applicable; no MOT',
                            phase=phase,stats=stats,frames=rows,source_times=stamps,source_reference_pts_ns=expected_pts)
                dest.write_text(json.dumps(result,allow_nan=False)+'\n')
                results[stem]=stats
                print(stem, 'outputs',len(rows),'boxes',stats['box_histogram'],'coarse',summary['mpp_to_coarse_ms'],
                      'final',summary['mpp_to_final_ms'],flush=True)
    (args.out/'video_results.json').write_text(json.dumps(dict(video=meta,windows=results),indent=2)+'\n')
if __name__=='__main__':main()
