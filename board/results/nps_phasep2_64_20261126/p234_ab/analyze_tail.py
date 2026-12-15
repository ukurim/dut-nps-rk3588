"""Attribute the earlier P234 and the current split P234 latency on aligned source PTS."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys

from summarize import CLIPS, LIVE_ROUNDS, load as archived_load, stats
from summarize_schedule import load as schedule_load

HERE=Path(__file__).resolve().parent
PATH=('decode_mpp_ms','queue_to_pull_ms','rga_ms','rgb_front_ms','rear_queue_ms',
      'wait_residual_ms','bridge_and_back_ms','decode_ms')
DETAIL=('front_run_ms','front_outside_run_ms','back_run_ms','r0_queue_and_service_ms','r0_npu_ms',
        'r0_queue_ms','motion_ms','motion_start_delay_ms','gray_ms','lk_after_gray_ms',
        'residual_ms','diff_mask_ms','blur_ms','resize_ms','wait_before_motion_ms','wait_gray_ms',
        'wait_lk_ms','wait_after_affine_ms','wait_to_wake_ms','rear_queue_prev_motion_ms',
        'rear_queue_prev_back_ms','rear_queue_prev_post_ms','rear_queue_other_ms',
        'mpp_to_coarse_ms','mpp_to_final_ms')
SPLIT=('motion_encoder_ms','p2_run_ms','p34_run_ms','parallel_head_overlap_ms')
CORE_TRACE=('p34_r0_api_overlap_ms','p34_after_p2')
ROUND_IDS=LIVE_ROUNDS

def overlap(a,b,c,d):
    return max(0,min(b,d)-max(a,c))

def derive(rows):
    rows=sorted(rows,key=lambda r:r['frame'])
    prev=None
    ready_r0=[]
    for r in rows:
        front,rear,join,ready=(r[k] for k in ('front_end','rear_worker','join','lk_end'))
        motion=r['lk_start']
        gray=r['gray_ready']
        affine=gray+round(r['lk_after_gray_ms']*1e6)
        assert front<=rear<=join and motion<=gray<=affine<=ready<=join
        r['gray_ms']=(gray-motion)/1e6
        r['motion_start_delay_ms']=(motion-r['rgb_start'])/1e6
        r['front_outside_run_ms']=r['rgb_front_ms']-r['front_run_ms']
        end=rear
        for label,next_end in zip(('wait_before_motion_ms','wait_gray_ms','wait_lk_ms','wait_after_affine_ms'),
                                  (motion,gray,affine,ready)):
            r[label]=max(0,next_end-end)/1e6
            end=max(end,next_end)
        r['wait_to_wake_ms']=(join-end)/1e6
        names=('rear_queue_prev_motion_ms','rear_queue_prev_back_ms','rear_queue_prev_post_ms')
        if prev is None:
            r.update(dict.fromkeys(names,0.))
        else:
            spans=('rear_worker','join','back_end','coarse')
            for label,a,b in zip(names,spans,spans[1:]):
                r[label]=overlap(front,rear,prev[a],prev[b])/1e6
        r['rear_queue_other_ms']=r['rear_queue_ms']-sum(r[k] for k in names)
        if 'p34_rknn_ns' in r:
            a,b=r['p34_rknn_ns']
            e=r['p2_rknn_ns'][1]
            assert join<=a<=b<=r['back_end'] and join<=e<=r['back_end']
            ready_r0=[(x,y) for x,y in ready_r0 if y>a]
            r['p34_r0_api_overlap_ms']=sum(overlap(a,b,x,y) for x,y in ready_r0)/1e6
            r['p34_after_p2']=int(b>e)
        ready_r0.extend(r.get('r0_rknn_ns',()))
        assert abs(sum(r[k] for k in PATH)-r['mpp_to_coarse_ms'])<1e-6
        assert abs(r['mpp_to_coarse_ms']+r['r0_queue_and_service_ms']-r['mpp_to_final_ms'])<1e-6
        prev=r

def collect(mode):
    arms=('p2','p234_whole') if mode=='old' else ('p2','p234_core2')
    results={arm:{} for arm in arms}
    if mode=='old':
        for rd in ROUND_IDS:
            for clip in CLIPS:
                for arm in arms:
                    d=archived_load('live',rd,clip,'p234' if arm=='p234_whole' else arm)
                    for r in d['frames']:
                        results[arm][rd,clip,r['pts']]=r
    else:
        for arm,schedule in zip(arms,('phase_p2','p34_on_r0')):
            results[arm]=schedule_load('live',ROUND_IDS,schedule,directory=HERE/'tail')
    for rows in results.values():
        for rd in ROUND_IDS:
            for clip in CLIPS:
                derive([r for k,r in rows.items() if k[:2]==(rd,clip)])
    return results

def describe(rows):
    if not rows:
        return {}
    keys=PATH+DETAIL+tuple(k for k in SPLIT+CORE_TRACE if k in rows[0])
    return {k:stats(r[k] for r in rows) for k in keys}

def attribute_delta(first,second,keys):
    a,b=([rows[k] for k in keys] for rows in (first,second))
    names=PATH+('r0_queue_and_service_ms',)
    return {stage:mean(y[stage]-x[stage] for x,y in zip(a,b)) for stage in names}

def collect_group(data,keys,metric):
    a,b=data
    result=dict(count=len(keys),arms=[describe([rows[k] for k in keys]) for rows in data])
    for name,lo,hi in [('p95_neighbors',.93,.97),('slowest_5pct',.95,1)]:
        slices=[]
        for rows in data:
            ordered=sorted(keys,key=lambda k:rows[k][metric])
            selected=ordered[math.ceil(lo*len(keys)):math.ceil(hi*len(keys))]
            frame_list=[rows[k] for k in selected]
            slices.append(dict(count=len(selected),stages=describe(frame_list),
                by_clip=dict(Counter(k[1] for k in selected)),
                paired_candidate_minus_baseline=attribute_delta(a,b,selected)))
        result[name]=slices
    return result

def report(mode):
    result=collect(mode)
    arms=tuple(result)
    data=tuple(result.values())
    a,b=data
    common=sorted(a.keys()&b.keys())
    pos=[k for k in common if a[k]['r0_boxes'] and b[k]['r0_boxes']]
    metrics=dict(arms=arms,source_frames=len(ROUND_IDS)*len(CLIPS)*120,published={k:len(v) for k,v in result.items()},
        coarse=collect_group(data,common,'mpp_to_coarse_ms'),
        refined=collect_group(data,pos,'mpp_to_final_ms'),
        by_clip={clip:[stats(r[k]['mpp_to_coarse_ms'] for k in common if k[1]==clip) for r in data] for clip in CLIPS},
        by_round={rd:[stats(r[k]['mpp_to_coarse_ms'] for k in common if k[0]==rd) for r in data] for rd in ROUND_IDS})
    metrics['slowest_p234_frames']=[]
    for k in sorted(common,key=lambda k:-b[k]['mpp_to_coarse_ms'])[:10]:
        row,base=b[k],a[k]
        keys=('frame','pts','mpp_to_coarse_ms',*PATH,
              'rear_queue_prev_motion_ms','rear_queue_prev_back_ms',
              'wait_lk_ms','wait_after_affine_ms',*SPLIT)
        metrics['slowest_p234_frames'].append(dict(round=k[0],clip=k[1],
            candidate={i:row[i] for i in keys if i in row},
            baseline={i:base[i] for i in keys if i in base}))
    (HERE/f'tail_{mode}_summary.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(mode,metrics['published'],len(common),len(pos))
    for group,metric in [('coarse','mpp_to_coarse_ms'),('refined','mpp_to_final_ms')]:
        print(group,[r[metric] for r in metrics[group]['arms']])

if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode not in ('old','new'):
            raise ValueError(mode)
        report(mode)
