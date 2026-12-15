"""Summarize equal-source parity, coverage, and latency including the slowest refined frames."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ARMS=('original','external')
STAGES=('mpp_to_coarse_ms','queue_to_pull_ms','rgb_front_ms','rear_queue_ms','wait_residual_ms',
        'bridge_and_back_ms','back_run_ms','r0_queue_and_service_ms','motion_worker_start_ms',
        'prior_motion_overlap_ms','motion_gray_ms','lk_after_gray_ms','residual_ms','motion_owner_cpu_ms',
        'motion_ms','motion_owner_runqueue_ms','prior_coarse_overlap_ms','motion_dispatched_late_ms')

def stats(values):
    ordered=sorted(values)
    if not ordered:
        return None
    def pct(p):
        x=(len(ordered)-1)*p
        i=int(x)
        return ordered[i]+(x-i)*(ordered[min(i+1,len(ordered)-1)]-ordered[i])
    return dict(n=len(ordered),mean=round(mean(ordered),3),p50=round(pct(.5),3),
                p95=round(pct(.95),3),p99=round(pct(.99),3))

def describe(rows):
    actual=[r for r in rows if r['r0_boxes']]
    tail=sorted(actual,key=lambda r:-r['mpp_to_final_ms'])[:math.ceil(len(actual)/20)]
    def stages(sample):
        return {k:stats(r[k] for r in sample) for k in STAGES}
    return dict(published=len(rows),refined=len(actual),candidates=sum(r['r0_boxes'] for r in rows),
                coarse=stats(r['mpp_to_coarse_ms'] for r in rows),final=stats(r['mpp_to_final_ms'] for r in actual),
                stages=stages(rows),refined_stages=stages(actual),slow_stages=stages(tail),
                slowest_refined_mean=mean(r['mpp_to_final_ms'] for r in tail),
                slow_per_clip=dict(Counter(r['clip'] for r in tail)),
                slow_frames=[dict(clip=r['clip'],round=r['stage'],source=r['frame'],end_ms=r['mpp_to_final_ms']) for r in tail])

def diff_rows(a,b):
    return dict(common=len(a),coarse_different=sum(x['coarse_boxes']!=y['coarse_boxes'] for x,y in zip(a,b)),
                final_different=sum(x['detections']!=y['detections'] for x,y in zip(a,b)),
                differing_frames=[x['frame'] for x,y in zip(a,b) if x['detections']!=y['detections'] or x['coarse_boxes']!=y['coarse_boxes']])

def main():
    result={'fixed':{},'live_windows':{},'live':{},'paired':{},'clips':{},'rounds':{}}
    groups=defaultdict(list)
    common=defaultdict(list)
    common_pos=defaultdict(list)
    for clip in (1,4,15):
        for stage in ('fixed','live1','live2'):
            arms={}
            for arm in ARMS:
                file=HERE/'raw'/f'{stage}_{clip}_{arm}'/(('fixed' if stage=='fixed' else 'live')+'_1_1_2.json')
                d=json.loads(file.read_text())
                assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'])==(1,2,4,2)
                assert d['stats']['source_frames']==120 and d['stats']['frequency_hz']==[10**9,10**9],d['stats']['frequency_hz']
                assert d['model']=='PhaseP2_64_'+arm and d['full_motion_fast']
                src=[r['frame'] for r in d['frames']]
                assert src==sorted(set(src)) and all(r['pts']==d['source_times'][r['frame']-1][0] for r in d['frames'])
                prev=0
                for r in d['frames']:
                    r.update(stage=stage,clip=clip,prior_coarse_overlap_ms=max(0,min(r['rear_worker'],prev)-r['front_end'])/1e6,
                             motion_dispatched_late_ms=r['motion_worker_start_ms']-r['prior_motion_overlap_ms'])
                    prev=r['coarse']
                arms[arm]=d
                if stage!='fixed':
                    for group in ('all',clip,stage):
                        groups[group,arm].extend(d['frames'])
            a,b=[arms[k] for k in ARMS]
            assert a['source_reference_pts_ns']==b['source_reference_pts_ns']
            lookup=[{r['frame']:r for r in d['frames']} for d in (a,b)]
            ids=sorted(set(lookup[0])&set(lookup[1]))
            paired=[[lut[i] for i in ids] for lut in lookup]
            assert all(x['pts']==y['pts'] for x,y in zip(*paired))
            diff=diff_rows(*paired)
            if stage=='fixed':
                assert ids==list(range(1,121))
                diff['coarse_boxes']=sum(len(r['coarse_boxes']) for r in paired[0])
                diff['final_boxes']=sum(len(r['detections']) for r in paired[0])
                result['fixed'][clip]=diff
                continue
            key=f'{stage}_{clip}'
            result['live_windows'][key]=dict(comparison=diff)
            for arm,rs,other in zip(ARMS,paired,reversed(paired)):
                common[arm].extend(rs)
                common_pos[arm].extend(r for r,y in zip(rs,other) if r['r0_boxes'] and y['r0_boxes'])
                ds=describe(arms[arm]['frames'])
                result['live_windows'][key][arm]={k:ds[k] for k in ('published','refined','coarse','final')}
    for arm in ARMS:
        result['live'][arm]=describe(groups['all',arm])
        result['paired'][arm]=dict(coarse=stats(r['mpp_to_coarse_ms'] for r in common[arm]),
                                   final=stats(r['mpp_to_final_ms'] for r in common_pos[arm]),
                                   back_run=stats(r['back_run_ms'] for r in common[arm]))
        for group in (1,4,15,'live1','live2'):
            dest=result['clips'] if isinstance(group,int) else result['rounds']
            report=describe(groups[group,arm])
            dest.setdefault(group,{})[arm]={k:report[k] for k in ('coarse','final','published','refined','candidates')}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for name in ('fixed','paired','clips','rounds'):
        print(name,json.dumps(result[name],ensure_ascii=False))
    for arm in ARMS:
        d=result['live'][arm]
        print(arm,{k:d[k] for k in ('published','refined','candidates','coarse','final','slowest_refined_mean','slow_per_clip')})
        print({k:(v['mean'],d['slow_stages'][k]['mean']) for k,v in d['stages'].items()})

if __name__=='__main__':
    main()
