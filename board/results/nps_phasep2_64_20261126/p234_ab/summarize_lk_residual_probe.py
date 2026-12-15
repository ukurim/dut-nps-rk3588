"""Correlate probed OpenCV loops with LK and fast affine difference frame timestamps."""
import csv
import json
from pathlib import Path
import sys

from summarize import stats

HERE=Path(__file__).resolve().parent

def window(folder,rd,clip,count):
    d=json.loads((folder/'live_1_1_2.json').read_text())
    s=d['stats']
    assert d['model']=='nps_p234_schedule_p34_on_r0' and d['phase']=='live'
    assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'])==(1,2,4,2)
    assert s['frequency_hz']==[10**9,10**9] and s['source_frames']==count and d['full_motion_fast']
    rows=[]
    for i,r in enumerate(d['frames']):
        t=r['motion_native_times']
        marks=t['residual_marks']
        pyr,flow,selection,affine=(t[k] for k in ('pyramid_end','flow_end','selection_end','affine_ready'))
        assert r['gray_ready']<=pyr<=flow<=selection<=affine<=marks[0]<=marks[4]<=r['lk_end']
        assert r['pts']==d['source_times'][r['frame']-1][0]
        nxt=d['frames'][i+1] if i+1<len(d['frames']) else None
        rows.append(dict(round=rd,clip=clip,frame=r['frame'],pts=r['pts'],coarse_ms=r['mpp_to_coarse_ms'],
            wait_residual_ms=r['wait_residual_ms'],rear_queue_ms=r['rear_queue_ms'],
            pyramid_ms=(pyr-r['gray_ready'])/1e6,flow_ms=(flow-pyr)/1e6,difference_ms=(marks[4]-marks[0])/1e6,
            flow_ns=[pyr,flow],refit_ns=[selection,affine],difference_ns=[marks[0],marks[4]],
            fused_difference=marks[0]<marks[4] and len(set(marks[1:5]))==1,
            tracked=t['tracked_points'],inliers=t['inliers'],loops={'flow':[],'difference':[],'refit':[]},
            next_frame=None if nxt is None else {k:nxt[k] for k in ('frame','rear_queue_ms','mpp_to_coarse_ms')}))
    unmatched=0
    with (folder/'operations.csv').open() as f:
        for _,_,i,tag,n,a,b,cpu,vol,invol,calls,body_cpu,owner_body,body_max,first,last in csv.reader(f):
            a,b,n,first,last=map(int,(a,b,n,first,last))
            assert i=='0' and a<=first<=last<=b and int(calls)>0
            kinds=('flow','refit') if 'LKTrackerInvoker' in tag else ('difference',)
            match=[(r,k) for r in rows for k in kinds if
                   r[f'{k}_ns'][0]<=a<=b<=r[f'{k}_ns'][1] and (k!='difference' or r['fused_difference'])]
            if not match:
                unmatched+=1
                continue
            assert len(match)==1,(folder,tag,a,[(r['frame'],k) for r,k in match])
            r,k=match[0]
            r['loops'][k].append(dict(tag=tag,work_items=n,wall_ms=(b-a)/1e6,owner_cpu_ms=int(cpu)/1e6,
                owner_voluntary_switches=int(vol),owner_involuntary_switches=int(invol),body_calls=int(calls),
                total_body_cpu_ms=int(body_cpu)/1e6,owner_body_cpu_ms=int(owner_body)/1e6,
                longest_body_wall_ms=int(body_max)/1e6,before_first_body_ms=(first-a)/1e6,after_last_body_ms=(b-last)/1e6))
    return rows,unmatched

def summarize(partial=False):
    total=[]
    windows=[]
    for rd in (1,2,3):
        for clip,count in ((1,309),(4,240)):
            folder=HERE/'lk_residual_probe'/f'{rd}_{clip}'
            if partial and not (folder/'video_results.json').is_file():
                continue
            rows,unmatched=window(folder,rd,clip,count)
            total.extend(rows)
            windows.append(dict(round=rd,clip=clip,source_frames=count,published=len(rows),unmatched_loop_calls=unmatched))
    keys=('pyramid_ms','flow_ms','difference_ms','wait_residual_ms')
    result=dict(windows=windows,stages={k:stats(r[k] for r in total) for k in keys},
                fused_difference_frames=sum(r['fused_difference'] for r in total))
    for name in ('flow','difference'):
        samples=[(r,op) for r in total for op in r['loops'][name]]
        result[name]=dict(sampled_calls=len(samples),
            over_10ms=sum(r[f'{name}_ms']>10 for r in total),
            over_20ms=sum(r[f'{name}_ms']>20 for r in total),
            over_50ms=sum(r[f'{name}_ms']>50 for r in total),
            worst_frames=sorted(total,key=lambda r:-r[f'{name}_ms'])[:12],
            worst_calls=[dict(round=r['round'],clip=r['clip'],frame=r['frame'],**op)
                        for r,op in sorted(samples,key=lambda s:-s[1]['wall_ms'])[:12]])
    return result

if __name__=='__main__':
    partial='--partial' in sys.argv
    d=summarize(partial)
    if not partial:
        (HERE/'lk_residual_probe_summary.json').write_text(json.dumps(d,indent=2)+'\n')
    print('windows',len(d['windows']),'frames',sum(x['published'] for x in d['windows']),'fused',d['fused_difference_frames'])
    print(d['stages'])
    for name in ('flow','difference'):
        print(name,d[name]['sampled_calls'],d[name]['over_20ms'],d[name]['over_50ms'])
        for r in d[name]['worst_calls'][:3]:
            print({k:round(v,3) if isinstance(v,float) else v for k,v in r.items()})
