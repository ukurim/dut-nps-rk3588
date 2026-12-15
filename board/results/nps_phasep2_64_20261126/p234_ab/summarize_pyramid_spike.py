"""Locate each slow OpenCV pyramid call on the frame and summarize task/owner time."""
from collections import defaultdict
import csv
import json
from pathlib import Path

from summarize import stats

HERE=Path(__file__).resolve().parent

def summarize(allow_partial=False,nested=False):
    counts=[]
    pyramids=[]
    spikes=[]
    windows=((1,1,309),(2,1,309),(3,4,240),(4,1,309),(5,1,309),(6,4,240))
    for rd,clip,expected in windows[:4] if nested else windows:
        folder=HERE/('pyramid_spike_nested' if nested else 'pyramid_spike')/f'{rd}_{clip}'
        if not (folder/'video_results.json').exists() and allow_partial:
            continue
        doc=json.loads((folder/'live_1_1_2.json').read_text())
        assert doc['phase']=='live' and doc['model']=='nps_p234_schedule_p34_on_r0'
        assert doc['stats']['source_frames']==expected and doc['stats']['frequency_hz']==[10**9,10**9]
        frames=doc['frames']
        counts.append(dict(round=rd,clip=clip,source_frames=expected,published=len(frames)))
        for row in frames:
            pyramids.append((row['motion_native_times']['pyramid_end']-row['gray_ready'])/1e6)
        events=defaultdict(list)
        trace=folder/'operations.csv'
        if trace.exists():
            with trace.open() as f:
                for begin,end,_,op,rows,a,b,cpu,voluntary,involuntary,calls,body_cpu,owner_cpu,max_wall,*bounds in csv.reader(f):
                    timing=dict()
                    if bounds and int(calls):
                        first,last=map(int,bounds)
                        assert int(a)<=first<=last<=int(b)
                        timing=dict(time_before_first_body_ms=(first-int(a))/1e6,
                                    time_after_last_body_ms=(int(b)-last)/1e6)
                    events[int(begin),int(end)].append(dict(operation=op,rows=int(rows),
                        wall_ms=(int(b)-int(a))/1e6,owner_cpu_ms=int(cpu)/1e6,
                        voluntary_context_switches=int(voluntary),involuntary_context_switches=int(involuntary),
                        body_calls=int(calls),all_body_cpu_ms=int(body_cpu)/1e6,
                        owner_body_cpu_ms=int(owner_cpu)/1e6,slowest_body_wall_ms=int(max_wall)/1e6,**timing))
        for (start,end),steps in events.items():
            hits=[(i,r) for i,r in enumerate(frames) if r['gray_ready']<=start<=end<=r['motion_native_times']['pyramid_end']]
            assert len(hits)==1 and len(steps)==15,(folder,start,len(hits),len(steps))
            i,row=hits[0]
            t=row['motion_native_times']
            next_frame=frames[i+1] if i+1<len(frames) else None
            spikes.append(dict(round=rd,clip=clip,frame=row['frame'],pts=row['pts'],
                pyramid_call_ms=(end-start)/1e6,gray_to_pyramid_ms=(t['pyramid_end']-row['gray_ready'])/1e6,
                inliers=t['inliers'],tracked=t['tracked_points'],corners_refreshed=bool(t['refreshed']),
                wait_residual_ms=row['wait_residual_ms'],mpp_to_coarse_ms=row['mpp_to_coarse_ms'],
                next_frame=None if next_frame is None else {k:next_frame[k] for k in
                    ('frame','rear_queue_ms','mpp_to_coarse_ms')},
                max_op=max(steps,key=lambda s:s['wall_ms']),operations=steps))
    spikes.sort(key=lambda r:-r['pyramid_call_ms'])
    return dict(windows=counts,gray_to_pyramid=stats(pyramids),spikes=spikes)

if __name__=='__main__':
    import sys
    partial='--partial' in sys.argv
    nested='--nested' in sys.argv
    result=summarize(partial,nested)
    if not partial:
        summary='pyramid_spike_nested_summary.json' if nested else 'pyramid_spike_summary.json'
        (HERE/summary).write_text(json.dumps(result,indent=2)+'\n')
    print('windows',len(result['windows']),'calls',len(result['spikes']),'gray_to_pyramid',result['gray_to_pyramid'])
    for spike in result['spikes'][:5]:
        print(spike['round'],spike['clip'],spike['frame'],round(spike['pyramid_call_ms'],2),spike['max_op'])
