"""Summarize MPP source clocks and delivered-frame latency under both video encodings."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from summarize_runs import compare, dist, iou

def read(phase, clip, arm, mode="raw"):
    file,=(HERE/mode/f'{phase}_{clip}_{arm}').glob(phase.rstrip("12")+'_1_*.json')
    data=json.loads(file.read_text())
    assert data['split_backend']=='parallel' and data['r0_mask']==4 and data['cross_frame']==(mode=='coverage')
    assert len(data['source_times'])==120 and len(data['frames'])==data['stats']['outputs']
    return data

def measures(windows):
    frames=[r for d in windows for r in d['frames']]
    positive=[r for r in frames if r['r0_boxes']]
    mpp=[(s[2]-s[1])/1e6 for d in windows for s in d['source_times']]
    # Skip the startup frame and the last frame which has no successor in the window.
    offsets=[(s[2]-following[1])/1e6 for d in windows for s,following in zip(d['source_times'][1:-1],d['source_times'][2:])]
    return dict(sources=len(mpp),delivered=len(frames),dropped=len(mpp)-len(frames),actual_r0_frames=len(positive),
                eligible_boxes=sum(r['r0_boxes'] for r in frames),source_mpp_ms=dist(mpp),before_next_packet=sum(x<0 for x in offsets),
                source_pairs=len(offsets),decode_minus_next_ingress_median_ms=round(statistics.median(offsets),3),
                actual_refined=dist(r['mpp_to_final_ms'] for r in positive),
                actual_refinement_service_and_wait=dist(r['r0_queue_and_service_ms'] for r in positive),
                frequency_hz=sorted({f for d in windows for f in d['stats']['frequency_hz']}),
                stages={k:dist(r[k] for r in frames) for k in ('decode_mpp_ms','queue_to_pull_ms','pull_to_coarse_ms',
                'mpp_to_coarse_ms','mpp_to_final_ms','rga_ms','rgb_front_ms','wait_residual_ms','bridge_and_back_ms')})

def matches(rows, gt, threshold):
    used=set()
    for det in sorted(rows,key=lambda r:-r['score']):
        scores=[(iou(det['xyxy'],box),i) for i,box in enumerate(gt) if i not in used]
        if scores:
            best,index=max(scores)
            if best>=threshold: used.add(index)
    return len(used)

def fixed_gt(clip, run):
    gt=defaultdict(list)
    with (HERE.parent/'media'/f'Clip_{clip}_refined.txt').open() as f:
        for row in csv.reader(f):
            frame=int(row[0]);x,y,w,h=map(float,row[2:6])
            if float(row[6])>0: gt[frame].append((x,y,x+w,y+h))
    vals=dict(ground_truth=0,outputs=0,tp50=0,tp75=0)
    for r in run['frames']:
        rows=r['detections']; boxes=gt[r['frame']]
        vals['ground_truth']+=len(boxes);vals['outputs']+=len(rows)
        vals['tp50']+=matches(rows,boxes,.5);vals['tp75']+=matches(rows,boxes,.75)
    return vals

def main():
    clips=(1,4,15)
    fixed={}; groups=defaultdict(list); common=defaultdict(list); positive=defaultdict(list)
    for clip in clips:
        fs={arm:read('fixed',clip,arm) for arm in ('mov','h264')}
        fixed[clip]={'paired':compare(fs['mov'],fs['h264']), 'gt':{arm:fixed_gt(clip,v) for arm,v in fs.items()}}
        for phase in ('live1','live2'):
            both={arm:read(phase,clip,arm) for arm in fs}
            assert both['mov']['source_reference_pts_ns']==both['h264']['source_reference_pts_ns']
            by_id={arm:{r['frame']:r for r in d['frames']} for arm,d in both.items()}
            for arm,d in both.items():
                for label in (str(clip),'all',phase):
                    groups[label,arm].append(d)
            for i in set(by_id['mov'])&set(by_id['h264']):
                rows={arm:table[i] for arm,table in by_id.items()}
                for arm,r in rows.items():
                    common[arm].append(r['mpp_to_coarse_ms'])
                    if all(z['r0_boxes'] for z in rows.values()):
                        positive[arm].append(r['mpp_to_final_ms'])
    result={'fixed':fixed,'live':{},'matched_live_source':{arm:{'mpp_to_coarse':dist(common[arm]),
            'mpp_to_actual_refined':dist(positive[arm])} for arm in common}}
    for (label,arm),windows in groups.items():
        result['live'].setdefault(label,{})[arm]=measures(windows)
    if (HERE/'coverage').exists():
        coverage={}
        for arm in ('mov','h264'):
            windows=[read(phase,clip,arm,'coverage') for phase in ('live1','live2') for clip in clips]
            coverage[arm]=measures(windows)
            assert all(d['cross_inflight']==2 for d in windows)
        result['coverage_live']=coverage
    (HERE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for arm,v in result['live']['all'].items():
        print(arm,v['delivered'],v['source_mpp_ms'],v['stages']['mpp_to_coarse_ms'],v['actual_refined'])
if __name__=='__main__':
    main()
