"""Score final boxes available at the deployment threshold, counting missed source frames as empty."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
NPS=HERE.parents[1]/'nps_single_r0_20261126'
sys.path.insert(0,str(NPS))
from summarize_runs import iou

def labels():
    gt=defaultdict(list)
    for clip in (1,4,15):
        with (NPS/'media'/f'Clip_{clip}_refined.txt').open() as f:
            for row in csv.reader(f):
                frame=int(row[0])
                if not 1<=frame<=120 or float(row[6])<=0:
                    continue
                x,y,w,h=map(float,row[2:6])
                gt[clip,frame].append((x,y,x+w,y+h))
    assert sum(map(len,gt.values()))==273
    return gt

def score(docs,gt):
    # Confidence ties follow source order, then the detector's row order within a frame.
    entries=[]
    total_gt=0
    source=0
    for run,clip,doc in sorted(docs,key=lambda item:item[:2]):
        ref=doc['source_reference_pts_ns']
        covered=set()
        for r in doc['frames']:
            frame=r['frame']
            assert frame not in covered and r['pts']==doc['source_times'][frame-1][0]
            covered.add(frame)
            for row in r['detections']:
                assert row['class_id']==0
                entries.append((row['score'],(run,clip,frame),row['xyxy']))
        source+=len(ref)
        total_gt+=sum(len(gt.get((clip,frame),())) for frame in range(1,len(ref)+1))
    entries.sort(key=lambda e:-e[0])
    aps=[]
    tp={}
    for j in range(10):
        threshold=(50+5*j)/100
        seen=defaultdict(set)
        matched=0
        precisions=[]
        recalls=[]
        for rank,(_,key,box) in enumerate(entries,1):
            truth=gt.get(key[1:],())
            candidates=[(iou(box,target),i) for i,target in enumerate(truth) if i not in seen[key]]
            if candidates:
                best,idx=max(candidates)
                if best>=threshold:
                    matched+=1
                    seen[key].add(idx)
            recalls.append(matched)
            precisions.append(matched/rank)
        # 101-point interpolation using integer recall thresholds.
        aps.append(100*sum(max((p for p,r in zip(precisions,recalls) if r*100>=q*total_gt),default=0)
                            for q in range(101))/101)
        tp[round(threshold*100)]=matched
    return dict(source_frames=source,ground_truth=total_gt,published_boxes=len(entries),
                tp50=tp[50],tp75=tp[75],precision50=100*tp[50]/len(entries) if entries else 0,
                recall50=100*tp[50]/total_gt,AP50_at_publish_threshold=aps[0],AP75_at_publish_threshold=aps[5],
                mAP50_95_at_publish_threshold=sum(aps)/10)
