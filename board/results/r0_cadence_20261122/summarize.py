"""Score the first published box per detection and summarize the 30 Hz cadence trial."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'p2_residual_quality_20261121'))
from score import MANIFEST, SIZE_BANDS, frame_index, load_targets, measure

MODES=('sync_all','coarse','sync_alt','async_all','async_alt')
DIMS={'UAVSwarm-07':(448,280),'UAVSwarm-39':(1920,1080),'UAVSwarm-87':(1920,1080)}
EDGES=('x1','y1','x2','y2')


def read(filename):
    with (OUT/filename).open() as f:
        return list(csv.DictReader(f))


def stats(x):
    return {'mean':float(np.mean(x)),'p95':float(np.percentile(x,95))} if len(x) else None


def timing(traces,tasks,expected):
    due=sum(int(r['due']) for r in traces)
    queued=sum(int(r['queued']) for r in traces)
    completed=sum(int(r['candidates']) for r in tasks)
    assert queued==completed
    assert len({int(r['frame']) for r in traces})==len(traces)
    return {
        'input_frames':expected,
        'published_frames':len(traces),
        'skipped_frames':expected-len(traces),
        'r0_due_rows':due,
        'r0_completed_rows':completed,
        'r0_rejected_rows':due-queued,
        'r0_batches':len(tasks),
        'r0_batches_per_published_frame':len(tasks)/len(traces),
        'r0_rows_per_published_frame':completed/len(traces),
        'r0_cpu_worker_ms_per_published_frame':sum(float(r['worker_ms']) for r in tasks)/len(traces),
        'r0_cpu_worker_ms_per_batch':stats([float(r['worker_ms']) for r in tasks]),
        'r0_queue_ms':stats([float(r['queue_ms']) for r in tasks]),
        'eligible_rows':sum(int(r['eligible']) for r in traces),
        'carried_boxes':sum(int(r['carried']) for r in traces),
        'fresh_boxes':sum(int(r['fresh']) for r in traces),
        'eligible_fallback_coarse':sum(int(r['coarse_without_anchor']) for r in traces),
        'timing_ms':{k:stats([float(r[k]) for r in traces]) for k in
                     ('decoded_to_pull_ms','g0_ready_ms','association_ms','r0_wait_ms','publish_ms')},
    }


def quality_targets():
    raw=load_targets()
    targets={key:np.array(boxes,dtype=np.float64).reshape(-1,4) for key,boxes in raw.items()}
    sizes={}
    for key,boxes in targets.items():
        w,h=DIMS[key[0]]
        scale=640/max(w,h)
        sx=min(640,math.ceil(w*scale))/w
        sy=min(640,math.ceil(h*scale))/h
        extent=boxes[:,2:]-boxes[:,:2]
        sizes[key]=np.digitize(np.sqrt(extent[:,0]*sx*extent[:,1]*sy),[8.,16.])
    return targets,sizes


def load_fixed(mode,targets,reference):
    predictions={key:[] for key in targets}
    all_traces,all_jobs=[],[]
    parity=Counter()
    for seq in DIMS:
        prefix=f'{seq}_{mode}_fixed'
        traces=read(prefix+'.csv'); tasks=read(prefix+'.tasks'); boxes=read(prefix+'.boxes')
        by_frame={int(r['frame']):r for r in traces}
        assert [int(r['frame']) for r in traces]==list(range(1,121)), (mode,seq,len(traces))
        assoc={key:[] for key in predictions if key[0]==seq}
        sources={key:Counter() for key in assoc}
        for row in boxes:
            i=int(row['frame']); assert frame_index(row['pts_ns'])==i
            key=seq,i
            track=int(row['track_id']); anchor=int(row['anchor_frame']); source=row['source']
            assert (source=='C' and anchor==0) or (track>0 and ((source=='R' and anchor==i and mode.startswith('sync')) or
                                                               (source=='T' and 1<=i-anchor<=2)))
            score=float(row['score']); xyxy=[float(row[edge]) for edge in EDGES]
            predictions[key].append({'score':score,'xyxy':xyxy})
            assoc[key].append((track,score))
            sources[key][source]+=1
        for key,ids in assoc.items():
            tr=by_frame[key[1]]
            assert len(ids)==int(tr['detections']) and sources[key]['R']==int(tr['fresh']) and sources[key]['T']==int(tr['carried'])
            if mode=='sync_all': reference[key]=ids
            else: parity['frames_with_different_ids_or_scores']+=int(ids!=reference[key])
            predictions[key].sort(key=lambda row:-row['score'])
        assert sum(int(r['queued']) for r in traces)==sum(int(r['candidates']) for r in tasks)
        all_traces.extend({**r,'frame':120*list(DIMS).index(seq)+int(r['frame'])} for r in traces)
        all_jobs.extend(tasks)
    return predictions,timing(all_traces,all_jobs,360),dict(parity)


def main():
    targets,sizes=quality_targets()
    assert set(DIMS)==set(json.loads(MANIFEST.read_text())['desktop_benchmark_prefix'])
    data={
        'scope':'RK3588 Z1 640 INT8 and existing native BoT-SORT association (GMC disabled), RGA + CPU FP32 single-view R0, four threads. Cadence is per ID, restarts on a missing observation, and caps anchor at two source frames old.',
        'quality_inputs':'Three sets of identical 30 Hz H.264 frames, 120 per sequence. The appsink preserves every frame. AP compares first published boxes to dev12 GT without filtering unassociated detector rows.',
        'latency_input':'Separate 1080p30 real-time clip; latest-frame scheduling, PTS window [1,11). Publish timestamp precedes file output and async submission.',
        'fixed':{},'live':{},
    }
    reference={}
    for mode in MODES:
        boxes,cost,parity=load_fixed(mode,targets,reference)
        accuracy=measure(boxes,targets,sizes)
        data['fixed'][mode]={'cost':cost,'quality':accuracy,'association_delta_vs_full':parity}
        base=f'generic_{mode}_live'
        traces=[r for r in read(base+'.csv') if int(r['pts_ns'])>=1_000_000_000]
        pts_frames={int(r['frame']) for r in traces}
        tasks=[r for r in read(base+'.tasks') if int(r['frame']) in pts_frames]
        data['live'][mode]=timing(traces,tasks,300)
        print(mode, 'quality', accuracy['ap50'], accuracy['ap75'], accuracy['recall50_by_size'][SIZE_BANDS[0]],
              'fixed R0 rows',cost['r0_completed_rows'],'parity',parity,
              'live',data['live'][mode]['timing_ms']['publish_ms'],data['live'][mode]['published_frames'],
              'live R0 rows',data['live'][mode]['r0_completed_rows'])
    (OUT/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
