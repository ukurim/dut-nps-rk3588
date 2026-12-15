"""Replay selective refinement on fixed, aligned CPU GN detector and R0 traces."""
from collections import defaultdict
import json

import numpy as np

from summarize import DIMS, EDGES, OUT, measure, quality_targets, read

# Fresh R0 samples are reused only on rows that the measured sync_alt scheduled.
POLICIES = {
    'all_due': (None, False),
    'top5_due': (5, False),
    'confirmed_or_score_025_top5': (5, True),
    'top3_due': (3, False),
}


def load_sequence(seq):
    coarse = read(seq+'_coarse_fixed.boxes')
    refined = read(seq+'_sync_alt_fixed.boxes')
    assert len(coarse) == len(refined)
    frames = defaultdict(list)
    for a,b in zip(coarse, refined):
        assert all(a[k] == b[k] for k in ('frame','pts_ns','track_id','score'))
        frames[int(a['frame'])].append((int(a['track_id']),float(a['score']),
            np.array([float(a[k]) for k in EDGES]),np.array([float(b[k]) for k in EDGES]),b['source']))
    assert sorted(frames) == list(range(1,121))
    return frames


def translate(now, anchor, dims):
    old, fine = anchor
    delta = ((now[:2]+now[2:])-(old[:2]+old[2:]))*.5
    delta = np.clip(delta, -fine[:2], np.array(dims)-fine[2:])
    return fine + np.tile(delta,2)


def replay(seq, frames, targets, sizes, policy, lag):
    cap, gate_new = POLICIES[policy]
    anchors, last = {}, {}
    predictions, counts = {}, []
    for frame, rows in frames.items():
        candidates=[]
        for i,(tid,score,raw,fine,source) in enumerate(rows):
            if tid == 0 or score < .05: continue
            continuing = last.get(tid) == frame-1
            if not continuing: anchors.pop(tid,None)
            last[tid] = frame
            if source == 'R' and (not gate_new or continuing or score >= .25):
                candidates.append(i)
        candidates.sort(key=lambda i:-rows[i][1])
        chosen = set(candidates[:cap])
        counts.append(len(chosen))
        output=[]
        for i,(tid,score,raw,fine,source) in enumerate(rows):
            box = raw
            if i in chosen and lag == 0:
                box = fine
            elif tid and score >= .05 and tid in anchors:
                anchor_frame, old, previous = anchors[tid]
                if 1 <= frame-anchor_frame <= 2:
                    box = translate(raw,(old,previous),DIMS[seq])
            if i in chosen:
                anchors[tid] = (frame,raw,fine)
            output.append({'score':score,'xyxy':box})
        predictions[seq,frame] = sorted(output,key=lambda x:-x['score'])
    t={k:v for k,v in targets.items() if k[0]==seq}
    quality=measure(predictions,t,sizes)
    return {'crops':sum(counts),'max_per_frame':max(counts),'nonempty_frames':sum(n>0 for n in counts),
            'AP50_percent':100*quality['ap50'],'AP75_percent':100*quality['ap75'],
            'recall50_percent':100*quality['recall50']}


def main():
    targets, sizes = quality_targets()
    data={'scope':'Counterfactual box readout on CPU GN traces, 120 frames per sequence. ID, detector scores and the per-ID alternating due schedule are fixed. Budget applies only to R0. Rank due rows by current confidence. Frames always emit all detector rows. Lag 0 uses fresh same-frame R0, lag 1 assumes every selected R0 arrives by the next readout. Neither simulates queueing or measures wall-clock latency.'}
    reference = json.loads((OUT/'summary.json').read_text())['fixed']['sync_alt']['quality']['per_sequence']
    for seq in DIMS:
        frames=load_sequence(seq)
        data[seq]={name:{str(lag):replay(seq,frames,targets,sizes,name,lag) for lag in (0,1)}
                   for name in POLICIES}
        for metric,key in [('AP50_percent','ap50'),('AP75_percent','ap75')]:
            expected=reference[seq][key]*100
            assert abs(data[seq]['all_due']['0'][metric]-expected)<.02,(seq,metric,expected)
    (OUT/'roi_budget_replay.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for seq in DIMS:
        for name,a in data[seq].items():
            print(seq,name,a['0']['crops'],[(round(a[x]['AP50_percent'],2),round(a[x]['AP75_percent'],2)) for x in ('0','1')])


if __name__=='__main__':
    main()
