"""Summarize the paired 640 runs from individual frame and publication records."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
project=here.parents[2]
sys.path.insert(0,str(project/'r0_gn_bn_probe/roi_split/delayed_kalman'))
from score_runs import mot_scores, quality_targets

def stats(values):
    return {'mean':float(np.mean(values)), 'p95':float(np.percentile(values,95))} if values else None

def summarize(samples):
    rows=[r for run in samples for r in run]
    result={'frames':len(rows),'processed_per_second':sum(len(run) for run in samples) /
            sum((run[-1]['published_ns']-run[0]['mpp_in_ns'])/1e9 for run in samples)}
    for field in ('detections','published','refined','history','cpd_attempted','cpd_accepted'):
        result[field]=sum(r[field] for r in rows)
    result['f2_frames']=sum(r['published']>0 for r in rows)
    result['history_frames']=sum(r['history']>0 for r in rows)
    result['timing']={k:stats([r[k] for r in rows]) for k in rows[0] if k.endswith('_ms')}
    result['timing']['cpd_when_attempted_ms']=stats([r['cpd_ms'] for r in rows if r['cpd_attempted']])
    result['timing']['f2_when_published_ms']=stats([r['f2_ms'] for r in rows if r['published']])
    result['lk_parts_ms']={k:stats([r['lk_parts'][k] for r in rows]) for k in rows[0]['lk_parts']}
    ages=[(r['published_ns']-run[0]['mpp_in_ns']-r['pts_ns']+run[0]['pts_ns'])/1e6 for run in samples for r in run]
    result['age_from_30hz_schedule_ms']=stats(ages)
    result['over_33_33ms']=sum(r['end_to_end_ms']>1000/30 for r in rows)
    return result

def main():
    targets,_=quality_targets()
    report={'input':640,'sequences':{},'npu_mask':3,'pacing':'30 Hz input with blocking appsink; contiguous 120-frame prefixes; one-frame-at-a-time backend. Wall time includes all frame waits. Detector init, R0 warm-up and tracker startup before video playback. Ground truth used after timing only.'}
    pooled=[]
    for seq in ('39','07','87'):
        runs=[]
        outputs=[]
        scores=[]
        for order in ('run1','run2'):
            stem=here/order/('640_'+seq)
            record=json.loads(stem.with_suffix('.json').read_text())
            rows=record['frames']
            assert record['input']==640 and [r['frame'] for r in rows]==list(range(1,121))
            assert all(abs(r['pts_ns']*30/1e9-r['frame']+1)<.01 for r in rows)
            assert all(r['end_to_end_ms']>=r['service_ms'] and r['history']<=r['published'] for r in rows)
            assert record['worker']['complete'] and record['worker']['source_publications']==sum(r['published'] for r in rows)
            seqname=record['sequence']
            frames={key:[] for key in targets if key[0]==seqname}
            content=stem.with_suffix('.mot').read_bytes()
            outputs.append(content)
            for line in content.splitlines():
                f,tid,x,y,w,h,confidence,*_=line.split(b',')
                x,y,w,h=map(float,(x,y,w,h))
                assert min(w,h)>0
                frames[seqname,int(f)].append(dict(id=int(tid),score=float(confidence),xyxy=[x,y,x+w,y+h]))
            assert [len(frames[seqname,r['frame']]) for r in rows]==[r['published'] for r in rows]
            ident,sw=mot_scores(seqname,frames,targets)
            scores.append({'IDF1':100*float(ident['IDF1']),'IDSW':sw})
            runs.append(rows)
        pooled.extend(runs)
        report['sequences'][seq]=dict(pooled=summarize(runs),per_run=[summarize([run]) for run in runs],
                                     repeat_mot_equal=(outputs[0]==outputs[1]),quality=scores)
    # The separately instrumented pass records the original gate's reason.
    # Keep it out of the two-run timing comparison.
    branch_dir=here/'cpd_branches'
    if all((branch_dir/f'640_{seq}.json').is_file() for seq in report['sequences']):
        groups={}
        all_branches=[]
        for seq in report['sequences']:
            stem=branch_dir/f'640_{seq}'
            rows=json.loads(stem.with_suffix('.json').read_text())['frames']
            assert len(rows)==120 and stem.with_suffix('.mot').read_bytes()==(here/'run1'/f'640_{seq}.mot').read_bytes()
            all_branches.extend(rows)
            groups[seq]=rows
        groups['all']=all_branches
        report['cpd_branch_pass']={}
        for name,rows in groups.items():
            reasons=Counter(r['cpd_reason'] for r in rows)
            solve=[r['cpd_ms'] for r in rows if r['cpd_reason'] not in ('fewer_than_four','original_already_explains_set')]
            report['cpd_branch_pass'][name]=dict(reasons=dict(reasons),solve_frames=len(solve),
                solve_ms=stats(solve),max_solve_ms=max(solve,default=None),
                early_exit_ms=stats([r['cpd_ms'] for r in rows if r['cpd_reason']=='original_already_explains_set']))
    report['pooled']=summarize(pooled)
    (here/'summary_640.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
