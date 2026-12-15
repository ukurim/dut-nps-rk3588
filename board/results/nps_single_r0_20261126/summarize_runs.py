"""Aggregate source-frame evidence from the NPS MPP replay; compare fixed detections by original PTS."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
STAGES=('mpp_to_coarse_ms','mpp_to_final_ms','pull_to_coarse_ms','pull_to_final_ms','queue_to_pull_ms',
        'decode_mpp_ms','rga_ms','decode_ms',
        'rgb_front_ms','front_run_ms','back_run_ms','bridge_and_back_ms','wait_residual_ms','lk_after_gray_ms',
        'residual_ms','diff_mask_ms','blur_ms','resize_ms','motion_encoder_ms','p2_run_ms','p34_run_ms',
        'parallel_head_overlap_ms','r0_queue_ms','r0_service_ms','rear_queue_ms','priority_gate_wait_ms')

def dist(values):
    a=sorted(values)
    if not a:return None
    q=(len(a)-1)*.95;i=int(q)
    return {'n':len(a),'mean':round(statistics.mean(a),3),'p95':round(a[i]+(a[min(i+1,len(a)-1)]-a[i])*(q-i),3)}

def name(d):
    model=d.get('split_backend','monolithic')
    scheduler=f"cross{d['g0_context_pairs']}" if d.get('cross_frame') else 'serial'
    if d.get('prioritize_current'):
        scheduler+='-current-first'
    kernel='fast' if d['full_motion_fast'] else 'reference'
    return f"{model}/{scheduler}/f{d['front_mask']}b{d['back_mask']}/{kernel}"

def pooled(runs):
    samples=[f for _,d in runs for f in d['frames']]
    total=sum(d['stats']['source_frames'] for _,d in runs)
    if total<len(samples):raise ValueError('more published frames than source frames')
    hist=Counter(f['r0_boxes'] for f in samples)
    groups={str(n):{k:dist(f[k] for f in samples if f['r0_boxes']==n) for k in
              ('r0_service_ms','crop_ms','r0_npu_ms','r0_head_ms','mpp_to_final_ms')} for n in sorted(hist)}
    positives=[f for f in samples if f['r0_boxes']>0]
    source_decode=dist((decoded-ingress)/1e6 for _,d in runs for _,ingress,decoded,_ in d['source_times'])
    gate=[f for f in samples if 'priority_gate_blocked' in f]
    return dict(windows=len(runs),source_frames=total,published=len(samples),dropped=total-len(samples),
                published_fraction_of_source=round(len(samples)/total,5),source_decode_mpp_ms=source_decode,
                r0_histogram=dict(sorted(hist.items())),r0_boxes=sum(n*v for n,v in hist.items()),r0_frames=len(positives),
                mpp_to_actual_refined_ms=dist(f['mpp_to_final_ms'] for f in positives),
                priority_gate_blocked_frames=sum(bool(f['priority_gate_blocked']) for f in gate) if gate else None,
                stages={k:v for k in STAGES if (v:=dist(f[k] for f in samples if k in f))},r0_by_box_count=groups)

def coverage_against_fixed(live,fixed):
    """How much of the independently observed fixed window is represented by live outputs."""
    source=fixed['frames']
    published={f['pts']:f for f in live['frames']}
    assert [f['pts'] for f in source]==[stamp[0] for stamp in live['source_times']]
    kept=[f for f in source if f['pts'] in published]
    eligible=[f for f in source if f['r0_boxes']]
    eligible_kept=[f for f in eligible if f['pts'] in published]
    also_refined=sum(bool(published[f['pts']]['r0_boxes']) for f in eligible_kept)
    return dict(source_frames=len(source),live_published_frames=len(kept),
                eligible_frames_in_fixed=len(eligible),eligible_frames_with_live_output=len(eligible_kept),
                eligible_frames_with_live_refinement=also_refined,
                eligible_boxes_in_fixed=sum(f['r0_boxes'] for f in source),
                eligible_boxes_in_fixed_on_live_pts=sum(f['r0_boxes'] for f in kept),
                actual_live_r0_boxes=sum(f['r0_boxes'] for f in published.values()))

def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-w*h
    return w*h/union if union else 0.

def compare(a,b):
    ap=a['frames'];bp=b['frames']
    assert [f['pts'] for f in ap]==[f['pts'] for f in bp] and len(ap)==a['stats']['source_frames']
    exact=counts=identical_scores=total_a=total_b=match=0
    max_px=0.;max_score=0.;min_iou=1.
    changes=[]
    for f,t in zip(ap,bp):
        x=f['detections'];y=t['detections']
        total_a+=len(x);total_b+=len(y)
        if x==y:exact+=1
        else:changes.append(f['frame'])
        counts+=len(x)==len(y)
        if len(x)==len(y) and sorted(v['score'] for v in x)==sorted(v['score'] for v in y):identical_scores+=1
        # Summarize common objects while separately reporting any gained/lost boxes.
        candidates=sorted(((iou(l['xyxy'],r['xyxy']),j,k) for j,l in enumerate(x) for k,r in enumerate(y)
                       if l['class_id']==r['class_id']),reverse=True)
        usedx=set();usedy=set()
        for overlap,j,k in candidates:
            if overlap<.5:break
            if j in usedx or k in usedy:continue
            usedx.add(j);usedy.add(k);l=x[j];r=y[k];match+=1
            min_iou=min(min_iou,overlap)
            max_px=max(max_px,max(abs(i-z) for i,z in zip(l['xyxy'],r['xyxy'])))
            max_score=max(max_score,abs(l['score']-r['score']))
    return dict(frames=len(ap),exact_frames=exact,equal_count_frames=counts,equal_score_sets_frames=identical_scores,
                reference_boxes=total_a,candidate_boxes=total_b,matched_boxes_iou50=match,
                max_matched_native_coordinate_abs=max_px if match else None,max_matched_score_abs=max_score if match else None,
                min_matched_iou=min_iou if match else None,changed_frames=changes)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=HERE/'runs')
    p.add_argument('--out',type=Path,default=HERE/'runs_summary.json')
    args=p.parse_args();root=args.root.resolve()
    windows=[];fixed=[]
    for path in sorted(root.rglob('*.json')):
        if not (path.name.startswith('live_') or path.name.startswith('fixed_')):continue
        d=json.loads(path.read_bytes())
        if not all(k in d for k in ('mp4','phase','frames','source_times','stats')):continue
        published=d['frames'];stamps=d['source_times'];source=d['stats']['source_frames']
        assert len(stamps)==source and len(published)==d['stats']['outputs']
        ids=[f['frame'] for f in published]
        assert ids==sorted(set(ids)) and all(f['pts']==stamps[f['frame']-1][0] for f in published)
        if d['phase']=='fixed':
            assert ids==list(range(1,source+1))
            fixed.append((path,d))
        windows.append((path,d))
    sets=defaultdict(list)
    for path,d in windows:
        clip=Path(d['mp4']).name
        for k in (clip,'ALL'):
            sets[(d['phase'],k,name(d))].append((path,d))
    groups={}
    for (phase,clip,arm),rows in sorted(sets.items()):
        groups.setdefault(phase,{}).setdefault(clip,{})[arm]=pooled(rows)
    matches=[]
    for pb,b in fixed:
        if b.get('split_backend','monolithic')=='monolithic' and not b.get('cross_frame'):continue
        refs=[(pa,a) for pa,a in fixed if Path(a['mp4']).resolve()==Path(b['mp4']).resolve()
              and a['stats']['source_frames']==b['stats']['source_frames'] and a.get('split_backend','monolithic')=='monolithic'
              and not a.get('cross_frame') and a['full_motion_fast']==b['full_motion_fast']]
        if not refs:continue
        def priority(item):
            pp,v=item
            same_round=pp.stem.split('_')[1]==pb.stem.split('_')[1]
            same_masks=(v['front_mask'],v['back_mask'])==(b['front_mask'],b['back_mask'])
            return (not same_round,not same_masks,v['front_mask']!=1,v['back_mask']!=1,str(pp))
        pa,a=min(refs,key=priority)
        matches.append(dict(reference=str(pa.relative_to(root)),candidate=str(pb.relative_to(root)),
                            source=Path(b['mp4']).name,reference_config=name(a),candidate_config=name(b),**compare(a,b)))
    full_coverage=[]
    for live_path,live in windows:
        if live['phase']!='live':continue
        refs=[(path,d) for path,d in fixed if d['mp4']==live['mp4']
              and d['stats']['source_frames']==live['stats']['source_frames']
              and d['full_motion_fast']==live['full_motion_fast']]
        if not refs:continue
        def coverage_priority(item):
            path,d=item
            return (name(d)!=name(live),bool(d.get('cross_frame')),
                    d.get('split_backend','monolithic')!='monolithic',str(path))
        ref_path,ref=min(refs,key=coverage_priority)
        full_coverage.append(dict(live=str(live_path.relative_to(root)),fixed=str(ref_path.relative_to(root)),
                                  config=name(live),fixed_config=name(ref),**coverage_against_fixed(live,ref)))
    result=dict(source=str(root),windows=len(windows),by_phase_source_config=groups,fixed_parity=matches,
                live_vs_full_fixed=full_coverage,
                denominators={'source_decode_mpp_ms':'All original source frames, including frames dropped by the app.',
                              'stages':'Published frames only. decode_mpp_ms is their MPP ingress to decode output.',
                              'mpp_to_actual_refined_ms':'Published frames with at least one actual R0 candidate.',
                              'live_vs_full_fixed':'Frame exposure against model detections in a keep-all fixed replay of the same original PTS prefix. Not annotation recall.'},
                files=[str(p.relative_to(root)) for p,_ in windows])
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(args.out,len(windows),'windows',len(matches),'fixed comparisons')

if __name__=='__main__':main()
