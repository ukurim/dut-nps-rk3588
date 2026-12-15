"""Join real-time A/B on source PTS and check all six heads on fixed frames."""
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
CLIPS = (1,4,15)
STAGES = ('mpp_to_final_ms','mpp_to_coarse_ms','bridge_and_back_ms','back_run_ms','outside_run_ms',
          'rgb_front_ms','front_run_ms','wait_residual_ms','rear_queue_ms','decode_ms','r0_queue_and_service_ms',
          'motion_ms','queue_to_pull_ms','lk_after_gray_ms','residual_ms',
          'wait_before_motion_ms','wait_for_gray_ms','wait_for_affine_ms','wait_after_affine_ms','wait_join_handoff_ms')

def stats(rows):
    x = sorted(rows)
    if not x:
        return None
    def pct(p):
        i=(len(x)-1)*p
        j=int(i)
        return x[j]+(i-j)*(x[min(j+1,len(x)-1)]-x[j])
    return dict(mean=round(mean(x),4),p50=round(pct(.5),4),p95=round(pct(.95),4),p99=round(pct(.99),4))

def summarize(rows):
    ordered=sorted(rows,key=lambda r:r['mpp_to_final_ms'])
    def stages(group):
        d={k:stats(r[k] for r in group) for k in STAGES}
        if group and 'rear_io_ns' in group[0]:
            d['io']={}
            for k in group[0]['rear_io_ns']:
                spans=[r['rear_io_ns'][k] for r in group]
                d['io'][k]={'wall_ms':stats((e-s)/1e6 for s,e,c in spans),'thread_cpu_ms':stats(c/1e6 for s,e,c in spans)}
            d['io']['other_ms']=stats(r['bridge_and_back_ms']-sum((e-s)/1e6 for s,e,c in r['rear_io_ns'].values()) for r in group)
        return d
    n=len(rows)
    return dict(n=n,stages=stages(rows),at_p95=stages(ordered[math.ceil(.93*n):math.ceil(.97*n)]),
                slowest_5pct=stages(ordered[-math.ceil(.05*n):]))

def load(dataset,rd,clip,arm):
    phase='fixed' if dataset=='fixed' else 'live'
    p=HERE/dataset/f'{rd}_{clip}_{arm}'/f'{phase}_1_1_2.json'
    d=json.loads(p.read_text())
    assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'],d['full_motion_fast'])==(1,2,4,2,True)
    assert d['phase']==phase and d['model']=='PhaseP2_rear_io_'+arm
    assert d['stats']['source_frames']==120 and d['stats']['frequency_hz']==[10**9,10**9]
    rows={}
    for r in d['frames']:
        assert r['pts']==d['source_times'][r['frame']-1][0]
        r.update(outside_run_ms=r['bridge_and_back_ms']-r['back_run_ms'],clip=clip,round=rd)
        rear,ready,join = r['rear_worker'],r['lk_end'],r['join']
        affine = r['gray_ready'] + round(1e6*r['lk_after_gray_ms'])
        edges = (r['lk_start'],r['gray_ready'],affine,ready)
        assert edges==tuple(sorted(edges)) and join>=max(rear,ready)
        prev=rear
        for key,end in zip(('wait_before_motion_ms','wait_for_gray_ms','wait_for_affine_ms','wait_after_affine_ms'),edges):
            r[key]=max(0,end-prev)/1e6
            prev=max(prev,end)
        r['wait_join_handoff_ms']=(join-prev)/1e6
        wait_parts=sum(r[k] for k in ('wait_before_motion_ms','wait_for_gray_ms','wait_for_affine_ms','wait_after_affine_ms','wait_join_handoff_ms'))
        assert abs(r['wait_residual_ms']-wait_parts)<1e-7
        key=(rd,clip,r['pts'])
        assert key not in rows
        rows[key]=r
    return rows

def fixed():
    out={}
    for clip in CLIPS:
        a,b=(load('fixed',1,clip,arm) for arm in ('current','bound'))
        assert a.keys()==b.keys() and len(a)==120
        mismatch={label:[a[k]['frame'] for k in a if a[k][label]!=b[k][label]]
                  for label in ('head_sha256','coarse_boxes','detections','r0_boxes')}
        head_counts={head:sum(a[k]['head_sha256'][head]!=b[k]['head_sha256'][head] for k in a)
                     for head in next(iter(a.values()))['head_sha256']}
        out[clip]=dict(frames=len(a),heads_different=head_counts,mismatched_frames=mismatch,
                       refined_frames=sum(r['r0_boxes']>0 for r in a.values()),
                       candidates=sum(r['r0_boxes'] for r in a.values()))
    return out

def realtime(dataset,arms,rounds):
    bundles={arm:{} for arm in arms}
    for rd in rounds:
        for clip in CLIPS:
            for arm in arms:
                bundles[arm].update(load(dataset,rd,clip,arm))
    a,b=(bundles[arm] for arm in arms)
    common=sorted(a.keys() & b.keys())
    pos=[k for k in common if a[k]['r0_boxes'] and b[k]['r0_boxes']]
    same=[k for k in pos if a[k]['detections']==b[k]['detections'] and a[k]['r0_boxes']==b[k]['r0_boxes']]
    def paired(keys):
        return {arm:{k:stats(rows[i][k] for i in keys) for k in STAGES} for arm,rows in bundles.items()}
    out=dict(source_frames=len(rounds)*len(CLIPS)*120,common_published=len(common),common_positive=len(pos),
             common_positive_exact=len(same),arms={},paired=paired(pos),paired_exact=paired(same),
             per_round={rd:paired([k for k in pos if k[0]==rd]) for rd in rounds},
             per_clip={clip:paired([k for k in pos if k[1]==clip]) for clip in CLIPS})
    out['different_output_frames']={}
    for rd in rounds:
        for clip in CLIPS:
            # If a latest-frame run skips different source PTS, later LK uses different history.
            pa={k[2] for k in a if k[:2]==(rd,clip)}
            pb={k[2] for k in b if k[:2]==(rd,clip)}
            divergence=min(pa^pb,default=None)
            diffs=[k for k in common if k[:2]==(rd,clip) and a[k]['detections']!=b[k]['detections']]
            out['different_output_frames'][f'{rd}_{clip}']=dict(
                first_source_pts_difference=divergence, different=len(diffs),
                different_before_source_divergence=sum(divergence is None or k[2]<divergence for k in diffs))
    for name,rows in bundles.items():
        actual=[r for r in rows.values() if r['r0_boxes']]
        out['arms'][name]=dict(published=len(rows),candidates=sum(r['r0_boxes'] for r in actual),refined=summarize(actual),
                               coarse_all=stats(r['mpp_to_coarse_ms'] for r in rows.values()),
                               windows={f'{rd}_{clip}':dict(published=sum(k[:2]==(rd,clip) for k in rows),
                                     refined=sum(r['round']==rd and r['clip']==clip for r in actual))
                                    for rd in rounds for clip in CLIPS})
    return out

if __name__=='__main__':
    import sys
    for mode in sys.argv[1:]:
        if mode=='fixed':
            out=fixed()
        else:
            arms={'diag':('current','trace'),'clean':('current','bound'),'bound_diag':('trace','bound_trace')}[mode]
            rounds={'bound_diag':(1,), 'diag':(1,2), 'clean':(1,2,3,4)}[mode]
            out=realtime(mode,arms,rounds)
        (HERE/(mode+'_summary.json')).write_text(json.dumps(out,indent=2)+'\n')
        if mode=='fixed':
            print({c:v['mismatched_frames'] for c,v in out.items()})
            assert all(not frames for v in out.values() for frames in v['mismatched_frames'].values())
        else:
            print(mode,'common',out['common_positive'],'exact',out['common_positive_exact'])
            for arm,v in out['arms'].items():
                print(arm,v['published'],v['candidates'],out['paired'][arm]['mpp_to_final_ms'])
