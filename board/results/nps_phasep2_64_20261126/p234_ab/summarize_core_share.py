"""Compare a shared P3/P4/R0 core against sharing the RGB core on the same PTS."""
import json
from pathlib import Path
import sys

from summarize_schedule import CLIPS, PARTS, STAGES, load, stats

OUT=Path(__file__).resolve().parent
ARMS=('p34_on_rgb','p34_on_r0')
STAGES=STAGES+PARTS+('p34_rknn_overlap_r0_ms','r0_rknn_sum_ms','r0_npu_ms','r0_queue_ms')

def add_overlap(rows,rounds):
    for rd in rounds:
        for clip in CLIPS:
            seq=[rows[key] for key in sorted(rows) if key[:2]==(rd,clip)]
            active=[]
            prior_coarse=None
            previous_r0_end=None
            for row in seq:
                start,end=row['p34_rknn_ns']
                assert row['join']<=start<=end<=row['back_end']<=row['coarse']
                assert abs(row['p34_run_ms']-(end-start)/1e6)<1e-7
                current=row['r0_rknn_ns']
                assert len(current)==row['r0_boxes']
                assert all(row['r0_start']<=s<=e<=row['final'] for s,e in current)
                active=[(s,e) for s,e in active if e>start]
                row['p34_rknn_overlap_r0_ms']=sum(max(0,min(end,e)-max(start,s)) for s,e in active)/1e6
                row['r0_rknn_sum_ms']=sum(e-s for s,e in current)/1e6
                if prior_coarse is not None:
                    row['prior_coarse_to_p34_ms']=(start-prior_coarse)/1e6
                if previous_r0_end is not None:
                    row['prior_r0_last_call_to_p34_ms']=(start-previous_r0_end)/1e6
                prior_coarse=row['coarse']
                previous_r0_end=current[-1][1] if current else None
                active.extend(current)

def stages(rows):
    return {key:stats(r[key] for r in rows) for key in STAGES}

def main(phase):
    rounds=(1,) if phase=='fixed' else (1,2,3,4)
    paths=OUT/'core_share'
    data={arm:load(phase,rounds,arm,directory=paths) for arm in ARMS}
    for rows in data.values():
        add_overlap(rows,rounds)
    a,b=(data[arm] for arm in ARMS)
    common=sorted(a.keys() & b.keys())
    refined=[k for k in common if a[k]['r0_boxes'] and b[k]['r0_boxes']]
    def paired(keys):
        return dict(n=len(keys),**{arm:stages([rs[k] for k in keys]) for arm,rs in data.items()})
    result=dict(source_frames=120*len(rounds)*len(CLIPS),
        core_masks={'front':1,'encoder':2,'p2':2,'r0':4,ARMS[0]:1,ARMS[1]:4},
        published={arm:len(rs) for arm,rs in data.items()},
        paired_coarse=paired(common),paired_refined=paired(refined),
        by_clip={clip:dict(coarse=paired([k for k in common if k[1]==clip]),
                           refined=paired([k for k in refined if k[1]==clip])) for clip in CLIPS},
        by_round={rd:dict(coarse=paired([k for k in common if k[0]==rd]),
                          refined=paired([k for k in refined if k[0]==rd])) for rd in rounds})
    if phase=='fixed':
        assert a.keys()==b.keys() and len(common)==result['source_frames']
        result['fixed_differences']={field:sum(a[k][field]!=b[k][field] for k in common)
            for field in ('head_sha256','coarse_boxes','detections','r0_boxes')}
        print(result['fixed_differences'])
    else:
        probe={}
        for arm,rows in data.items():
            hits=[r for r in rows.values() if r['p34_rknn_overlap_r0_ms']>0]
            rest=[r for r in rows.values() if r['p34_rknn_overlap_r0_ms']==0]
            probe[arm]=dict(overlapping=len(hits),total=len(rows),
                overlap=stats(r['p34_rknn_overlap_r0_ms'] for r in hits),
                p34_run_overlap=stats(r['p34_run_ms'] for r in hits),
                p34_run_no_overlap=stats(r['p34_run_ms'] for r in rest),
                r0_call_time_per_published_frame=stats(r['r0_rknn_sum_ms'] for r in rows.values()),
                prior_coarse_to_p34_ms=stats(r['prior_coarse_to_p34_ms'] for r in rows.values()
                                             if 'prior_coarse_to_p34_ms' in r),
                prior_r0_last_call_to_p34_ms=stats(r['prior_r0_last_call_to_p34_ms'] for r in rows.values()
                                                  if 'prior_r0_last_call_to_p34_ms' in r))
        result['rknn_api_window_overlaps']=probe
    (OUT/f'core_share_{phase}_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if phase=='fixed':
        assert not any(result['fixed_differences'].values())
    print(phase,result['published'],len(common),len(refined))
    for group,key in [('paired_coarse','bridge_and_back_ms'),('paired_coarse','mpp_to_coarse_ms'),('paired_refined','mpp_to_final_ms')]:
        print(group,key,[result[group][arm][key] for arm in ARMS])
if __name__=='__main__':
    for p in sys.argv[1:]:
        if p not in ('fixed','live'):
            raise ValueError(p)
        main(p)
