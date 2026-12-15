"""Summarize controlled P234 core masks and split stages on the same source frames."""
import json
from pathlib import Path

from summarize import CLIPS, STAGES, stats

HERE=Path(__file__).resolve().parent/'schedule'
ARMS=('mono','auto','p2_on_rgb','p34_on_rgb')
LAYOUT={'mono':{'rgb':1,'backend':2},'auto':{'rgb':1,'backend':3},
        'p2_on_rgb':{'rgb':1,'encode':2,'p2':1,'p34':2},
        'p34_on_rgb':{'rgb':1,'encode':2,'p2':2,'p34':1}}
PARTS=('motion_encoder_ms','p2_run_ms','p34_run_ms','parallel_head_overlap_ms')

def load(phase,rounds,arm,directory=HERE):
    back=3 if arm=='auto' else 2
    rows={}
    for rd in rounds:
        for clip in CLIPS:
            p=directory/phase/f'{rd}_{clip}_{arm}'/f'{phase}_1_1_{back}.json'
            d=json.loads(p.read_text())
            assert d['model']=='nps_p234_schedule_'+arm and d['phase']==phase
            assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'])==(1,back,4,2)
            assert d['stats']['source_frames']==120 and d['stats']['frequency_hz']==[10**9,10**9]
            assert d['full_motion_fast'] and d['nps_score']==0.23267723619937897
            assert len(d['frames'])==d['stats']['outputs']
            if phase=='fixed':
                assert len(d['frames'])==120
            for r in d['frames']:
                k=(rd,clip,r['pts'])
                assert k not in rows and abs(r['pts']-d['source_reference_pts_ns'][r['frame']-1])<=2000
                assert r['pts']==d['source_times'][r['frame']-1][0]
                r['back_outside_run_ms']=r['bridge_and_back_ms']-r['back_run_ms']
                rows[k]=r
    return rows

def stages(rows,arm):
    keys=STAGES+(PARTS if arm.endswith('_on_rgb') else ())
    return {k:stats(r[k] for r in rows) for k in keys}

def compare(phase,rounds):
    rows={a:load(phase,rounds,a) for a in ARMS}
    common=sorted(set.intersection(*(set(r) for r in rows.values())))
    positives=[k for k in common if all(r[k]['r0_boxes'] for r in rows.values())]
    def paired(keys):
        return dict(n=len(keys),**{a:stages([r[k] for k in keys],a) for a,r in rows.items()})
    result=dict(core_masks=LAYOUT,r0_core_mask=4,source_frames=120*len(rounds)*len(CLIPS), published={a:len(r) for a,r in rows.items()},
        coarse=paired(common),refined=paired(positives),
        per_round={rd:paired([k for k in common if k[0]==rd]) for rd in rounds},
        per_clip={clip:paired([k for k in common if k[1]==clip]) for clip in CLIPS})
    if phase=='live':
        baseline=rows['mono']
        result['versus_mono']={}
        for arm in ARMS[1:]:
            test=rows[arm]
            keys=sorted(baseline.keys() & test.keys())
            refined=[k for k in keys if baseline[k]['r0_boxes'] and test[k]['r0_boxes']]
            def ab(sample):
                return dict(n=len(sample),mono=stages([baseline[k] for k in sample],'mono'),
                            **{arm:stages([test[k] for k in sample],arm)})
            result['versus_mono'][arm]=dict(coarse=ab(keys),refined=ab(refined),
                by_round={rd:ab([k for k in keys if k[0]==rd]) for rd in rounds},
                by_clip={clip:ab([k for k in keys if k[1]==clip]) for clip in CLIPS})
    if phase=='fixed':
        base=rows['mono']
        assert len(common)==len(base)==result['source_frames']
        result['differences_from_mono']={a:{k:sum(rows[a][j][k]!=base[j][k] for j in common)
            for k in ('head_sha256','coarse_boxes','detections','r0_boxes')} for a in ARMS}
        print(result['differences_from_mono'])
    return result

if __name__=='__main__':
    import sys
    for phase in sys.argv[1:]:
        if phase not in ('fixed','live'):
            raise ValueError(phase)
        result=compare(phase,(1,) if phase=='fixed' else (1,2))
        (HERE.parent/f'schedule_{phase}_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(phase,result['published'],result['coarse']['n'],result['refined']['n'])
        for arm in ARMS:
            print(arm,[(k,result[group][arm][k]['mean'],result[group][arm][k]['p95']) for group,k in
                   [('coarse','bridge_and_back_ms'),('coarse','mpp_to_coarse_ms'),('refined','mpp_to_final_ms')]])
