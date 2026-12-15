"""Compare local pyramid threading policies using matched source timestamps."""
import json
from pathlib import Path
import sys

from summarize import CLIPS, stats

HERE=Path(__file__).resolve().parent
ARMS=('parallel','serial')
STAGES=('gray_to_pyramid_ms','pyramid_to_flow_ms','lk_after_gray_ms','motion_ms','wait_residual_ms',
        'rgb_front_ms','rear_queue_ms','queue_to_pull_ms','bridge_and_back_ms','r0_queue_and_service_ms',
        'residual_ms','diff_mask_ms','blur_ms','resize_ms',
        'mpp_to_coarse_ms','mpp_to_final_ms')
DIFF_FIELDS=('affine_hex','plane_sha256','head_sha256','coarse_boxes','detections','r0_boxes')
LIVE_FRAMES={1:309,4:240,15:120}

def read(phase,rounds,arm,directory=HERE/'pyramid_serial'):
    rows={}
    for rd in rounds:
        for clip in CLIPS:
            out=directory/phase/f'{rd}_{clip}_{arm}'
            d=json.loads((out/f'{phase}_1_1_2.json').read_text())
            expected=120 if phase=='fixed' else LIVE_FRAMES[clip]
            assert d['model']=='nps_p234_schedule_p34_on_r0' and d['phase']==phase
            assert d['stats']['source_frames']==expected and d['stats']['frequency_hz']==[10**9,10**9]
            assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'])==(1,2,4,2)
            assert d['full_motion_fast'] and d['stats']['outputs']==len(d['frames'])
            if phase=='fixed':
                assert len(d['frames'])==expected
            for r in d['frames']:
                assert d['source_times'][r['frame']-1][0]==r['pts']
                t=r['motion_native_times']
                assert r['gray_ready']<=t['pyramid_end']<=t['flow_end']<=t['affine_ready']
                r['gray_to_pyramid_ms']=(t['pyramid_end']-r['gray_ready'])/1e6
                r['pyramid_to_flow_ms']=(t['flow_end']-t['pyramid_end'])/1e6
                key=(rd,clip,r['pts'])
                assert key not in rows
                rows[key]=r
    return rows

def describe(rows):
    stages={k:stats(r[k] for r in rows) for k in STAGES}
    stages['gray_to_pyramid_ms']['max']=max(r['gray_to_pyramid_ms'] for r in rows)
    stages['mpp_to_coarse_ms']['max']=max(r['mpp_to_coarse_ms'] for r in rows)
    stages['mpp_to_final_ms']['max']=max(r['mpp_to_final_ms'] for r in rows)
    return stages

def summary(phase,rounds):
    runs={a:read(phase,rounds,a) for a in ARMS}
    a,b=(runs[k] for k in ARMS)
    common=sorted(a.keys()&b.keys())
    refined=[k for k in common if a[k]['r0_boxes'] and b[k]['r0_boxes']]
    def paired(keys):
        return dict(n=len(keys),**{arm:describe([r[k] for k in keys]) for arm,r in runs.items()})
    out=dict(expected_per_arm=(360 if phase=='fixed' else sum(LIVE_FRAMES.values()))*len(rounds),
        published={arm:len(r) for arm,r in runs.items()},
        paired_coarse=paired(common),paired_refined=paired(refined),
        by_round={rd:dict(coarse=paired([k for k in common if k[0]==rd]),
                          refined=paired([k for k in refined if k[0]==rd])) for rd in rounds},
        by_clip={clip:dict(coarse=paired([k for k in common if k[1]==clip]),
                           refined=paired([k for k in refined if k[1]==clip])) for clip in CLIPS})
    if phase=='fixed':
        assert a.keys()==b.keys()
        out['mismatches']={field:sum(a[k][field]!=b[k][field] for k in common) for field in DIFF_FIELDS}
        print('mismatches',out['mismatches'])
    else:
        out['spikes']={}
        for arm,rows in runs.items():
            out['spikes'][arm]={}
            for stage,thresholds in (('gray_to_pyramid_ms',(4,10,20,50)),
                                     ('mpp_to_coarse_ms',(50,66.67,80,100)),
                                     ('mpp_to_final_ms',(50,66.67,80,100))):
                sample=[r for r in rows.values() if stage!='mpp_to_final_ms' or r['r0_boxes']]
                out['spikes'][arm][stage]=dict(n=len(sample),counts={ms:sum(r[stage]>ms for r in sample) for ms in thresholds})
            for name,key in [('worst_pyramids','gray_to_pyramid_ms'),('worst_coarse','mpp_to_coarse_ms')]:
                worst=sorted(rows,key=lambda k:-rows[k][key])[:6]
                out['spikes'][arm][name]=[
                    dict(round=k[0],clip=k[1],frame=rows[k]['frame'],**{s:rows[k][s] for s in STAGES}) for k in worst]
    return out

if __name__=='__main__':
    for phase in sys.argv[1:]:
        if phase not in ('fixed','live'):
            raise ValueError(phase)
        result=summary(phase,(1,) if phase=='fixed' else (1,2))
        (HERE/f'pyramid_serial_{phase}_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        if phase=='fixed':
            assert not any(result['mismatches'].values())
        print(phase,result['published'],result['paired_coarse']['n'],result['paired_refined']['n'])
        for group,keys in [('paired_coarse',('gray_to_pyramid_ms','mpp_to_coarse_ms')),('paired_refined',('mpp_to_final_ms',))]:
            for k in keys:
                print(k,[result[group][arm][k] for arm in ARMS])
