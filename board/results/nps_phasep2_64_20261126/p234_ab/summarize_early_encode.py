"""Measure encoder overlap and check core ordering on matched PTS and fixed inputs."""
import json
from pathlib import Path
import sys

from summarize import CLIPS, LIVE_ROUNDS, STAGES, stats

HERE=Path(__file__).resolve().parent
ARMS=('baseline','early')
FIELDS=STAGES+('rgb_slack_ms','encoder_call_ms','encode_hidden_under_rgb_ms','encode_before_join_ms',
              'encode_end_minus_front_ms','join_to_heads_ms','p2_call_ms','p34_call_ms',
              'prior_p2_blocks_encode_ms','ideal_encode_hidden_under_rgb_ms','encoder_worker_wakeup_ms')
CHECKS=('affine_hex','plane_sha256','head_sha256','coarse_boxes','detections','r0_boxes')

def read(phase,rounds,arm):
    rows={}
    for rd in rounds:
        for clip in CLIPS:
            path=HERE/'early_encode'/phase/f'{rd}_{clip}_{arm}'/f'{phase}_1_1_2.json'
            d=json.loads(path.read_text())
            assert d['model']=='nps_encode_'+arm and d['phase']==phase and d['full_motion_fast']
            assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'])==(1,2,4,2)
            assert d['stats']['frequency_hz']==[10**9,10**9] and d['stats']['source_frames']==120
            assert d['stats']['outputs']==len(d['frames'])
            if phase=='fixed':
                assert len(d['frames'])==120
            previous_p2=0
            for r in d['frames']:
                key=(rd,clip,r['pts'])
                assert key not in rows and r['pts']==d['source_times'][r['frame']-1][0]
                assert abs(r['pts']-d['source_reference_pts_ns'][r['frame']-1])<=2000
                s,e=r['encoder_rknn_ns'];p,q=r['p2_rknn_ns'];u,v=r['p34_rknn_ns']
                assert previous_p2<=s<=e<=min(p,u) and r['lk_end']<=s
                assert r['join']<=r['features_ready_ns']<=min(p,u) and max(q,v)<=r['back_end']
                assert abs(sum(r[k] for k in ('decode_mpp_ms','queue_to_pull_ms','rga_ms','rgb_front_ms',
                    'rear_queue_ms','wait_residual_ms','bridge_and_back_ms','decode_ms'))-r['mpp_to_coarse_ms'])<1e-6
                block=0
                worker_wakeup=None
                if arm=='early':
                    begin,prepared,previous,core_ready=r['motion_prep_ns']
                    assert r['lk_end']<=begin<=prepared<=core_ready<=s
                    assert previous_p2==previous<=core_ready
                    block=max(0,previous-prepared)/1e6
                    worker_wakeup=(begin-r['lk_end'])/1e6
                else:
                    assert r['join']<=s and r['features_ready_ns']<=s
                r.update(back_outside_run_ms=r['bridge_and_back_ms']-r['back_run_ms'],
                    rgb_slack_ms=max(0,r['front_end']-r['lk_end'])/1e6,
                    encoder_call_ms=(e-s)/1e6,encode_hidden_under_rgb_ms=max(0,min(e,r['front_end'])-s)/1e6,
                    encode_before_join_ms=max(0,min(e,r['join'])-s)/1e6,
                    encode_end_minus_front_ms=(e-r['front_end'])/1e6,join_to_heads_ms=(min(p,u)-r['join'])/1e6,
                    p2_call_ms=(q-p)/1e6,p34_call_ms=(v-u)/1e6,prior_p2_blocks_encode_ms=block,
                    ideal_encode_hidden_under_rgb_ms=min(e-s,max(0,r['front_end']-r['lk_end']))/1e6,
                    encoder_worker_wakeup_ms=worker_wakeup)
                rows[key]=r
                previous_p2=q
    return rows

def stats_for(keys,by_arm):
    return dict(n=len(keys),**{arm:{field:stats(rows[k][field] for k in keys if rows[k][field] is not None) for field in FIELDS}
                              for arm,rows in by_arm.items()})

def summarize(phase,rounds):
    arms={arm:read(phase,rounds,arm) for arm in ARMS}
    a,b=(arms[x] for x in ARMS)
    common=sorted(a.keys()&b.keys())
    refined=[k for k in common if a[k]['r0_boxes'] and b[k]['r0_boxes']]
    result=dict(source_per_arm=360*len(rounds),published={x:len(v) for x,v in arms.items()},
        coarse=stats_for(common,arms),refined=stats_for(refined,arms),
        by_round={rd:dict(coarse=stats_for([k for k in common if k[0]==rd],arms),
                         refined=stats_for([k for k in refined if k[0]==rd],arms)) for rd in rounds},
        by_clip={clip:dict(coarse=stats_for([k for k in common if k[1]==clip],arms),
                          refined=stats_for([k for k in refined if k[1]==clip],arms)) for clip in CLIPS},
        early_counts={name:sum(test(b[k]) for k in common) for name,test in (
            ('frames_with_rgb_slack',lambda r:r['rgb_slack_ms']>0),
            ('started_encoder_before_front_end',lambda r:r['encode_hidden_under_rgb_ms']>0),
            ('finished_encoder_by_front_end',lambda r:r['encode_end_minus_front_ms']<=0),
            ('started_encoder_before_join',lambda r:r['encode_before_join_ms']>0),
            ('prior_p2_blocked_encoder',lambda r:r['prior_p2_blocks_encode_ms']>0))})
    if phase=='fixed':
        assert a.keys()==b.keys() and len(common)==360
        result['differences']={f:sum(a[k][f]!=b[k][f] for k in common) for f in CHECKS}
    return result

if __name__=='__main__':
    for phase in sys.argv[1:]:
        if phase not in ('fixed','live'):
            raise ValueError(phase)
        data=summarize(phase,(1,) if phase=='fixed' else LIVE_ROUNDS)
        (HERE/f'early_encode_{phase}_summary.json').write_text(json.dumps(data,indent=2)+'\n')
        if phase=='fixed':
            print('differences',data['differences'])
            assert not any(data['differences'].values())
        print('published',data['published'],'coarse pairs',data['coarse']['n'],'refined pairs',data['refined']['n'])
        print('early',data['early_counts'])
        for group,k in [('coarse','mpp_to_coarse_ms'),('refined','mpp_to_final_ms'),('coarse','join_to_heads_ms'),
                        ('coarse','encode_hidden_under_rgb_ms'),('coarse','encode_before_join_ms')]:
            print(k,[data[group][arm][k] for arm in ARMS])
