"""Compare live latency on common source timestamps and score all fixed source frames."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'rear_io'),str(HERE.parent/'flow_ab')]
from analyze import stats
from quality import labels, score

CLIPS=(1,4,15)
MODELS=('p2','p234')
LIVE_ROUNDS=(1,2,3,4)
STAGES=('mpp_to_coarse_ms','mpp_to_final_ms','decode_mpp_ms','queue_to_pull_ms','rga_ms',
        'rgb_front_ms','front_run_ms','rear_queue_ms','wait_residual_ms','bridge_and_back_ms',
        'back_run_ms','back_outside_run_ms','decode_ms','r0_queue_and_service_ms','motion_ms','residual_ms')

def load(phase,round_id,clip,arm):
    path=HERE/phase/f'{round_id}_{clip}_{arm}'/f'{phase}_1_1_2.json'
    d=json.loads(path.read_text())
    assert d['phase']==phase and d['model']=='nps_fusion_'+arm
    assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'])==(1,2,4,2)
    assert d['full_motion_fast'] and d['nps_score']==0.23267723619937897
    assert d['stats']['source_frames']==120 and d['stats']['frequency_hz']==[10**9,10**9]
    seen=[]
    for r in d['frames']:
        assert r['pts']==d['source_times'][r['frame']-1][0]
        assert abs(r['pts']-d['source_reference_pts_ns'][r['frame']-1])<=2000
        r['back_outside_run_ms']=r['bridge_and_back_ms']-r['back_run_ms']
        seen.append(r['frame'])
    assert seen==sorted(set(seen)) and len(seen)==d['stats']['outputs']
    if phase=='fixed':
        assert seen==list(range(1,121))
    return d

def documents(phase,rounds,arm):
    return [(round_id,clip,load(phase,round_id,clip,arm)) for round_id in rounds for clip in CLIPS]

def keyed(docs):
    return {(round_id,clip,r['pts']):r for round_id,clip,d in docs for r in d['frames']}

def stages(rows):
    return {key:stats(r[key] for r in rows) for key in STAGES}

def fixed_summary(gt):
    docs={arm:documents('fixed',(1,),arm) for arm in (*MODELS,'p234_original')}
    rows={arm:keyed(d) for arm,d in docs.items()}
    original,current=rows['p234_original'],rows['p234']
    assert original.keys()==current.keys()==rows['p2'].keys()
    optimized_diff=Counter()
    head_diff=Counter()
    for k in original:
        for field in ('coarse_boxes','detections','r0_boxes'):
            optimized_diff[field]+=int(original[k][field]!=current[k][field])
        assert original[k]['head_sha256'].keys()==current[k]['head_sha256'].keys()
        for head in original[k]['head_sha256']:
            head_diff[head]+=int(original[k]['head_sha256'][head]!=current[k]['head_sha256'][head])
    return dict(score={name:score(d,gt) for name,d in docs.items()},
        full_p234_runtime_differences=dict(optimized_diff),full_p234_head_frame_differences=dict(head_diff),
        scorescope='360 fixed source frames, published confidence threshold',
        timing={arm:stages(list(r.values())) for arm,r in rows.items()})

def live_summary(gt):
    docs={arm:documents('live',LIVE_ROUNDS,arm) for arm in MODELS}
    rows={arm:keyed(d) for arm,d in docs.items()}
    for p2, p234 in zip(docs['p2'], docs['p234']):
        assert p2[:2]==p234[:2] and p2[2]['source_reference_pts_ns']==p234[2]['source_reference_pts_ns']
    common=sorted(rows['p2'].keys() & rows['p234'].keys())
    positive=[k for k in common if all(r[k]['r0_boxes'] for r in rows.values())]
    def describe(keys):
        return dict(count=len(keys),**{arm:stages([r[k] for k in keys]) for arm,r in rows.items()})
    return dict(expected_frames_per_arm=120*len(LIVE_ROUNDS)*len(CLIPS),
        published={arm:len(r) for arm,r in rows.items()},
        refined={arm:sum(v['r0_boxes']>0 for v in r.values()) for arm,r in rows.items()},
        candidates={arm:sum(v['r0_boxes'] for v in r.values()) for arm,r in rows.items()},
        score={arm:score(d,gt) for arm,d in docs.items()},
        all_published={arm:stages(list(r.values())) for arm,r in rows.items()},
        actual_refined={arm:stages([v for v in r.values() if v['r0_boxes']]) for arm,r in rows.items()},
        paired_coarse=describe(common),paired_refined=describe(positive),
        by_clip={clip:dict(coarse=describe([k for k in common if k[1]==clip]),
                           refined=describe([k for k in positive if k[1]==clip])) for clip in CLIPS},
        by_round={rd:dict(coarse=describe([k for k in common if k[0]==rd]),
                          refined=describe([k for k in positive if k[0]==rd])) for rd in LIVE_ROUNDS})

if __name__=='__main__':
    gt=labels()
    for mode in sys.argv[1:]:
        if mode not in ('fixed','live'):
            raise ValueError(mode)
        result=(fixed_summary if mode=='fixed' else live_summary)(gt)
        (HERE/f'{mode}_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        if mode=='fixed':
            print(result['full_p234_runtime_differences'],result['full_p234_head_frame_differences'])
            print({a:(v['AP50_at_publish_threshold'],v['AP75_at_publish_threshold']) for a,v in result['score'].items()})
        else:
            print('published',result['published'])
            for group,keys in [('paired_coarse',('mpp_to_coarse_ms','rgb_front_ms','bridge_and_back_ms','back_run_ms','rear_queue_ms','queue_to_pull_ms','wait_residual_ms')),('paired_refined',('mpp_to_final_ms',))]:
                print(group,result[group]['count'])
                for key in keys:
                    print(key,[(result[group][a][key]['mean'],result[group][a][key]['p95']) for a in MODELS])
