"""Compare production and traced replays separately and match by source PTS."""
import json
from pathlib import Path
from summarize_gate import stats, HERE, ARMS

KEYS=['mpp_to_coarse_ms','back_run_ms','bridge_and_back_ms','rgb_front_ms','rear_queue_ms','wait_residual_ms',
      'queue_to_pull_ms','lk_after_gray_ms','residual_ms','r0_queue_and_service_ms']

def measures(rows):
    refined=[r for r in rows if r['r0_boxes']]
    return dict(published=len(rows),refined=len(refined),candidates=sum(r['r0_boxes'] for r in rows),
                coarse=stats(r['mpp_to_coarse_ms'] for r in rows),refined_ms=stats(r['mpp_to_final_ms'] for r in refined),
                stages={k:stats(r[k] for r in rows) for k in KEYS})

def collect(folder):
    storage={arm:[] for arm in ARMS}
    matching={arm:[] for arm in ARMS}
    common_refined={arm:[] for arm in ARMS}
    details={}
    for rnd in (1,2):
        for clip in (1,4,15):
            rows={}
            docs=[]
            for arm in ARMS:
                f=HERE/folder/f'live{rnd}_{clip}_{arm}'/'live_1_1_2.json'
                doc=json.loads(f.read_text())
                docs.append(doc)
                assert doc['stats']['source_frames']==120 and doc['stats']['frequency_hz']==[10**9,10**9]
                assert (doc['front_mask'],doc['back_mask'],doc['r0_mask'],doc['cross_inflight'])==(1,2,4,2)
                assert doc['model']=='PhaseP2_64_'+arm and doc['full_motion_fast']
                history=[]
                rows[arm]={}
                for r in doc['frames']:
                    assert r['pts']==doc['source_times'][r['frame']-1][0]
                    assert 'motion_worker_tid' in r if folder=='raw' else 'motion_worker_tid' not in r
                    history.append(r['frame'])
                    r['source_history']=tuple(history)
                    r['clip']=clip
                    r['round']=rnd
                    rows[arm][r['pts']]=r
                    storage[arm].append(r)
                assert history==sorted(set(history))
            assert docs[0]['source_reference_pts_ns']==docs[1]['source_reference_pts_ns']
            left,right=[rows[arm] for arm in ARMS]
            pairs=sorted(set(left)&set(right))
            equal_hist=[f for f in pairs if left[f]['source_history']==right[f]['source_history']]
            changed=[f for f in pairs if left[f]['detections']!=right[f]['detections']]
            same_history_changed=[f for f in equal_hist if left[f]['detections']!=right[f]['detections']]
            details[f'{rnd}_{clip}']=dict(common=len(pairs),complete_history_equal=len(equal_hist),
                                            different_final=len(changed),same_history_different=len(same_history_changed))
            for arm in ARMS:
                matching[arm].extend(rows[arm][f] for f in pairs)
                common_refined[arm].extend(rows[arm][f] for f in pairs if left[f]['r0_boxes'] and right[f]['r0_boxes'])
    summary=dict(common_frames=details,arms={},paired={},clips={},rounds={})
    for arm in ARMS:
        sample=storage[arm]
        summary['arms'][arm]=measures(sample)
        summary['paired'][arm]=dict(coarse=stats(r['mpp_to_coarse_ms'] for r in matching[arm]),
                                    actual=stats(r['mpp_to_final_ms'] for r in common_refined[arm]))
        for clip in (1,4,15):
            summary['clips'].setdefault(clip,{})[arm]=measures([r for r in sample if r['clip']==clip])
        for rnd in (1,2):
            summary['rounds'].setdefault(rnd,{})[arm]=measures([r for r in sample if r['round']==rnd])
    return summary

if __name__=='__main__':
    output={name:collect(folder) for name,folder in [('traced','raw'),('production','raw_clean')]}
    (HERE/'live_comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    for name,s in output.items():
        print(name,'paired',s['paired'],'agreement',s['common_frames'])
        for arm,r in s['arms'].items():
            print(arm,{k:r[k] for k in ('published','refined','candidates','coarse','refined_ms')},'run',r['stages']['back_run_ms'])
        for clip,arms in s['clips'].items():
            print(clip,*(r['refined_ms'] for r in arms.values()))
