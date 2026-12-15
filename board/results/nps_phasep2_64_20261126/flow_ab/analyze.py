"""Verify fixed-frame parity and compare paired and coverage-inclusive live results."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gate_ab'))
from summarize_gate import stats
from quality import labels,score

ARMS=('original','guarded')
STAGES=('mpp_to_coarse_ms','rear_queue_ms','queue_to_pull_ms','wait_residual_ms','lk_after_gray_ms','residual_ms','motion_ms','r0_queue_and_service_ms')
def read(mode,run,clip,arm,prefix=''):
    phase='fixed' if mode=='fixed' else 'live'
    path=HERE/(prefix+mode)/f'{run}_{clip}_{arm}'/f'{phase}_1_1_2.json'
    data=json.loads(path.read_text())
    assert (data['front_mask'],data['back_mask'],data['r0_mask'],data['cross_inflight'])==(1,2,4,2)
    assert data['model']=='PhaseP2_flow_'+arm and data['full_motion_fast'] and data['source_meta']['codec_name']=='h264'
    assert data['stats']['frequency_hz']==[10**9,10**9] and data['stats']['source_frames']==120
    assert data['stats']['frame_ids']==sorted(set(data['stats']['frame_ids']))
    if mode=='fixed': assert data['stats']['frame_ids']==list(range(1,121))
    for r in data['frames']:
        assert r['pts']==data['source_times'][r['frame']-1][0]
        assert ('flow' in r)==(mode!='clean')
        r.update(run=run,clip=clip)
    return data

def describe(rows):
    positive=[r for r in rows if r['r0_boxes']]
    measurements={k:stats(r[k] for r in rows) for k in STAGES}
    measurements['mpp_to_actual_refined_ms']=stats(r['mpp_to_final_ms'] for r in positive)
    out=dict(published=len(rows),refined_frames=len(positive),candidates=sum(r['r0_boxes'] for r in rows),measurements=measurements)
    if 'flow' in rows[0]:
        for key in ('main','rescue'):
            sample=[r['flow'][key] for r in rows if r['flow'][key]['calls']]
            out[key]={k:sum(s[k] for s in sample) for k in ('calls','points','valid','checked','masked')}
            out[key].update(wall_ms=stats(s['wall_ns']/1e6 for s in sample),owner_cpu_ms=stats(s['cpu_ns']/1e6 for s in sample))
    return out

def collect(mode,gt,prefix='',candidate='guarded'):
    arms=('original',candidate)
    rounds=(1,) if mode=='fixed' else (1,2)
    records={arm:[] for arm in arms}
    windows={}
    common={arm:[] for arm in arms}
    both_pos={arm:[] for arm in arms}
    both_main={arm:[] for arm in arms}
    same_history=history_mismatch=common_diff=0
    fixed_counts=Counter()
    for run in rounds:
        for clip in (1,4,15):
            docs={arm:read(mode,run,clip,arm,prefix) for arm in arms}
            assert docs['original']['source_reference_pts_ns']==docs[candidate]['source_reference_pts_ns']
            window={}
            ordered={}
            for arm,doc in docs.items():
                records[arm].append((run,clip,doc))
                window[arm]=describe(doc['frames'])
                seen=[]
                ordered[arm]={}
                for r in doc['frames']:
                    seen.append(r['frame'])
                    r['history']=tuple(seen)
                    ordered[arm][r['frame']]=r
            windows[f'{run}_{clip}']=window
            a,b=[ordered[k] for k in arms]
            if mode=='fixed':
                archive=json.loads((HERE.parent/'gate_ab/raw'/f'fixed_{clip}_external'/'fixed_1_1_2.json').read_text())['frames']
            for i in sorted(set(a)&set(b)):
                left,right=a[i],b[i]
                assert left['pts']==right['pts']
                for arm,row in zip(arms,(left,right)):
                    common[arm].append(row)
                    if left['r0_boxes'] and right['r0_boxes']:
                        both_pos[arm].append(row['mpp_to_final_ms'])
                    if mode!='clean' and left['flow']['main']['calls'] and right['flow']['main']['calls']:
                        both_main[arm].append(row['flow']['main']['wall_ns']/1e6)
                same=left['history']==right['history']
                different=left['detections']!=right['detections']
                same_history+=int(same)
                history_mismatch+=int(same and different)
                common_diff+=int(different)
                if mode=='fixed':
                    assert archive[i-1]['frame']==i
                    for k in ('coarse_boxes','detections'):
                        fixed_counts[k]+=int(left[k]!=right[k])
                        fixed_counts['archived_'+k]+=int(left[k]!=archive[i-1][k])
                    for k in ('affine_hex','residual_sha256'):
                        fixed_counts[k]+=int(left['flow'][k]!=right['flow'][k])
                    for branch in ('main','rescue'):
                        l,r=left['flow'][branch],right['flow'][branch]
                        assert r['checked']==r['points']
                        assert all(l[k]==r[k] for k in ('calls','points','valid'))
    out=dict(windows=windows,equal_history_frames=same_history,different_at_equal_history=history_mismatch,
             common_final_different=common_diff,fixed_mismatches=dict(fixed_counts),arms={},paired={},rounds={})
    for arm,docs in records.items():
        rows=[r for _,_,doc in docs for r in doc['frames']]
        out['arms'][arm]=describe(rows)
        out['arms'][arm]['labels']=score(docs,gt)
        out['paired'][arm]=dict(coarse=stats(r['mpp_to_coarse_ms'] for r in common[arm]),
                                actual=stats(both_pos[arm]),flow_main_ms=stats(both_main[arm]))
        for run in rounds:
            ds=[v for v in docs if v[0]==run]
            rs=[r for _,_,doc in ds for r in doc['frames']]
            out['rounds'].setdefault(run,{})[arm]=describe(rs)
            out['rounds'][run][arm]['labels']=score(ds,gt)
    if mode=='fixed':
        assert not any(fixed_counts.values())
        assert out['arms']['original']['labels']==out['arms'][candidate]['labels']
    return out
if __name__=='__main__':
    gt=labels()
    tile='--tile' in sys.argv
    prefix,candidate=('tile_','tile') if tile else ('','guarded')
    out={mode:collect(mode,gt,prefix,candidate) for mode in ('fixed','clean','trace')}
    (HERE/(prefix+'results.json')).write_text(json.dumps(out,indent=2)+'\n')
