"""Verify fixed dispatch and compare GMC work and pipeline tails on the same source frames."""
import json
from pathlib import Path
import sys

from summarize import CLIPS, stats
from summarize_pyramid_serial import DIFF_FIELDS,LIVE_FRAMES,describe,read

HERE=Path(__file__).resolve().parent
DATA=HERE/'fixed_gmc'
ARMS=('baseline','fixed_workers')
SPIKE_STAGES=('gray_to_pyramid_ms','pyramid_to_flow_ms','diff_mask_ms','blur_ms','motion_ms',
              'wait_residual_ms','rear_queue_ms','mpp_to_coarse_ms','mpp_to_final_ms','gray_ms','motion_start_delay_ms')

def verify_dispatch(phase,rounds):
    dispatch={}
    for arm in ARMS:
        calls={}
        for rd in rounds:
            for clip in CLIPS:
                folder=DATA/phase/f'{rd}_{clip}_{arm}'
                d=json.loads((folder/'gmc_dispatch.json').read_text())
                assert set(d)=={'lk_calls','affine_calls'}
                assert all((n>0)==(arm=='fixed_workers') for n in d.values()),(folder,d)
                calls[f'{rd}_{clip}']=d
        dispatch[arm]=calls
    return dispatch

def stage_stats(rows):
    result=describe(rows)
    for k in SPIKE_STAGES:
        sample=[r for r in rows if r['r0_boxes']] if k=='mpp_to_final_ms' else rows
        values=[r[k] for r in sample]
        if k not in result:
            result[k]=stats(values)
        result[k].update(max=max(values) if values else None,
                         above_20ms=sum(x>20 for x in values),above_50ms=sum(x>50 for x in values),
                         above_100ms=sum(x>100 for x in values))
    return result

def summarize(phase,rounds):
    runs={arm:read(phase,rounds,arm,directory=DATA) for arm in ARMS}
    for data in runs.values():
        for row in data.values():
            row['gray_ms']=(row['gray_ready']-row['lk_start'])/1e6
            row['motion_start_delay_ms']=(row['lk_start']-row['rgb_start'])/1e6
    dispatch=verify_dispatch(phase,rounds)
    a,b=(runs[x] for x in ARMS)
    common=sorted(a.keys()&b.keys())
    pos=[k for k in common if a[k]['r0_boxes'] and b[k]['r0_boxes']]
    def paired(keys):
        return dict(n=len(keys),**{a:stage_stats([d[k] for k in keys]) for a,d in runs.items()})
    result=dict(source_per_arm=(360 if phase=='fixed' else sum(LIVE_FRAMES.values()))*len(rounds),
        published={a:len(d) for a,d in runs.items()},dispatch=dispatch,
        paired_coarse=paired(common),paired_refined=paired(pos),
        all_published={a:stage_stats(list(d.values())) for a,d in runs.items()},
        by_clip={c:dict(coarse=paired([k for k in common if k[1]==c]),refined=paired([k for k in pos if k[1]==c]))
                 for c in CLIPS},
        by_round={r:dict(coarse=paired([k for k in common if k[0]==r]),refined=paired([k for k in pos if k[0]==r]))
                  for r in rounds})
    if phase=='fixed':
        assert len(common)==360 and a.keys()==b.keys()
        result['differences']={f:sum(a[k][f]!=b[k][f] for k in common) for f in DIFF_FIELDS}
    else:
        result['slowest_coarse_frames']={}
        fields=('frame','mpp_to_coarse_ms','rear_queue_ms','queue_to_pull_ms','wait_residual_ms','gray_to_pyramid_ms',
                'pyramid_to_flow_ms','diff_mask_ms','blur_ms','motion_ms','bridge_and_back_ms','rgb_front_ms',
                'gray_ms','motion_start_delay_ms')
        for arm,data in runs.items():
            top=sorted(data,key=lambda k:-data[k]['mpp_to_coarse_ms'])[:10]
            result['slowest_coarse_frames'][arm]=[
                dict(round=k[0],clip=k[1],**{f:data[k][f] for f in fields}) for k in top]
    return result

if __name__=='__main__':
    variants={'--chunks':'chunk_gmc'}
    for flag,name in variants.items():
        if flag in sys.argv:
            DATA=HERE/name
    for phase in sys.argv[1:]:
        if phase in variants:
            continue
        if phase not in ('fixed','live'):
            raise ValueError(phase)
        d=summarize(phase,(1,) if phase=='fixed' else (1,2,3))
        (HERE/f'{DATA.name}_{phase}_summary.json').write_text(json.dumps(d,indent=2)+'\n')
        if phase=='fixed':
            print(d['differences'])
            assert not any(d['differences'].values())
        print(phase,d['published'],d['paired_coarse']['n'],d['paired_refined']['n'])
        for group,ks in [('paired_coarse',('pyramid_to_flow_ms','diff_mask_ms','motion_ms','mpp_to_coarse_ms')),
                         ('paired_refined',('mpp_to_final_ms',))]:
            for k in ks:
                print(k,[d[group][arm][k] for arm in ARMS])
