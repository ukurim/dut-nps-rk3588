"""Compare the same source PTS under (front, rear) masks (1,1) and (1,2)."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import stats

CLIPS = (1,4,15)
ROUNDS = (1,2,3,4)
KEYS = ('front_run_ms','back_run_ms','run_sum_ms','rgb_front_ms','bridge_and_back_ms',
        'detector_wall_ms','mpp_to_coarse_ms','mpp_to_final_ms','queue_to_pull_ms','rear_queue_ms',
        'wait_residual_ms','r0_queue_and_service_ms','rga_ms','decode_mpp_ms','decode_ms')

def collect(back):
    rows = {}
    windows = {}
    for rd in ROUNDS:
        for clip in CLIPS:
            path=HERE/'raw'/f'{rd}_{clip}_1_{back}'/f'live_1_1_{back}.json'
            doc=json.loads(path.read_text())
            assert doc['model']=='PhaseP2_rear_io_bound' and doc['phase']=='live'
            assert (doc['front_mask'],doc['back_mask'],doc['r0_mask'],doc['cross_inflight'])==(1,back,4,2)
            assert doc['full_motion_fast'] and doc['cross_frame'] and not doc['prioritize_current']
            assert doc['stats']['frequency_hz']==[10**9,10**9] and doc['stats']['source_frames']==120
            assert doc['stats']['outputs']==len(doc['frames'])
            windows[f'{rd}_{clip}']=dict(source=120,published=len(doc['frames']),
                refined=doc['stats']['actual_refined_frames'],candidates=doc['stats']['eligible_boxes'])
            for row in doc['frames']:
                assert row['pts']==doc['source_times'][row['frame']-1][0]
                assert abs(row['pts']-doc['source_reference_pts_ns'][row['frame']-1])<=2000
                key=(rd,clip,row['pts'])
                assert key not in rows
                row['run_sum_ms']=row['front_run_ms']+row['back_run_ms']
                row['detector_wall_ms']=(row['coarse']-row['rgb_start'])/1e6
                rows[key]=row
    return rows,windows

def stages(rows):
    return {k:stats(r[k] for r in rows) for k in KEYS}

def main():
    arms={}
    windows={}
    for arm,mask in [('single',1),('split',2)]:
        arms[arm],windows[arm]=collect(mask)
    common=sorted(arms['single'].keys() & arms['split'].keys())
    common_r0=[k for k in common if all(rs[k]['r0_boxes'] for rs in arms.values())]
    def describe(keys):
        return {'count':len(keys),**{a:stages([rs[k] for k in keys]) for a,rs in arms.items()}}
    result=dict(source_frames_per_arm=120*len(ROUNDS)*len(CLIPS),windows=windows,
        published={a:len(rs) for a,rs in arms.items()},positive={a:sum(r['r0_boxes']>0 for r in rs.values()) for a,rs in arms.items()},
        paired_all=describe(common),paired_refined=describe(common_r0),
        per_clip={clip:describe([k for k in common if k[1]==clip]) for clip in CLIPS},
        per_round={rd:describe([k for k in common if k[0]==rd]) for rd in ROUNDS},
        unpaired_coarse={a:stats(r['mpp_to_coarse_ms'] for r in rs.values()) for a,rs in arms.items()},
        unpaired_refined={a:stats(r['mpp_to_final_ms'] for r in rs.values() if r['r0_boxes']) for a,rs in arms.items()})
    (HERE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('published',result['published'],'paired',len(common),'paired refined',len(common_r0))
    for group,keys in [('paired_all',('front_run_ms','back_run_ms','run_sum_ms','detector_wall_ms','mpp_to_coarse_ms','wait_residual_ms','queue_to_pull_ms')),('paired_refined',('mpp_to_final_ms',))]:
        for key in keys:
            print(key,[(round(result[group][a][key]['mean'],2),round(result[group][a][key]['p95'],2)) for a in arms])
if __name__=='__main__':
    main()
