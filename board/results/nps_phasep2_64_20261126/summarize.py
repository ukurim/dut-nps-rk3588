"""Compare the two production backends, stratifying source coverage and positive R0 frames."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'nps_single_r0_20261126'
sys.path[:0]=[str(PREV),str(PREV/'mpp_main_h264')]
from summarize_ab import fixed_gt
from summarize_runs import dist,pooled

def read(stage,clip,policy,arm):
    directory=HERE/'raw'/f'{stage}_{clip}_{policy}_{arm}'
    file,=directory.glob(('fixed' if stage=='fixed' else 'live')+'_1_*.json')
    d=json.loads(file.read_text())
    assert d['model']==('LateBoth64' if arm=='late' else 'PhaseP2_64') and d['r0_mask']==4
    assert d['cross_frame']==(policy=='coverage') and d['full_motion_fast']
    assert d['split_backend']==('parallel' if arm=='late' else 'monolithic')
    assert d['stats']['source_frames']==120 and d['stats']['frequency_hz']==[10**9,10**9]
    assert d['stats']['frame_ids']==sorted(set(d['stats']['frame_ids']))
    assert all(r['pts']==d['source_times'][r['frame']-1][0] for r in d['frames'])
    return file,d

def main():
    groups=defaultdict(list);pairs=defaultdict(list);actual=defaultdict(list);gt={};fixed={}
    for policy in ('latency','coverage'):
        for clip in (1,4,15):
            for stage in ('fixed','live1','live2'):
                windows={arm:read(stage,clip,policy,arm) for arm in ('late','phase')}
                assert len({str(d['source_reference_pts_ns']) for _,d in windows.values()})==1
                for arm,(p,d) in windows.items():
                    for label in ('all',str(clip)):
                        groups[(stage.rstrip('12'),policy,arm,label)].append((p,d))
                    if stage!='fixed':groups[(stage,policy,arm,'by_round')].append((p,d))
                    if stage=='fixed':
                        assert d['stats']['frame_ids']==list(range(1,121))
                        results=[r['detections'] for r in d['frames']]
                        assert fixed.setdefault((arm,clip),results)==results, (arm,clip,'fixed scheduler changed outputs')
                        gt.setdefault(arm,{})[str(clip)]=fixed_gt(clip,d)
                if stage=='fixed':continue
                left,right=({r['frame']:r for r in windows[arm][1]['frames']} for arm in ('late','phase'))
                for frame in left.keys() & right.keys():
                    for arm,a in (('late',left[frame]),('phase',right[frame])):
                        pairs[policy,arm].append(a['mpp_to_coarse_ms'])
                        if left[frame]['r0_boxes'] and right[frame]['r0_boxes']:
                            actual[policy,arm].append(a['mpp_to_final_ms'])
    out={'fixed_eval':gt,'samples':{},'paired_live':{}}
    for (stage,policy,arm,label),windows in groups.items():
        v=pooled(windows)
        for k in ('rga_ms','decode_ms','decode_mpp_ms','rgb_front_ms','wait_residual_ms','bridge_and_back_ms','front_run_ms','back_run_ms','motion_ms'):
            v['stages'][k]=dist(r[k] for _,d in windows for r in d['frames'])
        out['samples'].setdefault(stage,{}).setdefault(policy,{}).setdefault(arm,{})[label]=v
    for key,records in pairs.items():
        policy,arm=key
        out['paired_live'].setdefault(policy,{})[arm]=dict(mpp_to_coarse=dist(records),mpp_to_actual_refined=dist(actual[key]))
    for arm,scores in gt.items():
        totals=Counter()
        for s in scores.values():totals.update(s)
        scores['all']=dict(totals)
    (HERE/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    for mode,arms in out['samples']['live'].items():
        for a,by_clip in arms.items():
            s=by_clip['all']
            print(mode,a,s['published'],s['stages']['mpp_to_coarse_ms'],s['mpp_to_actual_refined_ms'])
if __name__=='__main__':main()
