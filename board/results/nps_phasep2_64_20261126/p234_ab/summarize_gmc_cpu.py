"""Pair NPS hardware replays for CPU-affinity and OpenCV thread-count controls."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys

from summarize_gmc_latency import DIFF_FIELDS, FRAMES, describe, scheduler_window

HERE=Path(__file__).resolve().parent
SUITES={'affinity':('default','uavswarm'),'threads':('cv4','cv2','cv1'),'confirm':('cv4','cv3','cv2')}


def read(suite,phase):
    directory=HERE/'gmc_cpu'/suite/phase
    rounds=(1,) if phase=='fixed' else (1,2)
    rows={arm:{} for arm in SUITES[suite]}
    windows=[]
    for arm,data in rows.items():
        for rd in rounds:
            for clip,source_frames in FRAMES.items():
                expected=120 if phase=='fixed' else source_frames
                folder=directory/f'{rd}_{clip}_{arm}'
                assert (folder/'complete').exists(),folder
                doc=json.loads((folder/f'{phase}_1_1_2.json').read_text())
                assert doc['phase']==phase and doc['model']=='nps_p234_schedule_p34_on_r0'
                assert doc['stats']['source_frames']==expected and doc['stats']['frequency_hz']==[10**9]*2
                assert (doc['front_mask'],doc['back_mask'],doc['r0_mask'],doc['cross_inflight'])==(1,2,4,2)
                assert doc['full_motion_fast'] and doc['stats']['outputs']==len(doc['frames'])
                assert all(json.loads((folder/'gmc_dispatch.json').read_text()).values()),folder
                for frame in doc['frames']:
                    index=frame['frame']
                    assert frame['pts']==doc['source_times'][index-1][0]
                    key=(rd,clip,index)
                    assert key not in data
                    frame['gray_ms']=(frame['gray_ready']-frame['lk_start'])/1e6
                    data[key]=frame
                if phase=='live':
                    windows.append((arm,rd,clip,folder))
    return rows,windows


def sched_summary(windows):
    samples={}
    accepted=[]
    excluded=[]
    for window in windows:
        folder=window[3]
        with (folder/'scheduler.txt').open() as trace:
            header=''.join(next(trace,'') for _ in range(5))
        counts=re.search(r'entries-in-buffer/entries-written:\s*(\d+)/(\d+)',header)
        assert counts,folder
        if counts[1]==counts[2]:
            accepted.append(window)
        else:
            excluded.append(dict(window=folder.name,retained=int(counts[1]),written=int(counts[2])))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for arm,events in pool.map(scheduler_window,accepted):
            samples.setdefault(arm,[]).extend(events)
    result={}
    for arm,events in samples.items():
        result[arm]={}
        for kind in ('RGB2GRAY','GrayResizeHalf','ResidualResize'):
            spans=[s for s in events if s['kind']==kind]
            result[arm][kind]=dict(
                samples=len(spans),cpu_start=Counter(s['cpu_begin'] for s in spans),
                body_counts=Counter(s['body_count'] for s in spans),
                runnable_gap_max=max(spans,key=lambda s:s['longest_runnable_gap_ms']),
                over_10ms_off_cpu=sum(s['owner_off_cpu_ms']>10 for s in spans),
                wall_max=max(spans,key=lambda s:s['wall_ms']))
    return result,excluded


def summarize(suite,phase):
    rows,windows=read(suite,phase)
    expected=360 if phase=='fixed' else 2*sum(FRAMES.values())
    all_keys=sorted(set.intersection(*(set(data) for data in rows.values())))
    reference=rows[SUITES[suite][0]]
    out=dict(expected_per_arm=expected,published={a:len(d) for a,d in rows.items()},
             dropped={a:expected-len(d) for a,d in rows.items()})
    if phase=='fixed':
        assert all(len(data)==expected for data in rows.values())
        assert len(all_keys)==expected
        out['differences']={arm:{key:sum(data[k][key]!=reference[k][key] for k in all_keys)
                               for key in DIFF_FIELDS} for arm,data in rows.items()}
        return out
    refined=[k for k in all_keys if all(data[k]['r0_boxes'] for data in rows.values())]
    out.update(paired_coarse={a:describe([d[k] for k in all_keys]) for a,d in rows.items()},
               paired_refined={a:describe([d[k] for k in refined]) for a,d in rows.items()},
               all_published={a:describe(list(d.values())) for a,d in rows.items()},
               by_clip={clip:{a:describe([d[k] for k in all_keys if k[1]==clip]) for a,d in rows.items()}
                        for clip in FRAMES},
               by_round={rd:{a:describe([d[k] for k in all_keys if k[0]==rd]) for a,d in rows.items()}
                         for rd in (1,2)})
    if suite!='confirm' and '--skip-scheduler' not in sys.argv:
        out['scheduler'],out['scheduler_overflow']=sched_summary(windows)
    return out


if __name__=='__main__':
    suite,phase=sys.argv[1:3]
    report=summarize(suite,phase)
    (HERE/f'gmc_cpu_{suite}_{phase}_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(suite,phase,report['published'],report['dropped'])
    if phase=='fixed':
        print(report['differences'])
        assert all(not any(d.values()) for d in report['differences'].values())
    else:
        for arm in SUITES[suite]:
            c=report['paired_coarse'][arm]['mpp_to_coarse_ms']
            r=report['paired_refined'][arm]['mpp_to_final_ms']
            print(arm,'coarse',c['p95'],c['p99'],'refined',r['p95'],r['p99'],
                  'motion over 30ms',report['all_published'][arm]['motion_stage_above_30'])
