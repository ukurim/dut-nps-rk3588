"""Compare NPS motion scheduling against one interleaved, fixed-weight baseline."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from summarize import stats
from summarize_gray_sched import read_window
from summarize_pyramid_serial import DIFF_FIELDS

HERE=Path(__file__).resolve().parent
DATA=HERE/'gmc_latency'
ARMS=('baseline','resize','worker','pinned','combined')
FRAMES={1:309,4:240,15:240}
STAGES=('gray_ms','resize_ms','diff_mask_ms','blur_ms','lk_after_gray_ms','motion_ms',
        'wait_residual_ms','queue_to_pull_ms','mpp_to_coarse_ms','mpp_to_final_ms')


def load(phase,rounds,arm):
    rows={}
    for rd in rounds:
        for clip,live_frames in FRAMES.items():
            folder=DATA/phase/f'{rd}_{clip}_{arm}'
            assert (folder/'complete').exists(),folder
            d=json.loads((folder/f'{phase}_1_1_2.json').read_text())
            expected=120 if phase=='fixed' else live_frames
            assert d['model']=='nps_p234_schedule_p34_on_r0' and d['phase']==phase
            assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'])==(1,2,4,2)
            assert d['full_motion_fast'] and d['stats']['frequency_hz']==[10**9,10**9]
            assert d['stats']['source_frames']==expected and d['stats']['outputs']==len(d['frames'])
            assert 0<len(d['frames'])<=expected
            serial=json.loads((folder/'resize_dispatch.json').read_text())
            assert all((count>0)==(arm in ('resize','combined')) for count in serial.values()),folder
            gmc=json.loads((folder/'gmc_dispatch.json').read_text())
            assert all(gmc.values()),folder
            for f in d['frames']:
                frame=f['frame']
                assert f['pts']==d['source_times'][frame-1][0]
                key=(rd,clip,frame)
                assert key not in rows,key
                f['gray_ms']=(f['gray_ready']-f['lk_start'])/1e6
                rows[key]=f
    return rows


def describe(rows):
    results={}
    for stage in STAGES:
        values=[row[stage] for row in rows if stage!='mpp_to_final_ms' or row['r0_boxes']]
        if values:
            results[stage]=dict(n=len(values),**stats(values),max=max(values),
                                above_30=sum(v>30 for v in values),above_100=sum(v>100 for v in values))
    results['motion_stage_above_30']=sum(
        max(row[s] for s in ('gray_ms','resize_ms','diff_mask_ms','blur_ms','lk_after_gray_ms'))>30
        for row in rows)
    return results


def fixed_result(rows):
    baseline=rows['baseline']
    assert len(baseline)==360
    mismatches={}
    for arm in ARMS[1:]:
        data=rows[arm]
        assert data.keys()==baseline.keys()
        mismatches[arm]={field:sum(data[k][field]!=baseline[k][field] for k in baseline)
                         for field in DIFF_FIELDS}
    return mismatches


def scheduler_window(window):
    arm,round_id,clip,folder=window
    events,_=read_window(round_id,clip,folder)
    return arm,events


def scheduler(phase,rounds):
    windows=[(arm,rd,clip,DATA/phase/f'{rd}_{clip}_{arm}')
             for arm in ARMS for rd in rounds for clip in FRAMES]
    if any(not (folder/'scheduler.txt').is_file() for _,_,_,folder in windows):
        return None
    samples={arm:[] for arm in ARMS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for arm,events in pool.map(scheduler_window,windows):
            samples[arm].extend(events)
    result={}
    for arm,events in samples.items():
        result[arm]={}
        for kind in ('GrayResizeHalf','ResidualResize'):
            spans=[s for s in events if s['kind']==kind]
            if kind=='ResidualResize' and arm in ('pinned','combined'):
                assert all(s['cpu_begin']==s['cpu_end']==7 for s in spans),arm
            if arm in ('resize','combined'):
                assert spans and all(s['body_count']<=1 for s in spans),(arm,kind)
            result[arm][kind]=dict(
                samples=len(spans),off_cpu_over_10=sum(s['owner_off_cpu_ms']>10 for s in spans),
                off_cpu_max=max(spans,key=lambda s:s['owner_off_cpu_ms']),
                runnable_gap_max=max(spans,key=lambda s:s['longest_runnable_gap_ms']),
                wall_max=max(spans,key=lambda s:s['wall_ms']))
    return result


def summarize(phase,rounds):
    rows={arm:load(phase,rounds,arm) for arm in ARMS}
    common=sorted(set.intersection(*(set(data) for data in rows.values())))
    refined=[k for k in common if all(data[k]['r0_boxes'] for data in rows.values())]
    expected=360 if phase=='fixed' else sum(FRAMES.values())*len(rounds)
    result=dict(expected_per_arm=expected,published={a:len(d) for a,d in rows.items()},
                dropped={a:expected-len(d) for a,d in rows.items()})
    if phase=='fixed':
        result['differences']=fixed_result(rows)
        return result
    result['paired_coarse']={a:describe([data[k] for k in common]) for a,data in rows.items()}
    result['paired_refined']={a:describe([data[k] for k in refined]) for a,data in rows.items()}
    result['all_published']={a:describe(list(data.values())) for a,data in rows.items()}
    result['by_round']={rd:{a:describe([data[k] for k in common if k[0]==rd]) for a,data in rows.items()}
                        for rd in rounds}
    result['by_clip']={clip:{a:describe([data[k] for k in common if k[1]==clip]) for a,data in rows.items()}
                       for clip in FRAMES}
    result['scheduler']=scheduler(phase,rounds)
    return result


if __name__=='__main__':
    for phase in sys.argv[1:]:
        assert phase in ('fixed','live')
        result=summarize(phase,(1,) if phase=='fixed' else (1,2))
        (HERE/f'gmc_latency_{phase}_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(phase,result['published'],result['dropped'])
        if phase=='fixed':
            print(result['differences'])
            assert all(not any(d.values()) for d in result['differences'].values())
        else:
            for arm in ARMS:
                data=result['paired_coarse'][arm]['mpp_to_coarse_ms']
                final=result['paired_refined'][arm]['mpp_to_final_ms']
                print(arm,'coarse',data['p95'],data['p99'],'refined',final['p95'],final['p99'])
