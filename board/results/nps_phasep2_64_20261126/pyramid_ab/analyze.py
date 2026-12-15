"""Aggregate real-time replay, matched source frames, and fixed-frame numeric parity."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gate_ab'))
from summarize_gate import stats

ARMS=('stock','alias')
STAGES=('rga_ms','queue_to_pull_ms','rgb_front_ms','rear_queue_ms','wait_residual_ms','bridge_and_back_ms',
        'back_run_ms','lk_after_gray_ms','residual_ms','motion_ms')
PYR=('wall_ms','owner_ms','process_ms','prior_to_build_ms','gray_ms','prior_motion_overlap_ms',
     'pyramid_before_flow_ms','voluntary_switches','involuntary_switches','minor_faults','major_faults')

def read(folder,run,clip,arm):
    mode=folder.split('_')[-1]
    phase='fixed' if mode=='fixed' else 'live'
    path=HERE/folder/f'{run}_{clip}_{arm}'/f'{phase}_1_1_2.json'
    doc=json.loads(path.read_text())
    assert (doc['r0_mask'],doc['front_mask'],doc['back_mask'],doc['cross_inflight'])==(4,1,2,2)
    shared=arm in ('alias','native','serial')
    assert doc['model']=='PhaseP2_external_'+('alias' if shared else 'stock') and doc['full_motion_fast']
    assert doc['stats']['source_frames']==120 and doc['stats']['frequency_hz']==[10**9,10**9]
    ids=doc['stats']['frame_ids']
    assert ids==sorted(set(ids))
    for row in doc['frames']:
        assert row['pts']==doc['source_times'][row['frame']-1][0]
        assert ('pyramid' in row)==(mode!='clean')
        row.update(run=run,clip=clip)
        if 'pyramid' in row:
            p=row['pyramid']
            assert p['end']>=p['begin']>=row['gray_ready']
            assert p['input_alias']==int(shared)
            assert p['mats']==8
            row.update(wall_ms=(p['end']-p['begin'])/1e6,owner_ms=p['owner_cpu']/1e6,process_ms=p['process_cpu']/1e6,
                       prior_to_build_ms=(p['begin']-row['gray_ready'])/1e6,gray_ms=(row['gray_ready']-row['lk_start'])/1e6,
                       pyramid_before_flow_ms=(row['motion_native']['flow_end']-row['motion_native']['pyramid_end'])/1e6,
                       prior_motion_overlap_ms=max(0,min(p['worker_entry'],p['prior_worker_exit'])-row['rgb_start'])/1e6)
            row.update({key:p[key] for key in PYR if key in p})
    return doc

def describe(rows,trace):
    pos=[r for r in rows if r['r0_boxes']]
    result=dict(published=len(rows),refined=len(pos),candidate_boxes=sum(r['r0_boxes'] for r in rows),
                coarse=stats(r['mpp_to_coarse_ms'] for r in rows),refined_ms=stats(r['mpp_to_final_ms'] for r in pos),
                stages={k:stats(r[k] for r in rows) for k in STAGES})
    if trace:
        tail=sorted(pos,key=lambda r:-r['mpp_to_final_ms'])[:math.ceil(len(pos)*.05)]
        result['pyramid']={k:stats(r[k] for r in rows) for k in PYR}
        result['slowest_refined']={k:stats(r[k] for r in tail) for k in PYR+STAGES+('mpp_to_final_ms',)}
        result['mat_same_address_histogram']=dict(Counter(r['pyramid']['reused'] for r in rows))
        result['input_alias_frames']=sum(r['pyramid']['input_alias'] for r in rows)
        result['over_10_ms']=sum(r['wall_ms']>10 for r in rows)
    return result

def window_table(left,right,trace,arms=ARMS):
    a,b=({(r['run'],r['clip'],r['frame']):r for r in rows} for rows in (left,right))
    ids=sorted(a.keys()&b.keys())
    assert all(a[i]['pts']==b[i]['pts'] for i in ids)
    pos=[i for i in ids if a[i]['r0_boxes'] and b[i]['r0_boxes']]
    paired={arm:dict(coarse=stats(rows[i]['mpp_to_coarse_ms'] for i in ids),
                     refined_ms=stats(rows[i]['mpp_to_final_ms'] for i in pos))
            for arm,rows in zip(arms,(a,b))}
    if trace:
        def event(row):
            return {k:row[k] for k in ('run','clip','frame','r0_boxes','wall_ms','owner_ms','process_ms','minor_faults',
                        'involuntary_switches','voluntary_switches','gray_ms','prior_to_build_ms','rear_queue_ms',
                        'wait_residual_ms','mpp_to_coarse_ms','mpp_to_final_ms','queue_to_pull_ms','prior_motion_overlap_ms')}
        for arm,rows in zip(arms,(a,b)):
            events=[]
            for i in sorted(rows,key=lambda k:-rows[k]['wall_ms'])[:12]:
                j=(i[0],i[1],i[2]+1)
                events.append(dict(trigger=event(rows[i]),next_source=event(rows[j]) if j in rows else None))
            paired[arm]['longest_pyramids']=events
        paired['previous_outlier_frames']={arm:[event(rows[i]) for i in rows if i[1]==1 and i[2] in (83,84)] for arm,rows in zip(arms,(a,b))}
    return paired

def parity(prefix='',arms=ARMS):
    output={}
    for clip in (1,4,15):
        a,b=(read(prefix+'fixed',1,clip,arm) for arm in arms)
        archived=HERE.parent/'gate_ab/raw'/f'fixed_{clip}_external'/'fixed_1_1_2.json'
        baseline=json.loads(archived.read_text())['frames']
        assert all(d['stats']['frame_ids']==list(range(1,121)) for d in (a,b))
        mismatches=Counter()
        compared=0
        for left,right,prior in zip(a['frames'],b['frames'],baseline):
            for k in ('residual_sha256','affine_hex'):
                mismatches[k]+=left['pyramid'][k]!=right['pyramid'][k]
            for k in ('detections','coarse_boxes'):
                mismatches[k]+=left[k]!=right[k]
                mismatches['archived_'+k]+=left[k]!=prior[k]
            assert right['pyramid']['checked_mats']==8
            compared+=8
        assert not any(mismatches.values()),mismatches
        output[clip]=dict(frames=len(b['frames']),padded_mats=compared,differences=dict(mismatches),
                          boxes=sum(len(r['detections']) for r in b['frames']))
    return output

def collect(prefix='',arms=ARMS):
    output={'fixed':parity(prefix,arms)}
    for mode in ('trace','clean'):
        rows={arm:[] for arm in arms}
        for rnd in (1,2):
            for clip in (1,4,15):
                docs=[read(prefix+mode,rnd,clip,arm) for arm in arms]
                assert docs[0]['source_reference_pts_ns']==docs[1]['source_reference_pts_ns']
                for arm,d in zip(arms,docs):rows[arm].extend(d['frames'])
        output[mode]=dict(arms={arm:describe(seq,mode=='trace') for arm,seq in rows.items()},
                          paired=window_table(*[rows[arm] for arm in arms],mode=='trace',arms),
                          windows={f'{rnd}_{clip}':{arm:describe([r for r in rows[arm] if r['run']==rnd and r['clip']==clip],False)
                                                    for arm in arms} for rnd in (1,2) for clip in (1,4,15)},
                          rounds={rnd:{arm:describe([r for r in rows[arm] if r['run']==rnd],False) for arm in arms} for rnd in (1,2)})
    return output

def micro():
    result={}
    for size in ('1920x1080','1280x960'):
        result[size]={}
        for arm in ARMS:
            records=[]
            for rnd in (1,2):
                with (HERE/'micro'/f'{size}_{rnd}_{arm}.csv').open() as f:
                    records.extend(r for r in csv.DictReader(f) if int(r['frame'])>2)
            def series(key):return [int(r[key]) for r in records]
            result[size][arm]={k:dict(Counter(series(k))) for k in ('resize_mat_allocs','resize_mat_bytes','pyramid_mat_allocs','pyramid_mat_bytes','stable','alias')}
            for label,keys in [('pyramid_ms',['pyramid_ns']),('prepare_and_build_ms',['resize_ns','pyramid_ns']),('owner_ms',['owner_ns']),('process_ms',['process_ns'])]:
                result[size][arm][label]=stats(sum(int(r[k]) for k in keys)/1e6 for r in records)
    return result

def thread_probe():
    output={}
    for workers in (1,2,4):
        records=[]
        for run in (1,2):
            with (HERE/'micro'/f'threads_{run}_{workers}.csv').open() as f:
                records.extend(r for r in csv.DictReader(f) if int(r['frame'])>2)
        output[workers]={k:stats(int(row[k])/1e6 for row in records) for k in ('pyramid_ns','owner_ns','process_ns')}
    return output

if __name__=='__main__':
    if '--level0' in sys.argv:
        out=collect('level0_',('native','serial'))
        filename='level0_results.json'
    else:
        out=collect()
        out['isolated']=micro()
        out['isolated_thread_count_ms']=thread_probe()
        filename='results.json'
    (HERE/filename).write_text(json.dumps(out,indent=2)+'\n')
