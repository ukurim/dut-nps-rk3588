"""Aggregate DUT windows without mixing clip pacing, output endpoints or processing history."""
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean

HERE=Path(__file__).resolve().parent
DIRS={
    'memory':'optimization_stage1/timing','cross':'optimization_stage2','unpaced':'optimization_unpaced',
    'cpp':'optimization_stage3/timing','same_post':'optimization_stage3/same_post',
    'partition':'optimization_stage4/timing','finalist':'optimization_finalist','long':'optimization_long',
    'unpaced_latest':'optimization_unpaced_latest','depth':'optimization_depth','warm':'optimization_warm',
    'same_post_balanced':'optimization_stage3/reverse_order','depth_balanced':'optimization_depth_reverse',
    'finalist_balanced':'optimization_finalist_reverse','long_warm':'optimization_long_warm',
}


def load(path):
    return json.loads(path.read_bytes())


def stats(vals):
    a=sorted(vals)
    if not a:
        return None
    def pct(f):
        i=(len(a)-1)*f
        j=int(i)
        return a[j]+(i-j)*(a[min(j+1,len(a)-1)]-a[j])
    return dict(n=len(a),mean=mean(a),p50=pct(.5),p95=pct(.95),p99=pct(.99),max=a[-1])


def intersection(a,b):
    return max(0,min(a[1],b[1])-max(a[0],b[0]))/1e6


def resources(path,start,end,tick_hz):
    file=path.with_suffix('.resources.jsonl')
    if not file.exists():
        return None
    rows=[json.loads(line) for line in file.read_text().splitlines()]
    win=[r for r in rows if start<=r['ns']<=end]
    if len(win)<2:
        return None
    a,b=win[0],win[-1]
    elapsed=(b['ns']-a['ns'])/1e9
    threads=defaultdict(list)
    for row in win:
        for tid,tick in row['thread_ticks'].items():
            threads[tid].append((row['ns'],tick))
    tick_deltas=[(r[-1][1]-r[0][1]) for r in threads.values()]
    clocks=[(r['npu_hz'],*[x for x in r['cpu_khz'].values() if x]) for r in win]
    return dict(samples=len(win), cpu_pct=(b['cpu_ticks']-a['cpu_ticks'])/tick_hz/elapsed*100,
                threads_with_ticks=len(threads), most_thread_cpu_ms=[t/tick_hz*1000 for t in sorted(tick_deltas,reverse=True)[:6]],
                rss_peak_mib=max(r['rss_bytes'] for r in win)/2**20,
                dma_fd_peak_mib=max((r['dma_fd_bytes'] or 0 for r in win))/2**20,
                npu_util_pct=[mean(v) for v in zip(*(r['npu_util_pct'] for r in win if r['npu_util_pct']))],
                npu_mhz=sorted({c[0]/1e6 for c in clocks if c[0]}),
                cpu_mhz=sorted({v/1000 for c in clocks for v in c[1:]}),
                temp_max_c={k:max(r['temperature_mc'][k] for r in win if r['temperature_mc'][k] is not None)/1000
                            for k,v in b['temperature_mc'].items() if v is not None})


def examine(directory,key):
    groups=defaultdict(list)
    manifest=load(directory/'manifest.json')
    for path in sorted(directory.glob('[0-9]*.json')):
        rate,round_no,arm=path.stem.split('_',2)
        if key=='cross' and rate=='0':  # Legacy capture still applied 25 Hz timing in these windows.
            continue
        data=load(path)
        groups[rate,arm].append((int(round_no),path,data))
    out={}
    for (rate,arm),runs in groups.items():
        rows=sum((r['frames'] for _,_,r in runs),[])
        windows=[]
        overlaps=[]
        for round_no,path,r in runs:
            frames=r['frames']
            first,last=r['source_times'][0][1],frames[-1]['coarse']
            original=manifest.get('original_pts_ns_by_source_frame')
            if original:
                rate_scale=25/int(rate) if int(rate) else 1
                assert len(r['source_times'])==r['frames_in']
                assert all(abs(s[0]-round(p*rate_scale))<=2000 for s,p in zip(r['source_times'],original))
            overlap=[intersection(a['rear_run_ns'],b['front_run_ns']) for a,b in zip(frames,frames[1:])]
            overlaps.extend(overlap)
            missing=sorted(set(range(1,r['frames_in']+1))-{f['frame'] for f in frames})
            assert len(missing)+len(frames)==r['frames_in']
            assert all(f['previous_pts']==p['pts'] for p,f in zip(frames,frames[1:]))
            windows.append(dict(round=round_no, published=len(frames),source=r['frames_in'],
                                drops=missing,duration_s=(last-first)/1e9,
                                ingress_interval_ms=stats((b[1]-a[1])/1e6 for a,b in zip(r['source_times'],r['source_times'][1:])),
                                e2e=stats(f['mpp_to_coarse_ms'] for f in frames),
                                resources=resources(path,first,last,manifest['clock_ticks'])))
        out[f'{rate}_{arm}']=dict(
            rounds=windows,
            published=len(rows),source=sum(w['source'] for w in windows),
            fps=len(rows)/sum(w['duration_s'] for w in windows),
            within_period=(sum(r['mpp_to_coarse_ms']<=1000/int(rate) for r in rows) if int(rate) else None),
            stages={k:stats(r[k] for r in rows if k in r) for k in rows[0] if k.endswith('_ms')},
            overlap=dict(pairs=len(overlaps),positive=sum(v>0 for v in overlaps),spans_ms=stats(overlaps)),
            dma_bound_bytes=runs[0][-1]['dma_bound_bytes'])
    return out


def diagnostic(folder):
    data=load(folder/'replay.json')
    trace=(folder/'irq.trace').read_text()
    stats_text=(folder/'trace_stats.txt').read_text()
    assert not any(int(x) for x in re.findall(r'(?:overrun|dropped events):\s*(\d+)',stats_text,re.I))
    irq_ids=[int(s) for s in re.findall(r'^\s*(\d+):.*fdab0000.npu', (folder/'interrupts.txt').read_text(),re.M)]
    timeline=defaultdict(list)
    for t,irq in re.findall(r'(\d+\.\d+): irq_handler_entry: irq=(\d+) name=fdab0000\.npu',trace):
        timeline[int(irq)].append(round(float(t)*1e9))
    submissions=[]
    for tid,mask,start,end,hw in re.findall(r'DUT_SUBMIT (\d+) (\d+) (\d+) (\d+) (\d+)',(folder/'submits.log').read_text()):
        tid,mask,start,end,hw=map(int,(tid,mask,start,end,hw))
        if mask not in (1,2,4) or not 0<hw<=end-start:
            continue
        irq=irq_ids[mask.bit_length()-1]
        hits=[t for t in timeline[irq] if start+hw-2000<=t<=end+2000]
        matching={}
        if len(hits)==1:
            matching=dict(irq_ns=hits[0],device=[hits[0]-hw,hits[0]])
        submissions.append(dict(tid=tid,mask=mask,start=start,end=end,hw_ns=hw,**matching))
    def measured(left, right):
        groups=[]
        for row,key,mask in (left,right):
            lo,hi=row[key]
            groups.append([s for s in submissions if s['mask']==mask and lo<=s['start']<s['end']<=hi])
        best=0.
        estimated=0.
        for a in groups[0]:
            for b in groups[1]:
                span=max(a['end'],b['end'])-min(a['start'],b['start'])
                best=max(best,(a['hw_ns']+b['hw_ns']-span)/1e6)
                if 'device' in a and 'device' in b:
                    estimated=max(estimated,intersection(a['device'],b['device']))
        return dict(left_frame=left[0]['frame'],right_frame=right[0]['frame'],lower_bound_ms=best,
                    irq_aligned_ms=estimated,api_overlap_ms=intersection(left[0][left[1]],right[0][right[1]]))

    frames=data['frames']
    cases={'adjacent_frames':[measured((a,'rear_run_ns',2),(b,'front_run_ns',1))
                             for a,b in zip(frames,frames[1:])]}
    if 'encoder_run_ns' in frames[0]:
        cases['rgb_and_encode']=[measured((r,'front_run_ns',1),(r,'encoder_run_ns',2)) for r in frames]
        cases['p3_and_p45']=[measured((r,'rear_run_ns',2),(r,'other_head_run_ns',4)) for r in frames]
    pairs=cases['adjacent_frames']
    events=[]
    base=frames[0]['ingress']
    spans=(('front_run_ns','RGB',1),('rear_run_ns','rear / P3',2),
           ('encoder_run_ns','Encode',2),('other_head_run_ns','P4/P5',4))
    for row in frames:
        for key,label,mask in spans:
            if key not in row:
                continue
            lo,hi=row[key]
            name=f"{label} · source frame {row['frame']}"
            lane=mask.bit_length()-1
            for s in submissions:
                if s['mask']==mask and 'device' in s and lo<=s['start']<s['end']<=hi:
                    a,b=s['device']
                    events.append(dict(ph='X',pid=1,tid=lane,name=name,ts=(a-base)/1000,dur=(b-a)/1000,
                                       args=dict(frame=row['frame'],pts=row['pts'],hw_ns=s['hw_ns'])))
            events.append(dict(ph='X',pid=2,tid=lane,name=name,ts=(lo-base)/1000,dur=(hi-lo)/1000))
    for pid,label in ((1,'Driver HW time aligned to IRQ'),(2,'RKNN API')):
        events.append(dict(ph='M',pid=pid,tid=0,name='process_name',args=dict(name=label)))
        for i in range(3):
            events.append(dict(ph='M',pid=pid,tid=i,name='thread_name',args=dict(name=f'NPU Core {i}')))
    (HERE/f'{folder.name}_timeline.json').write_text(json.dumps(dict(traceEvents=events))+'\n')
    return dict(submits=len(submissions),irq_matched=sum('irq_ns' in s for s in submissions),
                proven_pairs=sum(p['lower_bound_ms']>0 for p in pairs),
                proven_overlap_ms=stats(p['lower_bound_ms'] for p in pairs),
                cases={k:dict(pairs=v,proven=sum(s['lower_bound_ms']>0 for s in v),
                              max_lower_bound_ms=max(s['lower_bound_ms'] for s in v)) for k,v in cases.items()},
                submissions=submissions)


if __name__=='__main__':
    summary={k:examine(HERE/d,k) for k,d in DIRS.items() if (HERE/d/'manifest.json').exists()}
    for p in sorted(HERE.glob('optimization_trace_*')):
        if (p/'irq.trace').exists():
            summary[p.name]=diagnostic(p)
    (HERE/'optimization_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for k,d in summary.items():
        if k.startswith('optimization_trace_'):
            print(k,d['proven_pairs'],d['proven_overlap_ms'])
            continue
        for arm,v in sorted(d.items()):
            a=v['stages']['mpp_to_coarse_ms']
            print(k,arm,f"{v['published']}/{v['source']}",round(v['fps'],2),
                  *(round(a[n],2) for n in ('mean','p50','p95','p99','max')))
