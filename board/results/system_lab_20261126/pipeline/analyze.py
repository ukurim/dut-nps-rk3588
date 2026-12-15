"""Summarize completed windows. Latency percentiles use frame samples, never window percentiles."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
STAGES={
 'mpp_decode':('ingress','decoded'),'pull_queue':('decoded','pulled'),'full_rgb':('pulled','ready'),
 'rgb_pack':('prefix_start','g0_input_ready'),'front':('g0_input_ready','prefix_end'),
 'lk_elapsed':('lk_start','lk_end'),'join_wait':('prefix_end','joined'),
 'suffix':('joined','suffix_end'),'post':('suffix_end','coarse'),
 'track_queue':('coarse','association_start'),'first_after_coarse':('coarse','first_published'),
 'postfirst':('first_published','end'),'coarse_age':('ingress','coarse'),
 'first_age':('ingress','first_published'),'final_age':('ingress','end'),
 'slot_wait':('slot_wait_start','slot_wait_end')}
DURATIONS=('cpd_ms','bot_ms','identity_ms')
def stats(values):
    x=sorted(values)
    if not x:return None
    def q(p):
        i=p*(len(x)-1)
        lo=int(i)
        return x[lo]+(x[min(lo+1,len(x)-1)]-x[lo])*(i-lo)
    return dict(mean=round(mean(x),4),**{k:round(q(p),4) for k,p in [('p50',.5),('p95',.95),('p99',.99)]})

def readcsv(path):
    with path.open() as f:return list(csv.DictReader(f))
def writecsv(path,records):
    if not records:return
    keys=list(dict.fromkeys(k for row in records for k in row))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(records)
def summary(runs):
    rows=[row for run in runs for row in run['rows']]
    done=[r for r in rows if r['published']]
    samples=[s for run in runs for s in run['samples']]
    resource={}
    total_ticks=sum(r['cpu'][0] for r in runs)
    total_cpu_span=sum(r['cpu'][1] for r in runs)
    resource['process_cpu_pct']=round(100*total_ticks/total_cpu_span,2) if total_cpu_span else None
    for key in ['core0_pct','core1_pct','core2_pct','rss_mib','npu_hz','npu_temp_c']:
        vals=[s[key] for s in samples if s[key] is not None]
        resource[key]=stats(vals)
        if vals:resource[key].update(min=min(vals),max=max(vals))
    resource['samples']=len(samples)
    return dict(source=len(rows),published=len(done),dropped=len(rows)-len(done),
        refined_frames=sum(bool(r['refined']) for r in done),boxes=sum(r['refined'] for r in done),
        publish_fps=round(len(done)/sum(r['span_s'] for r in runs),3),
        stages={k:stats(r[k] for r in done) for k in [*STAGES,*DURATIONS,'pack_p2','residual_lut','back_api']},
        refined_age=stats(r['final_age'] for r in done if r['refined']),
        deadlines=dict(first_within_33ms=sum(r['first_age']<=1000/30 for r in done),
                       final_within_33ms=sum(r['final_age']<=1000/30 for r in done if r['refined']),
                       final_over_50ms=sum(r['final_age']>50 for r in done if r['refined'])),resources=resource)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,default=HERE/'raw')
    ap.add_argument('--out',type=Path,default=HERE/'analysis')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    runs=defaultdict(list)
    fixed=defaultdict(dict)
    frames=[]
    batches=[]
    for m in sorted(args.raw.glob('*/*/*/done.json')):
        folder=m.parent
        meta=json.loads(m.read_bytes())
        phase,clip,arm=(meta[k] for k in ('phase','clip','arm'))
        data=json.loads((folder/(clip+'.json')).read_bytes())
        fby={r['frame']:r for r in data['frames']}
        bridge={int(r['frame']):r for r in readcsv(folder/'bridge.csv')}
        assert len(bridge)==len(fby)
        raw=[]
        for i,(pts,ing,dec,sink) in enumerate(data['source_times_ns'],1):
            row=dict(phase=phase,clip=clip,arm=arm,source_frame=i,pts_ns=pts,ingress=ing,decoded=dec,appsink_arrival_ns=sink,published=int(i in fby))
            if i in fby:
                r=fby[i]
                row.update({k:v for k,v in r.items() if type(v) in (int,float,bool) and not k.endswith('validation')})
                row.update({k:(r[b]-r[a])/1e6 for k,(a,b) in STAGES.items()})
                z=bridge[i]
                for k,a,b in [('pack_p2','pack_start_ns','pack_end_ns'),('residual_lut','pack_end_ns','residual_ready_ns'),('back_api','residual_ready_ns','back_return_ns')]:
                    row[k]=(int(z[b])-int(z[a]))/1e6
                for z in r['chunks']:
                    batches.append(dict(phase=phase,clip=clip,arm=arm,source_frame=i,mask=z['mask'],valid=z['valid'],capacity=z['capacity'],batch_start_ns=z['start'],npu_api_start_ns=z['npu'][0],npu_api_end_ns=z['npu'][1],batch_end_ns=z['end']))
            raw.append(row)
        start=raw[0]['ingress']
        end=max(r['end'] for r in raw if r['published'])
        samples=[]
        for s in readcsv(folder/'resources.csv'):
            ns=int(s['ns'])
            if start<=ns<=end:
                v={k:float(s[k]) if s[k] else None for k in ('core0_pct','core1_pct','core2_pct','npu_hz')}
                v.update(ns=ns,ticks=int(s['cpu_ticks']),rss_mib=int(s['rss_kib'])/1024,npu_temp_c=int(s['npu_temp_mC'])/1000 if s['npu_temp_mC'] else None)
                samples.append(v)
        cpu=((samples[-1]['ticks']-samples[0]['ticks'])/meta['hz'],(samples[-1]['ns']-samples[0]['ns'])/1e9) if len(samples)>1 else (0,0)
        obj=dict(rows=raw,samples=samples,cpu=cpu,span_s=(end-start)/1e9)
        for group in (phase, 'five_live' if phase.startswith('live') else 'three_screen' if phase.startswith('screen') else 'two_queue' if phase.startswith('queue') else 'archived39' if phase.startswith('archive39') else 'depth_ab' if phase.startswith('depthcheck') else phase+'_all'):
            for key in ((group,arm,'all'),(group,arm,clip)):
                runs[key].append(obj)
        frames.extend(raw)
        if phase=='fixed':
            keys=('g0_lk_sha256','association_input_sha256','pre_f2_sha256')
            hashes={k:[r[k] for r in fby.values()] for k in keys}
            hashes.update({s:hashlib.sha256((folder/(clip+s)).read_bytes()).hexdigest() for s in ('.mot','.first.mot','.coarse.mot')})
            fixed[clip][arm]=hashes
    fixed_report={}
    yesterday=HERE.parents[1]/'lk_rescue_cpu_640/fixed'
    for c,arms in fixed.items():
        if 'base' not in arms or 'p2neon' not in arms:continue
        prev=yesterday/c/'lanes'
        original=json.loads((prev/(c+'.json')).read_bytes())['frames']
        fixed_report[c]={k:arms['base'][k]==arms['p2neon'][k] for k in arms['base']}
        if 'g0mask7' in arms:
            fixed_report[c]['vs_g0mask7']={k:arms['base'][k]==arms['g0mask7'][k] for k in arms['base']}
        fixed_report[c]['vs_20261125']={k:(arms['base'][k]==([r[k] for r in original] if not k.startswith('.') else hashlib.sha256((prev/(c+k)).read_bytes()).hexdigest())) for k in arms['base']}
    result={'groups':{'/'.join(k):summary(v) for k,v in sorted(runs.items())},'fixed_equal':fixed_report}
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    writecsv(args.out/'frames.csv',frames)
    writecsv(args.out/'r0_batches.csv',batches)
if __name__=='__main__':main()
