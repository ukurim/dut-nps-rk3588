"""Fixed output verification and frame-level paired latency analysis for native bridge A/B."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
sys.path.insert(0,str(LAB/'pipeline'))
from analyze import readcsv, stats, writecsv

CLIPS=('39','87','07')
HASHES=('g0_lk_sha256','association_input_sha256','pre_f2_sha256')
MOT=('.coarse.mot','.first.mot','.mot')
STAGES={'decode':('ingress','decoded'),'pull':('decoded','pulled'),'rgb_ready':('pulled','ready'),
        'pack':('prefix_start','g0_input_ready'),'front':('g0_input_ready','prefix_end'),
        'join':('prefix_end','joined'),'back':('joined','suffix_end'),'input_to_suffix':('g0_input_ready','suffix_end'),
        'nms':('suffix_end','coarse'),'coarse':('ingress','coarse'),
        'first':('ingress','first_published'),'end':('ingress','end'),'first_to_final':('first_published','end')}
METRICS=list(STAGES)+['refined_end']
def save(p,r):
    p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')

def fixed_data(folder,c,tensors):
    data=json.loads((folder/(c+'.json')).read_bytes())
    rows=data['frames']
    ids=[r['frame'] for r in rows]
    assert ids==list(range(1,len(data['source_times_ns'])+1))
    keys={k:[r[k] for r in rows] for k in HASHES}
    if tensors:
        hs=readcsv(folder/'heads.csv')
        assert [int(h['frame']) for h in hs]==ids
        for level in (2,3,4):
            for kind in ('reg','cls'):
                key=f'{kind}_p{level}';keys['head_'+key]=[h[key] for h in hs]
    for suffix in MOT:keys[suffix]=hashlib.sha256((folder/(c+suffix)).read_bytes()).hexdigest()
    return keys,ids

def verify_fixed(root,alt):
    result={}
    for c in CLIPS:
        a,ids=fixed_data(root/'fixed'/c/'base',c,True)
        b,ib=fixed_data(root/'fixed'/c/alt,c,True)
        assert ids==ib
        checks={}
        for k in a:
            equal=a[k]==b[k]
            diff=[i for i,x,y in zip(ids,a[k],b[k]) if x!=y] if isinstance(a[k],list) else []
            checks[k]={'equal':equal,'different_source_frames':diff} if isinstance(a[k],list) else {'equal':equal}
        archival=LAB/'pipeline/raw/fixed'/c/'base'
        old_matches=None
        if (archival/(c+'.json')).exists():
            previous,old_ids=fixed_data(archival,c,False)
            old_matches={k:old_ids==ids and a[k]==previous[k] for k in previous}
        result[c]=dict(frames=len(ids),checks=checks,archived_baseline_equal=old_matches,
            passed=all(x['equal'] for x in checks.values()) and (old_matches is None or all(old_matches.values())))
    return result

def load(root,ph,c,a):
    path=root/ph/c/a
    meta=json.loads((path/'done.json').read_text())
    d=json.loads((path/(c+'.json')).read_bytes())
    idx={r['frame']:r for r in d['frames']}
    assert len(idx)==len(d['frames'])==meta['frames']
    src=d['source_times_ns']
    assert len(src)==meta['source_frames']
    rows=[];prev=0
    for i,(pts,ing,dec,sink) in enumerate(src,1):
        row=dict(phase=ph,clip=c,arm=a,source=i,previous=prev,published=int(i in idx),pts_ns=pts,
                 ingress_ns=ing,decoded_ns=dec,appsink_ns=sink,raw_file=f'{ph}/{c}/{a}/{c}.json')
        if i in idx:
            r=idx[i];assert r['pts_ns']==pts and r['ingress']==ing
            row['boxes']=r['refined']
            row.update({f'{k}_ns':r[k] for k in ('pulled','ready','prefix_start','g0_input_ready','prefix_end','lk_start','lk_end',
                        'joined','suffix_end','coarse','association_start','first_published','submitted','end')})
            row['eligible']=r['eligible']
            row['detections']=r['detections']
            row['batch_count']=len(r['chunks'])
            for key,(f,t) in STAGES.items():
                row[key]=(r[t]-r[f])/1e6
                assert row[key]>=0,(ph,c,i,key)
            row['refined_end']=row['end'] if row['boxes'] else None
            prev=i
        rows.append(row)
    start=src[0][1];end=max(r['end'] for r in idx.values())
    sensors=[r for r in readcsv(path/'resources.csv') if start<=int(r['ns'])<=end]
    cpu_seconds=elapsed=0
    if len(sensors)>=2:
        cpu_seconds=(int(sensors[-1]['cpu_ticks'])-int(sensors[0]['cpu_ticks']))/meta['cpu_clock_ticks_per_second']
        elapsed=(int(sensors[-1]['ns'])-int(sensors[0]['ns']))/1e9
    return rows,dict(samples=sensors,cpu_seconds=cpu_seconds,elapsed=elapsed,window=(end-start)/1e9)

def analyze(root,alt,rounds):
    window=defaultdict(list);res=defaultdict(list);pair_group=defaultdict(list);frames=[];pairs=[]
    for ph in [f'live{i}' for i in range(1,rounds+1)]:
        for c in CLIPS:
            by={}
            for a in ('base',alt):
                rows,tele=load(root,ph,c,a);frames.extend(rows)
                by[a]={r['source']:r for r in rows if r['published']}
                for k in ((ph,c,a),(ph,'all',a),('live',c,a),('live','all',a)):
                    window[k].extend(rows);res[k].append(tele)
            for i in sorted(by['base'].keys() & by[alt].keys()):
                b,z=by['base'][i],by[alt][i]
                assert b['pts_ns']==z['pts_ns']
                p=dict(phase=ph,clip=c,source=i,previous_base=b['previous'],previous_candidate=z['previous'],
                       same_predecessor=int(b['previous']==z['previous']),boxes_base=b['boxes'],boxes_candidate=z['boxes'])
                for m in METRICS:
                    x,y=b[m],z[m]
                    p[m+'_base']=x;p[m+'_candidate']=y
                    p[m+'_delta']=None if x is None or y is None else y-x
                pairs.append(p)
                for k in ((ph,c),(ph,'all'),('live',c),('live','all')):pair_group[k].append(p)
    out=root.parent/(root.name+'_analysis')
    out.mkdir(exist_ok=True)
    o={};po={}
    for k,rows in window.items():
        fed=[r for r in rows if r['published']]
        tele=res[k]
        ss=[s for t in tele for s in t['samples']]
        resource={}
        for key in ('core0_pct','core1_pct','core2_pct','rss_kib','npu_hz','npu_temp_mC'):
            v=[float(s[key]) for s in ss if s[key]!='']
            resource[key]=dict(min=min(v),max=max(v),mean=round(mean(v),3)) if v else None
        elapsed=sum(t['elapsed'] for t in tele)
        resource['cpu_core_pct']=round(100*sum(t['cpu_seconds'] for t in tele)/elapsed,2) if elapsed else None
        o['/'.join(k)]=dict(source=len(rows),published=len(fed),dropped=len(rows)-len(fed),
            refined=sum(bool(r['boxes']) for r in fed),boxes=sum(r['boxes'] for r in fed),
            fps=round(len(fed)/sum(t['window'] for t in tele),3),resource=resource,
            ms={m:stats(r[m] for r in fed if r[m] is not None) for m in METRICS})
    for k,rows in pair_group.items():
        equal=[p for p in rows if p['same_predecessor'] and p['boxes_base']==p['boxes_candidate'] and p['boxes_base']>0]
        metrics={}
        for m in METRICS:
            if not equal:continue
            b=stats(p[m+'_base'] for p in equal)
            c=stats(p[m+'_candidate'] for p in equal)
            metrics[m]=dict(base=b,candidate=c,delta={q:round(c[q]-b[q],4) for q in b},
                            paired_delta=stats(p[m+'_delta'] for p in equal))
        po['/'.join(k)]=dict(same_source=len(rows),same_predecessor=sum(r['same_predecessor'] for r in rows),
                             same_predecessor_equal_boxes=len(equal),boxes=sum(p['boxes_base'] for p in equal),ms=metrics)
    save(out/'summary.json',o);save(out/'paired.json',po)
    writecsv(out/'frames.csv',frames);writecsv(out/'paired_frames.csv',pairs)
    fixed=verify_fixed(root,alt);save(out/'fixed.json',fixed)
    report(out,o,po,fixed,alt,rounds)
    if not all(x['passed'] for x in fixed.values()):raise ValueError('Numerical validation failed')

def report(out,groups,pairs,fixed,alt,rounds):
    lines=['# E3 G0 与双 R0 的 P2 传递方式对照','',
        f'固定前图和后图掩码 1、两个 R0 掩码 2/4、C++ 改进 BoT-SORT、三帧在途、F2 关闭。每臂用独立 G0 上下文。在 {rounds} 轮 30 Hz 回放中按视频和轮次反转运行顺序。检测源数据相同，延迟从 MPP 压缩帧输入开始。','',
        '| 范围 | 路径 | 发布 / 源帧 | 精修帧 / 框 | 丢帧 | G0前图 平均 / P95 | 后图合计 平均 / P95 | 粗框 平均 / P95 / P99 | 首发 平均 / P95 / P99 | 本帧精修 平均 / P95 / P99 |',
        '| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |']
    def fmt(d,keys):
        return ' / '.join(f'{d[k]:.2f}' for k in keys) if d else '—'
    for c in ('all',)+CLIPS:
        for arm in ('base',alt):
            r=groups[f'live/{c}/{arm}'];ss=r['ms']
            metrics=[fmt(ss[k],('mean','p95') if k in ('front','back') else ('mean','p95','p99')) for k in ('front','back','coarse','first','refined_end')]
            lines.append(f"| {c} | {arm} | {r['published']} / {r['source']} | {r['refined']} / {r['boxes']} | {r['dropped']} | "+' | '.join(metrics)+' |')
    lines+=['','下表匹配同轮同视频、同源帧、同一已处理前驱和相同的正数精修框数。ΔP95 为候选的配对样本 P95 减去基线的配对样本 P95，单位 ms。','',
        '| 范围 | 同条件 / 同源帧 | 框数 | 前图 ΔP95 | 等残差 ΔP95 | 后图 ΔP95 | 粗框 ΔP95 | 首发 ΔP95 | 本帧精修 ΔP95 / ΔP99 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for c in ('all',)+CLIPS:
        r=pairs['live/'+c];s=r['ms']
        if not s:continue
        d=[s[k]['delta']['p95'] for k in ('front','join','back','coarse','first','refined_end')]
        lines.append(f"| {c} | {r['same_predecessor_equal_boxes']} / {r['same_source']} | {r['boxes']} | "+
            ' | '.join(f'{v:+.2f}' for v in d[:-1])+f" | {d[-1]:+.2f} / {s['refined_end']['delta']['p99']:+.2f} |")
    lines+=['','固定帧逐帧校验六个 INT8 分类与回归头的完整字节，再核对 G0 框/LK 输入、关联输入、精修轨迹的三个逐帧摘要以及粗框/首发/最终三份 MOT 文本。历史基线可用时另核对这六项跟踪侧记录。固定回放的哈希耗时不计入实时统计。','',
        '| 视频 | 固定帧数 | 通过 / 总项 |','| --- | ---: | ---: |']
    for c,r in fixed.items():lines.append(f"| {c} | {r['frames']} | {sum(x['equal'] for x in r['checks'].values())} / {len(r['checks'])} |")
    lines+=['','每轮各场景、输入到后图结束、资源采样及未精修帧计数见统计文件，逐帧 CSV 中保留所有 MPP 源帧。'
        ' [完整分位数](summary.json) · [同条件配对](paired.json) · [固定帧校验](fixed.json) · [逐帧时间线](frames.csv)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--candidate',required=True)
    ap.add_argument('--live-rounds',type=int,default=2)
    args=ap.parse_args();analyze(args.raw.resolve(),args.candidate,args.live_rounds)
