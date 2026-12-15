"""Pool raw source-frame observations across two independent 30 Hz full-MOT A/B processes."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from analyze_bridge import CLIPS, load, stats, verify_fixed

HERE=Path(__file__).resolve().parent
ENDPOINTS=('coarse','first','end','refined_end')
MEASURES=('front','join','back',*ENDPOINTS)
DEADLINES=(33.33,50.)
ARMS=('base','native_fd')

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def group(rows):
    good=[r for r in rows if r['published']]
    base=dict(source=len(rows),published=len(good),dropped=len(rows)-len(good),
              refined=sum(r['boxes']>0 for r in good),boxes=sum(r['boxes'] for r in good))
    base['ms']={m:stats(r[m] for r in good if r[m] is not None) for m in MEASURES}
    base['deadline']={}
    for endpoint in ENDPOINTS:
        base['deadline'][endpoint]={}
        for limit in DEADLINES:
            passed=sum(r[endpoint] is not None and r[endpoint]<=limit for r in good)
            base['deadline'][endpoint][f'{limit:g}']=dict(met=passed,of=len(rows),percent=round(100*passed/len(rows),4))
    return base

def compare(rows):
    equal=[(b,c) for b,c in rows if b['previous']==c['previous'] and b['boxes']==c['boxes'] and b['boxes']>0]
    metrics={}
    for m in MEASURES:
        bs=stats(b[m] for b,c in equal);cs=stats(c[m] for b,c in equal)
        metrics[m]=dict(base=bs,candidate=cs,delta_between_quantiles={q:round(cs[q]-bs[q],4) for q in bs},
            delta_per_frame=stats(c[m]-b[m] for b,c in equal))
    return dict(common_submitted=len(rows),same_predecessor=sum(b['previous']==c['previous'] for b,c in rows),
          same_predecessor_equal_refined=len(equal),boxes=sum(b['boxes'] for b,c in equal),ms=metrics)

def report(folder,data,paired,heat,proc_names):
    alt='native_fd'
    def lr(r,field,keys=('mean','p95','p99')):
        return ' / '.join(f'{r["ms"][field][k]:.2f}' for k in keys)
    def h(r,ep,limit):
        v=r['deadline'][ep][limit]
        return f"{v['met']}/{v['of']}（{v['percent']:.2f}%）"
    lines=['# 共享 P2 整链的独立重复与期限达标率','',
        '两个独立进程均加载新 G0、双 R0 和跟踪上下文，先固定帧校验，再按三个视频分别做两轮交错 A/B。表中百分位由原始逐帧时延合并后计算。帧时钟从 MPP 收到压缩输入开始。','',
        '| 范围 | 方案 | 发布 / 源帧 | 本帧精修帧 / 框 | 粗框 平均 / P95 / P99 | 首发 平均 / P95 / P99 | 本帧精修 平均 / P95 / P99 |',
        '| --- | --- | ---: | ---: | --- | --- | --- |']
    for clip in ('all',)+CLIPS:
        for arm in ARMS:
            r=data[f'all/all/{clip}/{arm}']
            lines.append(f"| {clip} | {arm} | {r['published']}/{r['source']} | {r['refined']}/{r['boxes']} | {lr(r,'coarse')} | {lr(r,'first')} | {lr(r,'refined_end')} |")
    lines+=['','## 期限','',
        '源帧即分母。首发计首份轨迹就绪，本帧精修只计本帧执行 R0 且按期最终发布的结果。丢帧计为未达标。33.33 ms 按所给小数阈值直接比较。','',
        '| 视频 | 路径 | 首发 ≤33.33 ms | 首发 ≤50 ms | 本帧精修 ≤33.33 ms | 本帧精修 ≤50 ms |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for c in ('all',)+CLIPS:
        for a in ARMS:
            r=data[f'all/all/{c}/{a}']
            lines.append(f"| {c} | {a} | "+' | '.join(h(r,ep,k) for ep in ('first','refined_end') for k in ('33.33','50'))+' |')
    lines+=['','## 进程与轮次','',
        '各行均按本行覆盖的源帧求百分位。Δ 为共享 P2 相对基线，负号表示候选更快。','',
        '| 进程 / 轮 | 发布数 基线/候选 | 精修框数 基线/候选 | 首发 P95 基线→候选 | 本帧精修 P95 基线→候选 | 本帧精修 P99 基线→候选 | 本帧精修 ΔP95 / ΔP99 |',
        '| --- | ---: | ---: | --- | --- | --- | --- |']
    for proc,phase in [('all','all')]+[(p,t) for p in proc_names for t in ('all','live1','live2')]:
        b,c=[data[f'{proc}/{phase}/all/{a}'] for a in ARMS]
        val=lambda k,q:f"{b['ms'][k][q]:.2f} → {c['ms'][k][q]:.2f}"
        def diff(q):return c['ms']['refined_end'][q]-b['ms']['refined_end'][q]
        lines.append(f"| {proc}/{phase} | {b['published']}/{c['published']} | {b['boxes']}/{c['boxes']} | {val('first','p95')} | {val('refined_end','p95')} | {val('refined_end','p99')} | {diff('p95'):+.2f} / {diff('p99'):+.2f} |")
    lines+=['','## 分视频、分轮精修结果','',
        '| 进程 / 轮 | 视频 | 精修 P95 基线→候选 | 精修 P99 基线→候选 | ≤33.33 ms 基线→候选 | ≤50 ms 基线→候选 |',
        '| --- | --- | --- | --- | --- | --- |']
    for proc in proc_names:
        for ph in ('live1','live2'):
            for clip in CLIPS:
                b,c=[data[f'{proc}/{ph}/{clip}/{a}'] for a in ARMS]; parts=[]
                for q in ('p95','p99'):parts.append(f"{b['ms']['refined_end'][q]:.2f} → {c['ms']['refined_end'][q]:.2f}")
                for k in ('33.33','50'):parts.append(f"{h(b,'refined_end',k)} → {h(c,'refined_end',k)}")
                lines.append(f"| {proc}/{ph} | {clip} | "+' | '.join(parts)+' |')
    p=paired['all/all/all']
    lines+=['',f"四轮有 {p['common_submitted']} 个共同发布源帧，其中同一前驱、同等正数精修框数的配对有 {p['same_predecessor_equal_refined']} 帧、{p['boxes']} 框。频点与窗口采样数、逐轮/进程/视频的粗框、首发、最终达标分子分母及各自分位数、配对差值均已保存。"
        ' [全部统计](summary.json) · [同源配对](paired.json) · [NPU频率与固定帧校验](evidence.json) · [逐源帧时延](source_frames.csv)']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--first',type=Path,default=HERE/'raw_native_fd')
    parser.add_argument('--repeat',type=Path,default=HERE/'raw_native_repeat')
    parser.add_argument('--out',type=Path,default=HERE/'independent_summary')
    args=parser.parse_args()
    sets=(('process1',args.first.resolve()),('process2',args.repeat.resolve()))
    assert sets[0][1]!=sets[1][1]
    frames=[];groups=defaultdict(list);matches=defaultdict(list);evidence={};model_sets=set();source_hashes=defaultdict(set)
    for name,root in sets:
        assert (root/'fixed.json').is_file(),root
        f=verify_fixed(root,'native_fd')
        assert all(v['passed'] for v in f.values()),f
        evidence[name]=dict(raw=str(root),fixed=f,resources={})
        for ph in ('live1','live2'):
            for clip in CLIPS:
                by={}
                for arm in ARMS:
                    rows,tele=load(root,ph,clip,arm)
                    meta=json.loads((root/ph/clip/arm/'done.json').read_bytes())
                    model_sets.add(json.dumps(meta['models'],sort_keys=True));source_hashes[clip].add(meta['source_sha256'])
                    freq=[int(s['npu_hz']) for s in tele['samples'] if s['npu_hz']]
                    evidence[name]['resources'][f'{ph}/{clip}/{arm}']=dict(count=len(freq),hz_counts={str(k):freq.count(k) for k in sorted(set(freq))},ab_position=meta['position'])
                    by[arm]={r['source']:r for r in rows if r['published']}
                    for r in rows:r['process']=name
                    frames.extend(rows)
                    for p,t in [(name,ph),(name,'all'),('all','all')]:
                        for c in (clip,'all'):groups[p,t,c,arm].extend(rows)
                left,right=by['base'],by['native_fd']
                subset=[(left[i],right[i]) for i in sorted(left.keys()&right.keys())]
                for p,t in [(name,ph),(name,'all'),('all','all')]:
                    for c in (clip,'all'):matches[p,t,c].extend(subset)
    assert len(model_sets)==1 and all(len(x)==1 for x in source_hashes.values())
    if not all(len(groups['all','all','all',a])==1780 for a in ARMS):raise ValueError('Unexpected source window')
    data={'/'.join(k):group(v) for k,v in sorted(groups.items())}
    paired={'/'.join(k):compare(v) for k,v in sorted(matches.items())}
    evidence['deadline_ms']=list(DEADLINES);evidence['models']=json.loads(model_sets.pop())
    evidence['source_sha256']={k:sorted(v)[0] for k,v in source_hashes.items()}
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/'source_frames.csv').open('w',newline='') as fp:
        cols=['process','phase','clip','arm','source','pts_ns','previous','published','boxes',*MEASURES]
        w=csv.DictWriter(fp,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(frames)
    dump(args.out/'summary.json',data);dump(args.out/'paired.json',paired);dump(args.out/'evidence.json',evidence)
    report(args.out,data,paired,evidence,[a for a,_ in sets])

if __name__=='__main__':main()
