"""Analyze the front-core mask experiment. No devices, inference or runtime imports."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PHASES = ('fixed', 'live1', 'live2', 'live3')
CLIPS = ('39','87','07')
ARMS = ('m1','m3','m7')
TIMINGS = {
    'front': ('g0_input_ready','prefix_end'), 'join_wait': ('prefix_end','joined'),
    'g0_input_to_join': ('g0_input_ready','joined'), 'coarse_age': ('ingress','coarse'),
    'first_age': ('ingress','first_published'), 'final_age': ('ingress','end'),
    'pull_wait': ('decoded','pulled'), 'lk': ('lk_start','lk_end'),
    'postfirst': ('first_published','end')}
API=('rknn_mem_sync','rknn_run','rknn_outputs_get','rknn_outputs_release','driver_run_ms')
METRICS = list(TIMINGS)+['refined_age']+list(API)+['front_other_r0_mask2','front_other_r0_mask4']
HASH_FIELDS = ('g0_lk_sha256','association_input_sha256','pre_f2_sha256')
MOT_FILES = ('.coarse.mot','.first.mot','.mot')

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def csv_read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def csv_write(path,rows):
    headers=dict.fromkeys(k for row in rows for k in row)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(headers))
        writer.writeheader()
        writer.writerows(rows)

def stats(values):
    v=sorted(values)
    if not v:return None
    def pct(p):
        h=(len(v)-1)*p
        i=int(h)
        return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(h-i)
    return dict(n=len(v),mean=round(mean(v),4),p50=round(pct(.5),4),p95=round(pct(.95),4),p99=round(pct(.99),4))

def front_hashes(path,expected):
    rows=csv_read(path)
    out={int(r['frame']):r['sha256'] for r in rows}
    assert len(out)==len(rows) and list(out)==expected,path
    assert all(len(h)==64 and len(bytes.fromhex(h))==32 for h in out.values()),path
    return out

def load_run(root,phase,clip,arm):
    folder=root/phase/clip/arm
    meta=json.loads((folder/'done.json').read_text())
    raw=json.loads((folder/(clip+'.json')).read_text())
    m=int(arm[1:])
    assert (meta['clip'],meta['phase'],meta['front_mask'],meta['back_mask'])==(clip,phase,m,1),folder
    assert raw['g0_mask']=={'front':m,'back':1},(folder,raw['g0_mask'])
    assert raw['f2'] is False and raw['r0_masks']==[2,4]
    actual=raw['frames']
    idx={r['frame']:r for r in actual}
    assert list(idx)==sorted(set(idx)) and len(idx)==len(actual)
    sources=raw['source_times_ns']
    assert len(actual)==meta['published'] and len(sources)==meta['source_frames'],folder
    assert 0<min(idx)<=max(idx)<=len(sources)
    fixed={}
    if phase=='fixed':
        assert list(idx)==list(range(1,len(sources)+1)),folder
        for h in HASH_FIELDS:
            fixed[h]={i:r[h] for i,r in idx.items()}
        fixed['front_tensors_sha256']=front_hashes(folder/'front_hashes.csv',list(idx))
        for suffix in MOT_FILES:
            fixed[suffix]=sha256((folder/(clip+suffix)).read_bytes()).hexdigest()
    calls={int(r['frame']):r for r in csv_read(folder/'front_api.csv')}
    assert list(calls)==list(idx),folder
    batches={mask:[(i,b['npu'][0],b['npu'][1]) for i,rec in idx.items() for b in rec['chunks']
                   if b['mask']==mask] for mask in (2,4)}
    rows=[]
    previous=0
    for i,(pts,ingress,decoded,appsink) in enumerate(sources,1):
        row=dict(phase=phase,clip=clip,arm=arm,source_frame=i,pts_ns=pts,ingress=ingress,decoded=decoded,
                 appsink_ns=appsink,published=int(i in idx),previous_published=previous,run_position=meta['position'],
                 raw_file=str((folder/(clip+'.json')).relative_to(root)))
        if i in idx:
            r=idx[i]
            assert (pts,ingress,decoded)==(r['pts_ns'],r['ingress'],r['decoded'])
            row.update({k:r[k] for k in ('pulled','ready','g0_input_ready','prefix_end','joined','coarse',
                                          'first_published','end','lk_start','lk_end','refined','detections','eligible')})
            row.update({metric:(r[stop]-r[start])/1e6 for metric,(start,stop) in TIMINGS.items()})
            assert all(row[k]>=0 for k in TIMINGS),(folder,i)
            row['refined_age']=row['final_age'] if r['refined'] else None
            row.update({k:float(calls[i][k]) if calls[i].get(k) not in ('',None) else None for k in API})
            for mask in (2,4):
                # On each physical R0 instance its batches are sequential. Times are measured API intervals.
                row['front_other_r0_mask'+str(mask)]=sum(max(0,min(b,r['prefix_end'])-max(a,r['g0_input_ready']))
                    for j,a,b in batches[mask] if j!=i and a<r['prefix_end'] and b>r['g0_input_ready'])/1e6
            previous=i
        rows.append(row)
    end=max(r['end'] for r in actual)
    start=sources[0][1]
    sensors=[r for r in csv_read(folder/'resources.csv') if start<=int(r['ns'])<=end]
    cpu_seconds,wall_seconds=0,0
    if len(sensors)>=2:
        cpu_seconds=(int(sensors[-1]['cpu_ticks'])-int(sensors[0]['cpu_ticks']))/float(meta.get('hz',os.sysconf('SC_CLK_TCK')))
        wall_seconds=(int(sensors[-1]['ns'])-int(sensors[0]['ns']))/1e9
    dmc=[int(r['dmc_hz']) for r in csv_read(folder/'dmc.csv') if start<=int(r['ns'])<=end]
    resource={'source_sha256':meta['source_sha256'],'dmc':dmc,'position':meta['position'],'samples':sensors,'cpu_seconds':cpu_seconds,'wall_seconds':wall_seconds,'observation_seconds':(end-start)/1e9}
    return rows,fixed,resource

def summarize(rows,telemetry):
    fed=[r for r in rows if r['published']]
    v={'source':len(rows),'published':len(fed),'dropped':len(rows)-len(fed),
       'refined_frames':sum(bool(r['refined']) for r in fed),'refined_boxes':sum(r['refined'] for r in fed)}
    v['ms']={k:stats(r[k] for r in fed if r[k] is not None) for k in METRICS}
    v['front_with_r0']={}
    for key,flag in [('recorded_overlap',True),('no_recorded_overlap',False)]:
        subset=[r for r in fed if bool(r['front_other_r0_mask2'] or r['front_other_r0_mask4'])==flag]
        v['front_with_r0'][key]=dict(n=len(subset),front=stats(r['front'] for r in subset),
            driver_run_ms=stats(r['driver_run_ms'] for r in subset if r['driver_run_ms'] is not None))
    ss=[s for t in telemetry for s in t['samples']]
    wall=sum(t['wall_seconds'] for t in telemetry)
    resource=dict(samples=len(ss),cpu_core_pct=round(100*sum(t['cpu_seconds'] for t in telemetry)/wall,3) if wall else None)
    for k in ('core0_pct','core1_pct','core2_pct','npu_hz','rss_kib','npu_temp_mC'):
        x=[float(s[k]) for s in ss if s[k]!='']
        resource[k]=dict(mean=round(mean(x),3),min=min(x),max=max(x)) if x else None
    clocks=[f for t in telemetry for f in t['dmc']]
    resource['dmc_hz_counts']={str(k):clocks.count(k) for k in sorted(set(clocks))}
    v['source_sha256']=sorted({t['source_sha256'] for t in telemetry})
    v['run_positions']=[t['position'] for t in telemetry]
    v['resources']=resource
    v['publish_fps']=round(len(fed)/sum(t['observation_seconds'] for t in telemetry),3)
    return v

def compare_fixed(gold,trial):
    result={}
    for k,b in gold.items():
        a=trial[k]
        if isinstance(b,dict):
            keys=sorted(set(a)|set(b))
            different=[i for i in keys if a.get(i)!=b.get(i)]
            result[k]=dict(equal=not different,frames=len(keys),different_frames=different)
        else:
            result[k]=dict(equal=a==b,reference_sha256=b,arm_sha256=a)
    return result

def paired_stats(rows):
    out={}
    for name,eligible in [('same_source',rows),
                  ('same_predecessor',[p for p in rows if p['same_predecessor']]),
                  ('same_predecessor_equal_refined',[p for p in rows if p['same_predecessor'] and
                    p['boxes_a']==p['boxes_b'] and p['boxes_a']>0])]:
        info={'frames':len(eligible),'boxes_a':sum(r['boxes_a'] for r in eligible),'boxes_b':sum(r['boxes_b'] for r in eligible),'ms':{}}
        for metric in METRICS:
            both=[r for r in eligible if r[metric+'_delta'] is not None]
            a=stats(r[metric+'_a'] for r in both)
            b=stats(r[metric+'_b'] for r in both)
            info['ms'][metric]=dict(a=a,b=b,delta_paired=stats(r[metric+'_delta'] for r in both),
                delta_between_marginals={k:round(b[k]-a[k],4) for k in ['mean','p50','p95','p99']} if a else None)
        out[name]=info
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,default=HERE/'raw')
    p.add_argument('--out',type=Path,default=HERE/'analysis')
    args=p.parse_args();raw=args.raw.resolve();out=args.out.resolve()
    absent=[f'{phase}/{clip}/{arm}' for phase in PHASES for clip in CLIPS for arm in ARMS
            if not (raw/phase/clip/arm/'done.json').exists()]
    if absent:raise SystemExit(f'{len(absent)} incomplete runs: '+', '.join(absent))
    out.mkdir(exist_ok=True,parents=True)
    frame_groups=defaultdict(list);resource_groups=defaultdict(list)
    fixed_check={};flat=[];pairs=[];pair_groups=defaultdict(list)
    for phase in PHASES:
        for clip in CLIPS:
            per_frame={};fixed={};source_sha=set()
            for arm in ARMS:
                rows,checks,res=load_run(raw,phase,clip,arm)
                source_sha.add(res['source_sha256'])
                flat.extend(rows)
                per_frame[arm]={r['source_frame']:r for r in rows if r['published']}
                fixed[arm]=checks
                groups={(phase,clip,arm),(phase,'all',arm)}
                if phase.startswith('live'):
                    groups.update({('live_all',clip,arm),('live_all','all',arm)})
                for key in groups:
                    frame_groups[key].extend(rows)
                    resource_groups[key].append(res)
            assert len(source_sha)==1,(phase,clip,source_sha)
            for a,b in combinations(ARMS,2):
                label=a+'_vs_'+b
                if phase=='fixed':
                    fixed_check[f'{clip}/{label}']=compare_fixed(fixed[a],fixed[b])
                    continue
                for i in sorted(per_frame[a].keys() & per_frame[b].keys()):
                    left,right=per_frame[a][i],per_frame[b][i]
                    assert left['pts_ns']==right['pts_ns']
                    r=dict(phase=phase,clip=clip,pair=label,arm_a=a,arm_b=b,source_frame=i,
                           previous_a=left['previous_published'],previous_b=right['previous_published'],
                           same_predecessor=int(left['previous_published']==right['previous_published']),
                           boxes_a=left['refined'],boxes_b=right['refined'])
                    for metric in METRICS:
                        x,y=left[metric],right[metric]
                        r[metric+'_a']=x;r[metric+'_b']=y
                        r[metric+'_delta']=y-x if x is not None and y is not None else None
                    pairs.append(r)
                    for key in [(phase,clip,label),(phase,'all',label),('live_all',clip,label),('live_all','all',label)]:
                        pair_groups[key].append(r)
    metrics={'/'.join(k):summarize(v,resource_groups[k]) for k,v in sorted(frame_groups.items())}
    paired={'/'.join(k):paired_stats(v) for k,v in sorted(pair_groups.items())}
    dump(out/'summary.json',metrics)
    dump(out/'paired.json',paired)
    dump(out/'fixed_checks.json',fixed_check)
    csv_write(out/'frames.csv',flat)
    csv_write(out/'paired_frames.csv',pairs)
    report(out,metrics,paired,fixed_check)
    if not all(x['equal'] for check in fixed_check.values() for x in check.values()):
        raise SystemExit('Fixed outputs differ. See analysis/fixed_checks.json for each mismatch.')

def report(out,groups,paired,fixed):
    lines=['# G0 前图单核、双核与三核的整链对照','',
           '只改变 G0 前图掩码。m1 使用核 0，m3 使用核 0 和 1，m7 使用核 0、1、2。G0 后图固定在核 0，双 R0 各在核 1 和 2，F2 关闭。实时窗口按 30 Hz 输入，首发和最终延迟自 MPP 收到压缩输入开始。固定帧轮逐值摘要校验的额外耗时排除在实时统计之外。','',
           '## 三轮实时结果','',
           '下表的数值依次为平均、P95、P99，单位 ms。最终框统计执行了本帧精修的帧，源帧分母含空帧和丢弃帧。','',
           '| 前图 | 发布 / 源帧 | 本帧精修帧 / 框 | 丢帧 | 前图 API | 前图完成后等 LK | MPP → 粗框 | MPP → 首发 | MPP → 本帧最终框 |',
           '| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |']
    def fmt(d):
        return ' / '.join(f'{d[k]:.2f}' for k in ('mean','p95','p99')) if d else '—'
    for arm in ARMS:
        r=groups['live_all/all/'+arm]
        cells=[fmt(r['ms'][k]) for k in ('front','join_wait','coarse_age','first_age','refined_age')]
        lines.append(f"| {arm} | {r['published']} / {r['source']} | {r['refined_frames']} / {r['refined_boxes']} | {r['dropped']} | "+' | '.join(cells)+' |')
    lines+=['','## 配对源帧','',
            '以下在同一轮、同视频、同源帧、同一已处理前驱且精修框数相同的帧中计算。ΔP95 为两种配置各自 P95 之差，负数代表候选配置更快。逐帧差值的分布、只要求前驱相同的结果以及仅按源帧对齐的结果另存于 JSON。','',
            '| 视频 | 前图对照 | 配对帧 / 同源帧 | 框数 | 前图 Δ均值 / ΔP95 | 等 LK Δ均值 / ΔP95 | 粗框 ΔP95 | 首发 ΔP95 | 本帧最终框 ΔP95 |',
            '| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |']
    for c in ('all',)+CLIPS:
        for b in ('m3','m7'):
            p=paired[f'live_all/{c}/m1_vs_{b}']
            r=p['same_predecessor_equal_refined']
            if not r['frames']:continue
            d={k:v['delta_between_marginals'] for k,v in r['ms'].items()}
            lines.append(f"| {c} | m1 → {b} | {r['frames']} / {p['same_source']['frames']} | {r['boxes_a']} | {d['front']['mean']:+.2f} / {d['front']['p95']:+.2f} | {d['join_wait']['mean']:+.2f} / {d['join_wait']['p95']:+.2f} | {d['coarse_age']['p95']:+.2f} | {d['first_age']['p95']:+.2f} | {d['refined_age']['p95']:+.2f} |")
    lines+=['','## 重复性','',
            '每轮分别合并这三个视频。单次运行的相同指标见 summary.json 的 live轮次/视频/掩码项。','',
            '| 轮次 | 前图 | 源帧 / 发布 / 精修框数 | 前图 P95 | 前图后等 LK P95 | 首发 P95 | 精修最终 P95 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for ph in PHASES[1:]:
        for arm in ARMS:
            r=groups[f'{ph}/all/{arm}'];x=r['ms']
            lines.append(f"| {ph} | {arm} | {r['source']} / {r['published']} / {r['refined_boxes']} | {x['front']['p95']:.2f} | {x['join_wait']['p95']:.2f} | {x['first_age']['p95']:.2f} | {x['refined_age']['p95']:.2f} |")
    lines+=['','## 前图 API 与共享核','',
            '墙钟前图从输入准备就绪到前图返回，包含 Python 调用和查询。驱动报告的推理时间与同步 API 的耗时可能重叠。两列 R0 重叠量取其他帧在对应 R0 工作线程记录的 NPU 区间与本帧 G0 前图区间之交。这能确认两个调用同时在途，具体硬件任务何时开始执行需要驱动时间戳。','',
            '| 掩码 | 同步 / run / 获取输出 / 释放均值，ms | 驱动推理均值，ms | 与其他帧 R0 核 1 / 2 重叠均值，ms | 进程 CPU | NPU 核 0 / 1 / 2 平均 |',
            '| --- | --- | ---: | --- | ---: | --- |']
    for arm in ARMS:
        r=groups['live_all/all/'+arm];x=r['ms'];res=r['resources']
        calls=' / '.join(f"{x[k]['mean']:.3f}" if x[k] else '—' for k in API[:4])
        load=' / '.join(f"{res[k]['mean']:.1f}%" if res[k] else '—' for k in ('core0_pct','core1_pct','core2_pct'))
        drv=f"{x['driver_run_ms']['mean']:.2f}" if x['driver_run_ms'] else '—'
        lines.append(f"| {arm} | {calls} | {drv} | {x['front_other_r0_mask2']['mean']:.2f} / {x['front_other_r0_mask4']['mean']:.2f} | {res['cpu_core_pct']:.1f}% | {load} |")
    lines+=['','## 固定帧验证','',
            '每个源帧校验五个前图输出张量。摘要包含排序后的张量名称、形状、类型和全部数据字节。其他三项逐帧校验为 G0/LK、关联输入和 F2 前输出。另对粗框、首发、最终三份 MOT 文本分别比较整文件 SHA256。','',
            '| 窗口 | 对照 | 固定帧数 | 七项校验通过数 | 不同项 |','| --- | --- | ---: | ---: | --- |']
    for c in CLIPS:
        for b in ('m3','m7'):
            result=fixed[f'{c}/m1_vs_{b}']
            bad=[k for k,v in result.items() if not v['equal']]
            lines.append(f"| {c} | m1 → {b} | {result['front_tensors_sha256']['frames']} | {len(result)-len(bad)} / {len(result)} | {', '.join(bad) or '全部一致'} |")
    lines+=['','每个阶段先按帧合并再求分位数。各阶段分位数对应的源帧可能不同。统计文件含逐轮、逐视频、逐掩码资源读数和延迟；逐帧表保留丢弃源帧。'
        ' [原始逐帧](frames.csv) · [逐帧配对](paired_frames.csv) · [完整汇总](summary.json) · [配对统计](paired.json) · [固定帧校验](fixed_checks.json)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
