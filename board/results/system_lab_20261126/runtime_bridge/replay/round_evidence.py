"""Write per-window first/final latency and actual NPU clock audit, including fixed windows."""
import argparse
import csv
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'pipeline'))
from analyze import stats

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path);args=p.parse_args()
    raw=args.raw.resolve();out=args.out.resolve()
    counts={};pooled={}
    for done in sorted(raw.glob('*/*/*/done.json')):
        folder=done.parent
        phase,clip,arm=folder.relative_to(raw).parts
        r=json.loads((folder/(clip+'.json')).read_bytes())
        first=min(v[1] for v in r['source_times_ns'])
        last=max(f['end'] for f in r['frames'])
        with (folder/'resources.csv').open() as fp:
            hz=[int(row['npu_hz']) for row in csv.DictReader(fp) if row['npu_hz'] and first<=int(row['ns'])<=last]
        counts['/'.join((phase,clip,arm))]=dict(n=len(hz),npu_hz_counts={str(x):hz.count(x) for x in sorted(set(hz))},
            source=len(r['source_times_ns']),published=len(r['frames']),boxes=sum(f['refined'] for f in r['frames']),
            first=stats((f['first_published']-f['ingress'])/1e6 for f in r['frames']),
            final=stats((f['end']-f['ingress'])/1e6 for f in r['frames'] if f['refined']))
    out.mkdir(exist_ok=True)
    (out/'round_windows.json').write_text(json.dumps(counts,indent=2)+'\n')
    summary=json.loads((raw.parent/(raw.name+'_analysis')/'summary.json').read_bytes())
    ss=['# 每轮首发、精修和 NPU 频率','',
        'NPU 频率按窗口内 MPP 首帧输入到最后一帧发布的单调时钟区间，从每 100 ms 采样中读取。固定帧轮也记录频率。下表为实时各轮合并 39、87、07 的结果，单位 ms。','',
        '| 轮次 | 配置 | 发布 / 源帧 | 精修框数 | 首发平均 / P95 / P99 | 本帧精修平均 / P95 / P99 | NPU 频率范围，MHz |',
        '| --- | --- | ---: | ---: | --- | --- | --- |']
    for key,r in sorted(summary.items()):
        ph,c,arm=key.split('/')
        if ph=='live' or c!='all':continue
        ss_ms=r['ms']
        def vals(k):return ' / '.join(f'{ss_ms[k][q]:.2f}' for q in ('mean','p95','p99'))
        dev=r['resource']['npu_hz']
        ss.append(f"| {ph} | {arm} | {r['published']} / {r['source']} | {r['boxes']} | {vals('first')} | {vals('refined_end')} | {dev['min']/1e6:g}–{dev['max']/1e6:g} |")
    fixed={k:v for k,v in counts.items() if k.startswith('fixed/')}
    clock=sorted({x for v in fixed.values() for x in v['npu_hz_counts']})
    ss+=['',f"固定轮 {len(fixed)} 个窗口共 {sum(r['n'] for r in fixed.values())} 次有效采样，观察到 {', '.join(str(int(x)/1e6)+' MHz' for x in clock)}。全部窗口逐段频率次数、首发和本帧精修分位数见 [逐窗记录](round_windows.json)。"]
    (out/'ROUND_WINDOWS.md').write_text('\n'.join(ss)+'\n')

if __name__=='__main__':main()
