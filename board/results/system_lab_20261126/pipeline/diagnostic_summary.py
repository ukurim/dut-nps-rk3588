import json
from pathlib import Path
from analyze import readcsv, stats, writecsv
p=Path(__file__).resolve().parent
out=p/'analysis'
out.mkdir(exist_ok=True)
api=[]
for f in sorted((p/'raw/api').glob('*/*/api_calls.csv')):
    for row in readcsv(f):
        api.append(dict(clip=f.parents[1].name,**row))
groups={}
for c in ['all','39','87','07']:
    part=[r for r in api if c=='all' or r['clip']==c]
    if part:
        groups[c]={'frames':len(part),**{k:stats(float(r[k]) for r in part if r[k]!='') for k in part[0] if k not in ['frame','clip']}}
writecsv(out/'rknn_api.csv',api)
memory=[]
for f in sorted((p/'raw').glob('memory*/87/base/done.json')):
    x=json.loads(f.read_bytes())
    after=x['after']
    memory.append(dict(window=x['phase'],rss_after_mib=after['rss_kib']/1024,fd_after=after['fds'],threads_after=after['threads'],anon_after_mib=x['smaps_close_kib']['Anonymous']/1024,
                       after_gc_mib=x.get('after_gc',{}).get('rss_kib',0)/1024 if 'after_gc' in x else None,
                       after_trim_mib=x.get('after_trim',{}).get('rss_kib',0)/1024 if 'after_trim' in x else None))
writecsv(out/'memory.csv',memory)
(out/'diagnostics.json').write_text(json.dumps(dict(api=groups,memory=memory),indent=2))
