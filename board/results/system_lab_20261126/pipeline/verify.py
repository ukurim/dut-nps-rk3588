"""Validate finished panels, independent of their latency ranking."""
import csv
import json
from pathlib import Path
from collections import Counter

here=Path(__file__).resolve().parent
analysis=here/'analysis'
summary=json.loads((analysis/'summary.json').read_bytes())
results=summary['groups']
marks=Counter()
masks=Counter()
for mark in (here/'raw').glob('*/*/*/done.json'):
    d=json.loads(mark.read_bytes())
    phase,clip,arm=(d[k] for k in ('phase','clip','arm'))
    rec=json.loads((mark.parent/(clip+'.json')).read_bytes())
    assert rec['g0_mask']==d['g0_mask'] and rec['r0_masks']==[2,4] and rec['r0_head_threads']==[1,1]
    assert not rec['f2'] and rec['association_backend']=='cpp' and rec['r0_budget_batches'] is None
    if phase.startswith('queue'):
        q=list(csv.DictReader((mark.parent/'queue.csv').open()))
        assert len(q)==1 and int(q[0]['actual'])==d['appsink_depth'] and q[0]['drop']=='1'
    ids=[r['frame'] for r in rec['frames']]
    assert ids==sorted(set(ids)) and ids[-1]==rec['source_frames']
    for r in rec['frames']:
        pts,ing,dec,sink=rec['source_times_ns'][r['frame']-1]
        assert pts==r['pts_ns'] and ing==r['ingress'] and dec==r['decoded']
        stamps=[ing,dec,sink,r['pulled'],r['ready'],r['g0_input_ready'],r['prefix_end'],r['joined'],r['suffix_end'],r['coarse'],r['first_published'],r['end']]
        assert stamps==sorted(stamps)
        assert r['refined']==r['eligible']==sum(b['valid'] for b in r['chunks'])
    marks[phase]+=1
    masks[str(d['g0_mask'])]+=1
expected=dict(fixed=13,live1=10,live2=10,screen1=18,screen2=18,api=3,queue1=6,queue2=6,archive39a=1,archive39b=1,depthcheck1=6,depthcheck2=6)
expected.update({'memory'+str(i):1 for i in range(1,9)})
assert dict(marks)==expected,(marks,expected)
def all_pass(d):
    return all(all_pass(v) if isinstance(v,dict) else v is True for v in d.values())
assert len(summary['fixed_equal'])==5 and all_pass(summary['fixed_equal'])
assert results['five_live/base/all']['source']==1206
assert results['five_live/p2neon/all']['boxes']==results['five_live/base/all']['boxes']==8404
with (analysis/'frames.csv').open() as f:source_rows=sum(1 for r in csv.DictReader(f))
assert source_rows==sum(g['source'] for k,g in results.items() if k.split('/')[0] in expected and k.endswith('/all'))
out=dict(completed_windows=sum(marks.values()),counts=marks,requested_g0_masks=masks,source_rows=source_rows,fixed_checks='passed',stage_order='passed',candidate_counts='passed')
(analysis/'verification.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
