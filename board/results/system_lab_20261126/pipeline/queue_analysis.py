"""Use source-aligned appsink arrivals and slot futures to localize observable queue pressure."""
import bisect
import json
from collections import defaultdict
from pathlib import Path
from analyze import stats

here=Path(__file__).resolve().parent
groups=defaultdict(list)
for mark in (here/'raw').glob('*/*/*/done.json'):
    d=json.loads(mark.read_bytes())
    phase=d['phase']
    if not phase.startswith(('queue','screen','depthcheck','archive39')):continue
    rec=json.loads((mark.parent/(d['clip']+'.json')).read_bytes())
    arrivals=[s[3] for s in rec['source_times_ns']]
    assert arrivals==sorted(arrivals)
    name='queue' if phase.startswith('queue') else 'screen' if phase.startswith('screen') else 'depth' if phase.startswith('depthcheck') else 'archive'
    for row in rec['frames']:
        newer=bisect.bisect_right(arrivals,row['pulled'])-row['frame']
        ms=(row['slot_wait_end']-row['slot_wait_start'])/1e6
        groups[(name,d['arm'])].append((newer,row['slot_pending'],ms))
out={}
for key,values in groups.items():
    newer,any_pending,wait=zip(*values)
    out['/'.join(key)]=dict(n=len(wait),already_newer_at_pull=sum(n>0 for n in newer),max_newer=max(newer),
        pending_futures=sum(any_pending),slot_over_1ms=sum(v>1 for v in wait),slot_ms=stats(wait),slot_max_ms=max(wait))
(here/'analysis/queue_pressure.json').write_text(json.dumps(out,indent=2))
