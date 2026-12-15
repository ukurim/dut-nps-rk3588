"""Compare synchronized source observations; retain the preceding published frame as a matching key."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from analyze import stats
p=Path(__file__).resolve().parent/'analysis'
groups=defaultdict(dict)
previous={}
with (p/'frames.csv').open() as f:
    for r in csv.DictReader(f):
        if r['published']!='1' or (not r['phase'].startswith('live') and not r['phase'].startswith('screen')):continue
        phase,clip,arm,n=r['phase'],r['clip'],r['arm'],int(r['source_frame'])
        stream=phase,clip,arm
        groups[arm][(phase,clip,n,previous.get(stream,0))]=r
        previous[stream]=n
out={}
for a,rows in groups.items():
    if a=='base':continue
    common=rows.keys() & groups['base'].keys()
    records=[]
    for key in sorted(common):
        b=groups['base'][key]
        z=rows[key]
        if b['refined']!=z['refined'] or int(b['refined'])==0:continue
        records.append((key,b,z))
    out[a]={}
    for clip in ['all','39','87','07','55','47']:
        pair=[(b,z) for key,b,z in records if clip=='all' or key[1]==clip]
        if not pair:continue
        out[a][clip]=dict(n=len(pair),boxes=sum(int(b['refined']) for b,z in pair))
        for k in ['pack_p2','front','join_wait','pull_queue','suffix','first_age','final_age']:
            x=[float(b[k]) for b,z in pair]
            y=[float(z[k]) for b,z in pair]
            out[a][clip][k]=dict(base=stats(x),candidate=stats(y),candidate_minus_base=stats(v-u for u,v in zip(x,y)))
(p/'paired.json').write_text(json.dumps(out,indent=2))
