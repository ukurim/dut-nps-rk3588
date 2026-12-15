"""Associate slow OpenCV calls with the application's exact clock interval."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
directory=HERE/'spans'
events=[]
frames=0
for run in (1,2):
    for clip in (1,4,15):
        stem=f'{run}_{clip}'
        data=json.loads((directory/stem/'live_1_1_2.json').read_text())
        frames+=len(data['frames'])
        groups=defaultdict(list)
        file=directory/(stem+'.csv')
        if file.exists():
            for b,e,idx,op,rows,a,z,cpu in csv.reader(file.open()):
                if 'SharrDerivInvoker' in op: op='Scharr'
                groups[(int(b),int(e))].append(dict(stage=op,rows=int(rows),ms=(int(z)-int(a))/1e6,
                                                  owner_ms=int(cpu)/1e6))
        for (start,end),steps in groups.items():
            hits=[r for r in data['frames'] if r['pyramid']['begin']<=start and end<=r['pyramid']['end']]
            assert len(hits)==1,(stem,start,hits)
            r=hits[0]
            assert len(steps)==15 and sum(s['stage']=='Scharr' for s in steps)==4
            success=[x for x in data['frames'] if x['frame']==r['frame']+1]
            events.append(dict(run=run,clip=clip,frame=r['frame'],ms=(end-start)/1e6,
                               wait_residual_ms=r['wait_residual_ms'],r0_boxes=r['r0_boxes'],
                               mpp_to_coarse_ms=r['mpp_to_coarse_ms'],mpp_to_final_ms=r['mpp_to_final_ms'],
                               next_rear_queue_ms=success[0]['rear_queue_ms'] if success else None,
                               next_mpp_to_final_ms=success[0]['mpp_to_final_ms'] if success else None,
                               max_stage=max(steps,key=lambda s:s['ms']),steps=steps))
events.sort(key=lambda x:-x['ms'])
out=dict(published=frames,threshold_ms=4,logged=len(events),over_10_ms=sum(e['ms']>10 for e in events),events=events)
(HERE/'spans.json').write_text(json.dumps(out,indent=2)+'\n')
print(frames,len(events),[(e['run'],e['clip'],e['frame'],round(e['ms'],2),e['max_stage']) for e in events[:4]])
