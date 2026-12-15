"""Static counterfactual at the front/LK join. Keep motion completion and all other work fixed."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,default=here/'raw')
    ap.add_argument('--out',type=Path,default=here/'headroom.json')
    args=ap.parse_args()
    groups=defaultdict(list)
    for mark in sorted(args.raw.glob('live*/*/m1/done.json')):
        meta=json.loads(mark.read_bytes())
        for r in json.loads((mark.parent/(meta['clip']+'.json')).read_bytes())['frames']:
            available=max(0,(r['prefix_end']-r['lk_end'])/1e6)
            for k in ('all',meta['clip']):groups[k].append(available)
    assert len(groups['all'])>0
    data={}
    for k,slack in groups.items():
        data[k]={'frames':len(slack),'motion_completed_before_front':sum(v>0 for v in slack),
                 'mean_join_advance_ms':{str(s):round(mean(min(s,x) for x in slack),4) for s in (.5,1,2,3)}}
    args.out.write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main()
