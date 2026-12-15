import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import monotonic_ns as clock
import numpy as np
from models import G0,check
from bridge import install
from raw import FIXTURES,array

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',default='native_fd');ap.add_argument('--rounds',type=int,default=2);ap.add_argument('--out',type=Path,default=Path('probe'));ap.add_argument('--unread-only',action='store_true');args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    graphs={};rows=[];matches=[]
    try:
        for arm in ['base',args.arm]:
            g=G0('sparse','dma');graphs[arm]=g
            if arm!='base':install(g,arm)
        with np.load(FIXTURES) as z:
            rgb=[z[f'rgb{i}'] for i in range(4)];res=[z[f'res{i}'] for i in range(4)]
        g,c=graphs.values()
        # Validate untouched, fresh producer/consumer buffers before any host P2 access.
        # Alternate frames and pair each with a second image's residual on the second pass.
        serial=[]
        for j,i in enumerate((0,1,2,3,1,0,3,2)):
            rid=i if j<4 else (i+1)%4
            outputs=[]
            for obj in (g,c):
                obj.input_pixels[:]=rgb[i]
                front=obj.front.run({'image':obj.input_pixels})
                outputs.append(obj.suffix(front,res[rid]))
            base,candidate=outputs
            if set(base)!=set(candidate) or len(base)!=6:raise ValueError('expected six detection heads')
            counts={k:int(np.count_nonzero(base[k]!=candidate[k])) for k in base}
            hashes={k:hashlib.sha256(candidate[k]).hexdigest() for k in candidate}
            serial.append(dict(frame=j,fixture=i,residual=rid,mismatches=counts,sha256=hashes))
        (args.out/'six_heads_before_p2_read.json').write_text(json.dumps(serial,indent=2)+'\n')
        if any(sum(r['mismatches'].values()) for r in serial):raise ValueError('unread P2 path failed')
        if args.unread_only:
            print('Unmodified device-to-device P2: all six heads on eight consecutive frames match.')
            return
        for i in range(4):
            for obj in (g,c):obj.input_pixels[:]=rgb[i]
            ref=g.front.run({'image':g.input_pixels});cand=c.front.run({'image':c.input_pixels})
            prod,cons=c._bridge_p2
            check(c.front.lib.rknn_mem_sync(c.front.ctx,prod,2),'test-only P2 read')
            view=array(prod)[:819200].reshape(2,160,160,16).transpose(0,3,1,2).reshape(32,160,160)[:24]
            entry={'i':i,'front':{k:int(np.sum(v!=cand[k])) for k,v in ref.items() if k!='p2_feature'}}
            entry['front']['p2_feature']=int(np.sum(view!=ref['p2_feature'][0]));entry['back']={}
            for j,r in enumerate((res[i],res[(i+1)%4],np.full((160,160),255,np.uint8))):
                head_a=g.suffix(ref,r);head_b=c.suffix(cand,r)
                entry['back'][str(j)]={k:int(np.count_nonzero(x!=head_b[k])) for k,x in head_a.items()}
            matches.append(entry)
        (args.out/'equality.json').write_text(json.dumps(matches,indent=2)+'\n')
        if any(sum(t['front'].values())+sum(sum(d.values()) for d in t['back'].values()) for t in matches):
            raise ValueError('native/logic result miscompare; see equality.json')
        for rep in range(args.rounds):
            for arm in (['base',args.arm] if rep%2==0 else [args.arm,'base']):
                obj=graphs[arm]
                for j in range(28):
                    i=j%4;obj.input_pixels[:]=rgb[i]
                    t0=clock();f=obj.front.run({'image':obj.input_pixels});t1=clock();h=obj.suffix(f,res[i]);t2=clock()
                    rows.append(dict(rep=rep,arm=arm,i=i,warm=j<4,front=(t1-t0)/1e6,back=(t2-t1)/1e6,total=(t2-t0)/1e6))
        with (args.out/'timings.csv').open('w') as fp:
            w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        for arm in graphs:
            print(arm, {k:[round(float(v),3) for v in [np.mean(vals),np.percentile(vals,95)]] for k in ('front','back','total') for vals in [[r[k] for r in rows if r['arm']==arm and not r['warm']]]},flush=True)
    finally:
        for g in reversed(list(graphs.values())):g.close()
if __name__=='__main__':main()
