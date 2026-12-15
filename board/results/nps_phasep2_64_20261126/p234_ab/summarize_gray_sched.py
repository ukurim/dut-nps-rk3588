"""Match native grayscale/resize spans to the isolated kernel scheduler trace."""
from bisect import bisect_right
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
EVENT=re.compile(r"\[(\d+)\]\s+\S+\s+(\d+)\.(\d+): (\w+): (.*)")
SWITCH=re.compile(r"prev_comm=(.*?) prev_pid=(\d+) .*?prev_state=(\S+) ==> next_comm=(.*?) next_pid=(\d+)")
MIGRATE=re.compile(r"pid=(\d+).*orig_cpu=(\d+) dest_cpu=(\d+)")
IRQ=re.compile(r"irq=(\d+)")
WINDOWS=[(r,c) for r in (1,2) for c in (1,4,15)]

def spans(trace,owners):
    on_cpu=defaultdict(list)
    switches_out=defaultdict(list)
    migrations=defaultdict(list)
    irq_pending=defaultdict(list)
    irqs=defaultdict(list)
    running={}
    first=last=None
    covered=False
    with trace.open() as lines:
        for line in lines:
            header=re.search(r'entries-in-buffer/entries-written:\s*(\d+)/(\d+)',line)
            if header:
                covered=header[1]==header[2]
            m=EVENT.search(line)
            if not m:
                continue
            cpu,sec,sub,event,info=m.groups()
            cpu=int(cpu); t=int(sec)*10**9+int(sub.ljust(9,'0'))
            if first is None:
                first=t
            last=t
            if event=='sched_switch':
                m=SWITCH.match(info)
                assert m,info
                old,old_tid,state,new,new_tid=m.groups()
                old_tid,new_tid=int(old_tid),int(new_tid)
                if cpu in running:
                    previous,begin=running[cpu]
                    assert previous==old_tid,(cpu,previous,old_tid,info)
                else:
                    begin=first
                on_cpu[cpu].append((begin,t,old_tid,old))
                running[cpu]=(new_tid,t)
                if old_tid in owners:
                    switches_out[old_tid].append((t,state,cpu,new_tid,new))
            elif event=='sched_migrate_task':
                if m:=MIGRATE.search(info):
                    tid,x,y=map(int,m.groups())
                    if tid in owners:
                        migrations[tid].append((t,x,y))
            elif event in ('irq_handler_entry','irq_handler_exit'):
                irq=int(IRQ.match(info)[1])
                key=cpu,irq
                if event.endswith('entry'):
                    irq_pending[key].append(t)
                elif irq_pending[key]:
                    irqs[cpu].append((irq_pending[key].pop(),t))
    for cpu,(tid,start) in running.items():
        on_cpu[cpu].append((start,last,tid,''))
    return on_cpu,switches_out,migrations,irqs,covered,first,last

def overlap(a,b,c,d):
    return max(0,min(b,d)-max(a,c))

def read_window(round_id,clip,directory):
    d=json.loads((directory/'live_1_1_2.json').read_text())
    assert d['phase']=='live' and d['model']=='nps_p234_schedule_p34_on_r0'
    with (directory/'gray.csv').open() as f:
        records=[(kind,*map(int,values)) for kind,*values in csv.reader(f)]
    # The residual output resize can have the same dimensions on Clip_15.
    # The single ordered motion worker is identified from its RGB2GRAY intervals.
    owners={r[1] for r in records if r[0]=='RGB2GRAY' and any(
        f['lk_start']<=r[4]<=r[5]<=f['gray_ready'] for f in d['frames'])}
    assert len(owners)==1,(round_id,clip,owners)
    gray_windows=[(f['lk_start'],f['gray_ready'],f) for f in d['frames']]
    residual_resize_windows=[]
    for f in d['frames']:
        marks=f.get('motion_native_times',{}).get('residual_marks',[])
        if len(marks)>=7:
            residual_resize_windows.append((marks[5],marks[6],f))
    matched=[]
    for record in records:
        kind,tid,_,_,a,b,*_=record
        if tid in owners:
            hits=[f for start,end,f in gray_windows if start<=a<=b<=end]
        elif kind in ('GrayResizeHalf','ResidualResize'):
            hits=[f for start,end,f in residual_resize_windows if start<=a<=b<=end]
            kind='ResidualResize'
        else:
            continue
        if hits:
            assert len(hits)==1,(round_id,clip,kind,tid,a)
            matched.append(((kind,*record[1:]),hits[0]))
        else:
            assert tid not in owners,(round_id,clip,kind,tid,a)
    tracked_tids={record[1] for record,_ in matched}
    on_cpu,offs,migrations,irqs,coverage,first,last=spans(directory/'scheduler.txt',tracked_tids)
    assert coverage,'trace ring overflow'
    starts={cpu:[x[0] for x in seq] for cpu,seq in on_cpu.items()}
    events=[]
    for record,frame in matched:
        kind,tid,cpu0,cpu1,a,b,cpu,vol,invol,calls,body,owner_body,longest,first_body,last_body=record
        assert first<a<b<last
        run=[]
        competing=defaultdict(int)
        for cid,seq in on_cpu.items():
            i=max(0,bisect_right(starts[cid],a)-1)
            while i<len(seq) and seq[i][0]<b:
                s,e,n,comm=seq[i]
                if e>a:
                    if n==tid:
                        run.append((max(s,a),min(e,b),cid))
                    elif cid in (cpu0,cpu1):
                        competing[n,comm]+=overlap(s,e,a,b)
                i+=1
        hardware_irq=sum(overlap(s,e,x,y) for s,e,cid in run for x,y in irqs[cid] if x<e and y>s)
        actual=sum(e-s for s,e,_ in run)
        if actual<=0:
            raise ValueError((round_id,clip,kind,tid,a,b,actual))
        switches=[(t,st,c,n,comm) for t,st,c,n,comm in offs[tid] if a<t<b]
        runnable_gaps=[
            min((s for s,_,_ in run if s>=t),default=b)-t
            for t,st,_,_,_ in switches if st.startswith('R')]
        events.append(dict(round=round_id,clip=clip,frame=frame['frame'],kind=kind,tid=tid,cpu_begin=cpu0,cpu_end=cpu1,
            wall_ms=(b-a)/1e6,owner_cpu_ms=cpu/1e6,owner_on_cpu_ms=actual/1e6,owner_off_cpu_ms=(b-a-actual)/1e6,
            longest_runnable_gap_ms=max(runnable_gaps,default=0)/1e6,
            voluntary=vol,involuntary=invol,
            off_switches=[dict(at_ms=(t-a)/1e6,state=st,cpu=c,next_task=comm,next_tid=n)
                          for t,st,c,n,comm in switches],
            migrations=[dict(at_ms=(t-a)/1e6,from_cpu=x,to_cpu=y) for t,x,y in migrations[tid] if a<t<b],
            hardware_irq_on_owner_cpu_ms=hardware_irq/1e6,
            competing_cpu_users=[dict(tid=n,task=comm,ms=ms/1e6)
                                 for (n,comm),ms in sorted(competing.items(),key=lambda p:-p[1])[:5]],
            body_count=calls,all_body_cpu_ms=body/1e6,owner_body_cpu_ms=owner_body/1e6,longest_body_wall_ms=longest/1e6,
            before_first_body_ms=(first_body-a)/1e6 if calls else None,
            after_last_body_ms=(b-last_body)/1e6 if calls else None,
            gray_total_ms=(frame['gray_ready']-frame['lk_start'])/1e6,
            residual_resize_total_ms=frame['resize_ms'],
            mpp_to_coarse_ms=frame['mpp_to_coarse_ms'],wait_residual_ms=frame['wait_residual_ms']))
    return events,len(d['frames'])

if __name__=='__main__':
    partial='--partial' in sys.argv
    rows=[]
    total=0
    for r,c in WINDOWS:
        window=HERE/'gray_sched'/f'{r}_{c}'
        if partial and not (window/'scheduler.txt').is_file():
            continue
        events,published=read_window(r,c,window)
        rows.extend(events);total+=published
    rows.sort(key=lambda row:-row['wall_ms'])
    if not partial:
        (HERE/'gray_sched_summary.json').write_text(json.dumps(dict(published=total,sampled=len(rows),events=rows),indent=2)+'\n')
    print('frames',total,'sampled',len(rows),'over 20 ms',sum(row['wall_ms']>20 for row in rows))
    for row in rows[:9]:
        print({k:round(v,2) if isinstance(v,float) else v for k,v in row.items() if k not in
               ('off_switches','competing_cpu_users','tid','cpu_begin','cpu_end')})
