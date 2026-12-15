"""Attribute sampled on-CPU stacks to the source frame and OpenCV call."""
from collections import Counter, defaultdict
from bisect import bisect_right
import csv
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
DATA=HERE/'gmc_cpu/stack/live'


def maps(folder):
    regions=[]
    for line in (folder/'maps.txt').read_text().splitlines():
        fields=line.split(None,5)
        if len(fields)!=6 or 'x' not in fields[1]:
            continue
        low,high=(int(v,16) for v in fields[0].split('-'))
        regions.append((low,high,int(fields[2],16),fields[5]))
    return regions


def locate(regions,pc):
    for start,end,offset,path in regions:
        if start<=pc<end:
            return path,pc-start+offset
    return '',pc


def record_window(folder):
    doc=json.loads((folder/'live_1_1_2.json').read_text())
    regions=maps(folder)
    ops={}
    for op,*fields in csv.reader((folder/'gray.csv').open()):
        tid,_,_,a,b,cpu,vol,invol,count,body,owner,*_=map(int,fields)
        ops[op,tid,a,b]=dict(cpu_ms=cpu/1e6,all_body_cpu_ms=body/1e6,owner_body_cpu_ms=owner/1e6,
                            body_count=count,voluntary=vol,involuntary=invol)
    groups=defaultdict(list)
    if (folder/'stacks.csv').is_file():
        for op,tid,a,b,t,chain in csv.reader((folder/'stacks.csv').open()):
            ids=tuple(map(int,(tid,a,b)))
            if ids[1]<=int(t)<=ids[2]:
                groups[(op,*ids)].append(tuple(locate(regions,int(pc,16)) for pc in chain.split(';')))
    rd,clip,_=folder.name.split('_')
    calls=[]
    for (op,tid,a,b),stacks in groups.items():
        hits=[]
        for f in doc['frames']:
            if op in ('GrayResizeHalf','RGB2GRAY'):
                start,end=f['lk_start'],f['gray_ready']
            else:
                marks=f['motion_native_times']['residual_marks']
                index=4 if op=='ResidualBlur' else 5
                start,end=marks[index:index+2]
            if start<=a<=b<=end:
                hits.append(f)
        assert len(hits)==1,(folder,op,tid,a,b,len(hits))
        f=hits[0]
        calls.append(dict(round=int(rd),clip=int(clip),frame=f['frame'],op=op,wall_ms=(b-a)/1e6,
                          mpp_to_coarse_ms=f['mpp_to_coarse_ms'],**ops[op,tid,a,b],stacks=stacks))
    return calls,len(doc['frames'])


def symbolize(calls):
    addresses=defaultdict(set)
    for call in calls:
        for stack in call['stacks']:
            for path,addr in stack:
                if Path(path).is_file():
                    addresses[path].add(addr)
    symbols={}
    for path,values in addresses.items():
        entries={}
        for scope in ([],['-D']):
            text=subprocess.run(['nm',*scope,'-n','-S','-C','--defined-only',path],
                                capture_output=True,text=True,check=False).stdout
            for line in text.splitlines():
                parts=line.split(None,3)
                if len(parts)!=4 or parts[2] not in ('T','t','W','w','i'):
                    continue
                try:
                    lo,size=int(parts[0],16),int(parts[1],16)
                except ValueError:
                    continue
                if size and (lo not in entries or scope==[]):
                    entries[lo]=lo+size,parts[3]
        starts=sorted(entries)
        for addr in values:
            index=bisect_right(starts,addr)-1
            if index>=0:
                end,name=entries[starts[index]]
                if addr<end:
                    symbols[path,addr]=name
    return symbols


def summarize():
    all_calls=[]
    published=0
    windows=sorted(tag.parent for tag in DATA.glob('*/complete'))
    assert windows
    for window in windows:
        calls,n=record_window(window)
        all_calls.extend(calls)
        published+=n
    assert all_calls,'No on-CPU stacks captured'
    calls=sorted(all_calls,key=lambda call:-call['wall_ms'])
    symbols=symbolize(calls)
    for call in calls:
        stacks=call.pop('stacks')
        def describe(address):
            path,pc=address
            module=Path(path).name
            return module, symbols.get(address,'??'),hex(pc)
        call['samples']=len(stacks)
        call['leaf_modules']=Counter(Path(stack[0][0]).name for stack in stacks)
        call['leaf_symbols']=Counter(
            f"{Path(stack[0][0]).name}:{symbols.get(stack[0],'??')}" for stack in stacks)
        call['top_leaf_pcs']=[dict(module=module,symbol=name,offset=pc,samples=count)
                             for (module,name,pc),count in Counter(describe(s[0]) for s in stacks).most_common(8)]
        call['top_stacks']=[dict(stack=list(frames),samples=count) for frames,count in Counter(
            tuple(describe(address) for address in stack) for stack in stacks).most_common(5)]
    return dict(published_frames=published,windows=len(windows),profiled_calls=len(calls),calls=calls)


if __name__=='__main__':
    results=summarize()
    (HERE/'gmc_cpu_stack_summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results['published_frames'],results['profiled_calls'])
    for call in results['calls'][:12]:
        print(call['round'],call['clip'],call['frame'],call['op'],round(call['wall_ms'],2),
              round(call['cpu_ms'],2),call['samples'],call['leaf_modules'])
