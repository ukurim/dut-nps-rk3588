"""Pair DUT decoder timestamps on the same PTS at the pad, MPP API and MPEG-4 HAL."""
import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/(name+'.json')).read_text())


def stats(values):
    values = sorted(values)
    def pct(p):
        at = p*(len(values)-1)
        i = int(at)
        return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(at-i)
    return dict(n=len(values), mean=statistics.mean(values), p50=pct(.50), p95=pct(.95), max=values[-1])


def pad_cases():
    result = {}
    for name in ('mpeg4_12.5','mpeg4_25','mpeg4_50','mpeg4_0','mpeg4_immediate','h264_25'):
        case = read(name)
        ingress = [stamp for pts, stamp in case['ingest']]
        out = [stamp for pts, stamp in case['delivered']]
        frames = range(1,len(ingress)-1)
        after_next = [(out[i]-ingress[i+1])/1e6 for i in frames]
        result[name] = dict(frames=len(out), after_next_count=sum(v>0 for v in after_next),
                           steady_decode_ms=stats((out[i]-ingress[i])/1e6 for i in frames),
                           output_minus_next_input_ms=stats(after_next))
    return result


def hardware():
    api = [(op,*map(int,row)) for op,*row in csv.reader((HERE/'mpeg4_hal.csv').open())]
    puts = {pts:(a,b) for op,pts,a,b,ret,eos,extra in api if op=='put' and pts>0 and not eos and ret==0}
    gets = {pts:b for op,pts,a,b,ret,eos,extra in api if op=='get' and pts>0 and not extra and ret==0}
    hal = [(a,b) for op,pts,a,b,ret,*_ in api if op=='hal_wait' and ret==0]
    out = dict(read('mpeg4_hal')['delivered'])
    ordered = sorted(puts)
    own, held, next_api, pad, wait = [],[],[],[],[]
    frames_done_before_next_packet = 0
    for p,nxt in zip(ordered,ordered[1:]):
        a = puts[p][1]
        b = puts[nxt][0]
        this = [(start,end) for start,end in hal if a<=start<b]
        assert len(this)==1,(p,this)
        start,end = this[0]
        own.append((end-a)/1e6)
        next_api.append((gets[p]-puts[nxt][1])/1e6)
        held.append((gets[p]-end)/1e6)
        pad.append((out[p]-gets[p])/1e6)
        wait.append((end-start)/1e6)
        frames_done_before_next_packet += end<b
    return dict(frames=len(own), completed_before_next_packet=frames_done_before_next_packet,
                put_done_to_hal_done_ms=stats(own), hal_done_to_get_ms=stats(held),
                next_put_done_to_get_ms=stats(next_api), get_to_gstreamer_src_ms=stats(pad),
                hal_wait_call_ms=stats(wait))


def replay():
    out = {}
    clock = None
    for codec in ('mpeg4','h264'):
        docs = [read(f'live_{round_id}_{codec}') for round_id in (1,2)]
        assert all(d['frequency_hz']==[10**9]*2 and d['mask']==[1,2] for d in docs)
        pts = [[f['pts'] for f in d['frames']] for d in docs]
        if clock is None:
            clock = pts
        assert pts==clock and all(len(x)==100 for x in pts)
        rows = [f for d in docs for f in d['frames']]
        out[codec] = dict(published=len(rows), detections=sum(len(f['boxes']) for f in rows),
                          decode_mpp_ms=stats(f['decode_mpp_ms'] for f in rows),
                          mpp_to_coarse_ms=stats(f['mpp_to_coarse_ms'] for f in rows),
                          mpp_out_to_coarse_ms=stats((f['coarse']-f['decoded'])/1e6 for f in rows),
                          npu_ms=stats(f['npu_ms'] for f in rows))
    return out


if __name__=='__main__':
    report = dict(paced=pad_cases(), mpeg4_hal=hardware(), real_time_g0=replay())
    (HERE/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['mpeg4_hal'],indent=2))
    for codec,d in report['real_time_g0'].items():
        print(codec,d)
