import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent/'startup'
CLIPS = ('39','87','07','55','47')
ARMS = ('auto','first_big')


def load(phase,clip,arm):
    dest = OUT/phase/clip/arm
    assert (dest/'.complete').is_file()
    d = json.loads((dest/(clip+'.json')).read_bytes())
    assert d['source_frames']==20 and d['freq_hz']==[10**9]*2
    assert d['r0_split_at']==[4,6] and d['association_backend']=='cpp' and not d['f2']
    assert d['mode']=='full' and d['ingress_policy']==('all' if phase=='fixed' else 'latest')
    rr = d['frames']
    assert [r['frame'] for r in rr]==sorted(set(r['frame'] for r in rr))
    assert all(r['eligible']==r['refined'] for r in rr)
    assert rr[:2][0]['frame']==1 and rr[:2][1]['frame']==2
    return rr


def dist(values):
    return {k:round(float(v),3) for k,v in zip(('mean','p50','p95','max'),
                (np.mean(values),np.median(values),np.percentile(values,95),max(values)))}


def timings(runs):
    rows = [r for stream in runs for r in stream]
    ns = 1e6
    return dict(source=20*len(runs),dropped=20*len(runs)-len(rows),
                final=dist([(r['end']-r['ingress'])/ns for r in rows if r['refined']]),
                first=dist([(r['first_published']-r['ingress'])/ns for r in rows]),
                first_lk_after_ready=dist([(rr[0]['motion_worker_done']-rr[0]['lk_end'])/ns for rr in runs]),
                frame2_wait_previous=dist([max(0,rr[0]['motion_worker_done']-rr[1]['ready'])/ns for rr in runs]),
                frame2_lk_launch=dist([(rr[1]['lk_start']-rr[1]['ready'])/ns for rr in runs]),
                frame2_wait_residual=dist([(rr[1]['joined']-rr[1]['prefix_end'])/ns for rr in runs]),
                frame2_final=dist([(rr[1]['end']-rr[1]['ingress'])/ns for rr in runs]))


def main():
    report = {'clips':{},'overall':{},'rounds':{}}
    all_runs = {a:[] for a in ARMS}
    by_round = {i:{a:[] for a in ARMS} for i in range(1,7)}
    for c in CLIPS:
        fx = [load('fixed',c,a) for a in ARMS]
        assert all([r['frame'] for r in stream]==list(range(1,21)) for stream in fx)
        equal = {k:sum(x[k]==y[k] for x,y in zip(*fx)) for k in
                 ('g0_lk_sha256','association_input_sha256','pre_f2_sha256')}
        for suffix in ('.mot','.first.mot','.coarse.mot'):
            paths = [OUT/'fixed'/c/a/(c+suffix) for a in ARMS]
            equal[suffix]=paths[0].read_bytes()==paths[1].read_bytes()
        info = {'fixed':equal}
        for a in ARMS:
            streams = [load('live'+str(i),c,a) for i in range(1,7)]
            all_runs[a].extend(streams)
            for i,rr in enumerate(streams,1):
                by_round[i][a].append(rr)
            info[a]=timings(streams)
        report['clips'][c]=info
    for a in ARMS:
        report['overall'][a]=timings(all_runs[a])
    report['rounds']={i:{a:timings(v[a]) for a in ARMS} for i,v in by_round.items()}
    (OUT.parent/'startup_summary.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
