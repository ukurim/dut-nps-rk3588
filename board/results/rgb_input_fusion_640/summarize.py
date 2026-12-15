import csv
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
prior = OUT.parent/'unified_640_typical/summarize.py'
spec = importlib.util.spec_from_file_location('panel_score',prior)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)
WINDOWS = panel.WINDOWS
ARMS = ('base','fused')
PHASES = ('live1','live2','live3','live4')
STAGES = dict(pull=('decoded','pulled'),rgb=('pulled','ready'),
              prep=('prefix_start','g0_input_ready'),front=('g0_input_ready','prefix_end'),
              join=('prefix_end','joined'),back=('joined','suffix_end'),
              motion=('lk_start','lk_end'),coarse=('ingress','coarse'))


def read(phase,clip,arm):
    folder = OUT/phase/clip/arm
    assert (folder/'.complete').is_file()
    d = json.loads((folder/(clip+'.json')).read_bytes())
    assert (d['freq_hz'],d['r0_split_at'],d['g0_mask'],d['r0_masks'])==([10**9]*2,[4,6],1,[2,4])
    assert d['lk_policy']['parallel_cached_pyramid'] and d['skip_corner_grid']
    assert (d['association_backend'],d['f2'],d['mode'],d['r0_budget_batches'])==('cpp',False,'full',None)
    assert d['ingress_policy']==('all' if phase=='fixed' else 'latest')
    rows = d['frames']
    frames = [r['frame'] for r in rows]
    assert frames==sorted(set(frames)) and all(r['eligible']==r['refined'] for r in rows)
    assert len(frames)+sum(r['skipped_ticks'] for r in rows)==WINDOWS[clip]
    with (folder/'fallback.csv').open() as f:
        fallbacks = [frames[int(e['ordinal'])-1] for e in csv.DictReader(f)]
    return rows, dict(missing=sorted(set(range(1,WINDOWS[clip]+1))-set(frames)),fallbacks=fallbacks)


def describe(rows):
    result = panel.timing(rows)
    for name,(s,e) in STAGES.items():
        times = [(r[e]-r[s])/1e6 for r in rows]
        result[name] = dict(mean=round(float(np.mean(times)),3),p95=round(float(np.percentile(times,95)),3))
    return result


def wait_breakdown(rows_by_run):
    values = []
    for rows in rows_by_run:
        for prev,r in zip(rows,rows[1:]):
            start,end = r['decoded'],r['pulled']
            def overlap(left,right):
                return max(0,min(end,right)-max(start,left))/1e6
            values.append(((r['end']-r['ingress'])/1e6,(end-start)/1e6,
                           overlap(prev['pulled'],prev['coarse']),
                           overlap(r['slot_wait_start'],r['slot_wait_end']) if r['slot_pending'] else 0.,
                           (r['joined']-r['prefix_end'])/1e6,(r['end']-r['submitted'])/1e6,
                           r['refined']))
    data = np.asarray(values)
    data = data[data[:,-1]>0]
    slow = data[data[:,0]>=np.percentile(data[:,0],95)]
    return {group:dict(zip(('final','decoded_to_pull','overlap_prev_g0','overlap_slot_wait',
                            'front_waits_lk','r0'),np.round(subset.mean(axis=0)[:6],3).tolist()),
                       n=len(subset)) for group,subset in [('all',data),('slowest_5pct',slow)]}


def main():
    report = {'windows':WINDOWS,'fixed':{},'live':{},'phases':{}}
    report['arms'] = {ARMS[0]:'Original G0.prepare_rgb and usual LK thread affinity.',
                      ARMS[1]:'G0.prepare_rgb replaced by fused_prepare on bound INT8 DMA. '
                              + ('First LK call temporarily pinned to CPUs 4–7.' if ARMS[1]=='combined'
                                 else 'Usual LK thread affinity.')}
    report['measurement'] = dict(unit='ms',first='MPP ingress to first track publication',
                                 final='MPP ingress to same-frame R0-ready, frames with refined boxes',
                                 rounds=list(PHASES),ingress='latest in live mode; all frames in fixed mode')
    all_rows = {a:[] for a in ARMS}
    by_round = {p:{a:[] for a in ARMS} for p in PHASES}
    pairs = {a:[] for a in ARMS}
    score_inputs = {}
    for c,n in WINDOWS.items():
        both = [read('fixed',c,a)[0] for a in ARMS]
        assert all([r['frame'] for r in rows]==list(range(1,n+1)) for rows in both)
        folders = [OUT/'fixed'/c/a for a in ARMS]
        fx = {k:sum(x[k]==y[k] for x,y in zip(*both)) for k in ('pre_f2_sha256','association_input_sha256','g0_lk_sha256')}
        fx['equal_files'] = {s:(folders[0]/(c+s)).read_bytes()==(folders[1]/(c+s)).read_bytes()
                             for s in ('.mot','.first.mot','.coarse.mot')}
        fx['boxes'] = [sum(r['refined'] for r in rows) for rows in both]
        report['fixed'][c] = fx
        for a,folder in zip(ARMS,folders):
            for stage,suffix in (('final','.mot'),('first','.first.mot')):
                score_inputs.setdefault(('fixed',a,stage),{})[c]=panel.quality(folder,c,suffix)
        clip_rows = {a:[] for a in ARMS}
        runs_by_arm = {a:[] for a in ARMS}
        paired = {a:[] for a in ARMS}
        runs = {}
        for phase in PHASES:
            runs[phase] = {}
            maps = {}
            for a in ARMS:
                rows,meta = read(phase,c,a)
                meta['fallback_mpp_final_ms'] = {str(r['frame']):round((r['end']-r['ingress'])/1e6,3)
                                                 for r in rows if r['frame'] in meta['fallbacks'] and r['refined']}
                runs[phase][a] = dict(meta,timing=describe(rows))
                by_round[phase][a].extend(rows)
                clip_rows[a].extend(rows)
                runs_by_arm[a].append(rows)
                maps[a]={r['frame']:(rows[i-1]['frame'] if i else 0,r) for i,r in enumerate(rows)}
                score_inputs.setdefault((phase,a,'final'),{})[c]=panel.quality(OUT/phase/c/a,c,'.mot')
            b,t = maps.values()
            for f in sorted(b.keys()&t.keys()):
                if b[f][0]==t[f][0] and b[f][1]['refined'] and panel.signature(b[f][1])==panel.signature(t[f][1]):
                    paired[ARMS[0]].append(b[f][1])
                    paired[ARMS[1]].append(t[f][1])
        report['live'][c] = dict(runs=runs)
        for a in ARMS:
            all_rows[a].extend(clip_rows[a])
            pairs[a].extend(paired[a])
            report['live'][c][a] = dict(timing=describe(clip_rows[a]),matched=describe(paired[a]),
                                       wait=wait_breakdown(runs_by_arm[a]),
                                       dropped=n*len(PHASES)-len(clip_rows[a]))
    report['overall'] = {a:dict(timing=describe(all_rows[a]),matched=describe(pairs[a]),
                                dropped=sum(WINDOWS.values())*len(PHASES)-len(all_rows[a])) for a in ARMS}
    report['phases'] = {p:{a:describe(by_round[p][a]) for a in ARMS} for p in PHASES}
    report['quality'] = {'.'.join(k):panel.combine(v) for k,v in score_inputs.items()}
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--combined',action='store_true')
    if parser.parse_args().combined:
        OUT = OUT/'combined'
        ARMS = ('base','combined')
        PHASES = ('live1','live2')
    main()
