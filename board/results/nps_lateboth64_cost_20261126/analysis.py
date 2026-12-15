"""Summarize the identically timestamped arms; preserve source-frame drops and partial pairing."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean


STAGES = {
    'decode': ('ingress', 'decoded'), 'pull_wait': ('decoded', 'pulled'),
    'rgb_ready': ('pulled', 'ready'), 'rgb_pack': ('prefix_start', 'g0_input_ready'),
    'front': ('g0_input_ready', 'prefix_end'), 'gray': ('lk_start', 'gray_ready'),
    'lk_after_gray': ('gray_ready', 'affine_ready'), 'motion_to_affine': ('lk_start', 'affine_ready'),
    'residual': ('residual_start', 'residual_done'), 'motion_to_plane': ('lk_start', 'lk_end'),
    'registration_diff_mask': ('res0', 'res4'), 'residual_blur': ('res4','res5'),
    'residual_resize_pad': ('res5','res6'), 'residual_downsample160': ('res6','res7'),
    'front_wait': ('prefix_end', 'joined'), 'bridge_and_back': ('joined', 'suffix_end'),
    'decode_nms': ('suffix_end', 'coarse'), 'join_to_coarse': ('joined', 'coarse'),
    'pull_to_coarse': ('pulled', 'coarse'), 'mpp_to_coarse': ('ingress', 'coarse'),
    'mpp_to_first': ('ingress', 'first_published'), 'mpp_to_final': ('ingress', 'end'),
}
API_STAGES = {
    'front_rknn_run': ('front_run_start', 'front_run_end'),
    'front_output': ('front_run_end', 'front_read_end'), 'feature_conversion_and_sync': ('bridge_start', 'features_done'),
    'residual_pack_sync': ('features_done', 'bridge_done'), 'bridge_total': ('bridge_start', 'bridge_done'),
    'back_rknn_run': ('back_run_start', 'back_run_end'), 'back_output': ('back_run_end', 'back_read_end'),
}
METRICS = [*STAGES, *API_STAGES]


def stats(values):
    x = sorted(val for val in values if val is not None)
    if not x:
        return None
    def percentile(p):
        k = (len(x) - 1) * p
        left = int(k)
        return x[left] + (k - left) * (x[min(left + 1, len(x) - 1)] - x[left])
    return {k:round(v, 4) for k, v in [('mean',mean(x)), ('p50',percentile(.5)),
                                         ('p95',percentile(.95)), ('p99',percentile(.99))]}


def stage_stats(rows):
    return {name: stats(r.get(name) for r in rows) for name in METRICS}


def groups(rows):
    live = [r for r in rows if r['published']]
    return dict(input=len(rows), processed=len(live), dropped=len(rows)-len(live),
                detections=sum(r['detections'] for r in live), refined=sum(r['refined'] for r in live),
                fast_full_residual_frames=sum(r.get('fast_hit',False) for r in live),
                fallback_frames=[r['frame'] for r in live if r['rescue']], ms=stage_stats(live))


def pair(rows_a, rows_b):
    assert [(r['frame'],r['pts_ns']) for r in rows_a] == [(r['frame'],r['pts_ns']) for r in rows_b]
    common = [(a,b) for a,b in zip(rows_a,rows_b) if a['published'] and b['published']]
    matched = [(a,b) for a,b in common if a['prev'] == b['prev']]
    def paired_summary(pairs):
        sides = [[pair[i] for pair in pairs] for i in (0,1)]
        values = [stage_stats(side) for side in sides]
        return dict(count=len(pairs), affine_identical=sum(a['affine'] == b['affine'] for a,b in pairs),
                    current_ms=values[0], candidate_ms=values[1],
                    difference_in_mean_and_percentiles_ms={k: {
                        q:round(values[1][k][q] - values[0][k][q], 4) for q in ('mean','p95','p99')}
                        for k in METRICS if all(v[k] is not None for v in values)},
                    per_frame_difference_ms={k:stats(b[k]-a[k] for a,b in pairs
                                                      if a.get(k) is not None and b.get(k) is not None) for k in METRICS})
    return dict(common=paired_summary(common), same_predecessor=paired_summary(matched))


def parse_window(dest, clip):
    data = json.loads((dest/f'{clip}.json').read_bytes())
    rframes = data['frames']
    src = data['source_times_ns']
    assert data['motion_profiled'] and len(src) == data['source_frames']
    fallback = set()
    if (dest/'fallback.csv').exists():
        with (dest/'fallback.csv').open() as f:
            fallback = {int(r['ordinal']) for r in csv.DictReader(f)}
    idx = {r['frame']:(ordinal,r) for ordinal,r in enumerate(rframes,1)}
    assert len(idx) == len(rframes)
    prev = 0
    rows = []
    for i,s in enumerate(src,1):
        item = dict(frame=i, prev=prev, published=i in idx, pts_ns=s[0])
        if i in idx:
            ordinal, r = idx[i]
            assert r['pts_ns'] == s[0] and r['ingress'] == s[1]
            mark = {**r, **r['motion_profile'], **r.get('g0_api',{})}
            marks = r['motion_profile']['residual_marks']
            full_fast = data['residual_size'] == 640 and marks[0] < marks[1] == marks[2] == marks[3] == marks[4]
            for n,ts in enumerate(marks):
                mark[f'res{n}'] = ts
            item.update(detections=r['detections'], refined=r['refined'], tracks=r['tracks'],
                        tracking_boxes=r['tracking_input_boxes'], rescue=ordinal in fallback,
                        fast_hit=r.get('full_residual_fast_hit',full_fast),
                        affine=r['lk_affine'], corner_refresh_ms=mark['corner_ms'])
            for name,(a,b) in {**STAGES,**API_STAGES}.items():
                if a in mark and b in mark:
                    value = (mark[b] - mark[a]) / 1e6
                    assert value >= 0, (name, a, b, value)
                    item[name] = value if name != 'mpp_to_final' or r['refined'] else None
            prev = i
        rows.append(item)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--dest', type=Path, help='Alternative writable directory for summaries')
    args = p.parse_args()
    paths = sorted(args.out.glob('*/*/*/done.json'))
    if not paths:
        p.error('No completed windows in the specified directory')
    table, windows, summary, source_hashes = [], defaultdict(dict), {}, {}
    for path in paths:
        meta = json.loads(path.read_bytes())
        phase, clip, arm = (meta[k] for k in ('phase','clip','arm'))
        rows = parse_window(path.parent,clip)
        assert source_hashes.setdefault(clip,meta['source_sha256']) == meta['source_sha256']
        table.extend(dict(phase=phase,clip=clip,arm=arm,**r) for r in rows)
        windows[phase,clip][arm] = rows
        summary['/'.join((phase,clip,arm))] = groups(rows)
    # Combine frame samples before computing a percentile. Keep fixed and live separate,
    # since the keep-all fixed replay can accumulate latency behind a slower detector.
    complete_windows = list(windows.items())
    aggregate = defaultdict(lambda: defaultdict(list))
    for (phase,clip),arms in complete_windows:
        for arm,rows in arms.items():
            keys = [(phase,'all')]
            if phase.startswith('live'):
                keys.extend([('live',clip),('live','all')])
            for key in keys:
                aggregate[key][arm].extend(rows)
    for (phase,clip),arms in aggregate.items():
        for arm,rows in arms.items():
            summary['/'.join((phase,clip,arm))] = groups(rows)
    paired = {}
    # For the paired aggregate include only windows where both arms have finished.
    for (phase,clip), arms in complete_windows:
        if 'current' not in arms:
            continue
        for arm,rows in arms.items():
            if arm != 'current':
                paired['/'.join((phase,clip,arm))] = pair(arms['current'], rows)
    candidates = sorted({a for arms in windows.values() for a in arms if a != 'current'})
    for arm in candidates:
        grouped_pairs = defaultdict(lambda: ([], []))
        for (phase, clip),arms in complete_windows:
            if 'current' not in arms or arm not in arms:
                continue
            keys = [(phase, 'all')]
            if phase.startswith('live'):
                keys.extend([('live', clip), ('live', 'all')])
            for key in keys:
                base, cand = grouped_pairs[key]
                base.extend(arms['current'])
                cand.extend(arms[arm])
        for (phase,clip),sides in grouped_pairs.items():
            paired['/'.join((phase,clip,arm))] = pair(*sides)
    out = args.dest or args.out/'analysis'
    out.mkdir(exist_ok=True)
    for name,data in [('windows',summary),('paired',paired)]:
        (out/f'{name}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    keys = ['phase','clip','arm','frame','prev','published','pts_ns','detections','refined','tracking_boxes',
            'tracks','rescue','fast_hit','corner_refresh_ms',*METRICS]
    with (out/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        w.writeheader()
        w.writerows(table)
    print('phase clip arm frames/dropped front LK-after-gray residual wait back decode pull→coarse MPP→coarse (mean/P95 ms)')
    for key,s in summary.items():
        ms=s['ms']
        print(key,s['processed'],s['dropped'],*[f"{ms[k]['mean']:.2f}/{ms[k]['p95']:.2f}" for k in (
              'front','lk_after_gray','residual','front_wait','bridge_and_back','decode_nms','pull_to_coarse','mpp_to_coarse')])


if __name__ == '__main__':
    main()
