"""Validate the measured PTS windows and summarize the split-model experiment."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles

ROOT = Path(__file__).resolve().parent
TIMINGS = ('decode_ms', 'age_ms', 'prepare_ms', 'npu_front_ms', 'npu_back_ms', 'bridge_ms',
           'wait_ms', 'post_ms', 'lk_total_ms', 'corners_ms', 'lk_track_ms', 'luma_copy_ms',
           'warp_ms', 'residual_plane_ms', 'motion_ms', 'total_ms')


def read(tag):
    with (ROOT / f'{tag}.csv').open(newline='') as stream:
        return [{key: float(v) for key, v in row.items()} for row in csv.DictReader(stream)]


def stats(values):
    return dict(mean=mean(values), p50=median(values),
                p95=quantiles(values, n=100, method='inclusive')[94], max=max(values))


def describe(tag):
    rows = read(tag)
    assert len(rows) > 100
    assert 1e9 <= rows[0]['pts_ns'] < 1.11e9 and 10.8e9 < rows[-1]['pts_ns'] < 11e9
    assert all(row['pts_ns'] > row['previous_pts_ns'] for row in rows)
    assert all(rows[i]['pts_ns'] == rows[i+1]['previous_pts_ns'] for i in range(len(rows)-1))
    assert all(row['boxes'] > 0 for row in rows)
    assert tag == 'base' or all(row['residual_pixels'] > 0 for row in rows)
    gaps = Counter(round((r['pts_ns'] - r['previous_pts_ns'])*60/1e9) for r in rows)
    groups = {}
    if tag != 'base':
        for k, v in (('refresh', 0), ('reuse', 1)):
            group = [r for r in rows if r['corners_reused'] == v]
            groups[k] = dict(frames=len(group), motion_ms=stats([r['motion_ms'] for r in group]),
                             total_ms=stats([r['total_ms'] for r in group]))
    return dict(frames=len(rows), updates_per_second=len(rows)/10,
                stages={key: stats([row[key] for row in rows]) for key in TIMINGS},
                pts_deltas_in_input_frame_periods=dict(sorted(gaps.items())),
                by_corner_strategy=groups,
                residual_pixels=stats([row['residual_pixels'] for row in rows]))


results = {tag: describe(tag) for tag in ('base', 'serial', 'parallel', 'parallel_half')}
checked = read('verify')
assert len(checked) == 12 and all(row['zero_residual_changed'] == 1 for row in checked)
for tag in ('serial', 'parallel', 'parallel_half', 'verify'):
    assert 'shared P2 feature DMA-BUF: 1' in (ROOT / f'{tag}.log').read_text()
summary = dict(
    timing='H.264 AU enters MPP to P2/P3/P4 boxes after NMS; PTS in [1,11) seconds',
    source='1080p60hz.mov, latest-frame appsink',
    configuration='RKNN 2.5.0, mask 7, NPU 1 GHz, default DDR and 4 OpenCV threads',
    model='Split Z1 640 W8A8 with fixed nonzero untrained additive P2 fusion',
    residual='NV12 luma, LK partial affine, warp and validity mask, absolute difference, Gaussian blur; 160x160 input',
    resolutions=dict(serial=[1920,1080], parallel=[1920,1080], parallel_half=[960,540]),
    feature_buffer=dict(logical_bytes=614400,native_bytes=819200,shared_dmabuf=True),
    board_motion_input_check=dict(tested=len(checked),raw_p2_outputs_changed=len(checked)),
    build=json.loads((ROOT / 'build.json').read_text()),
    results=results,
)
(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
for tag, result in results.items():
    stage = result['stages']
    print(tag, result['frames'], result['updates_per_second'],
          {k: [round(stage[k][m], 2) for m in ('mean', 'p95')] for k in TIMINGS})
