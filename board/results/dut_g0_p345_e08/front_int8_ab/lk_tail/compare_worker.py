"""Summarize the 100-frame parity check and the interleaved full-video replay."""
import argparse
from itertools import chain
import json
from pathlib import Path

from analyze import stats


def timeline(rows):
    return [(r['pts'], r['previous_pts']) for r in rows]


def measure(rows):
    dispatch = [(r['motion_profile']['residual_start'] - r['motion_profile']['affine_ready']) / 1e6 for r in rows]
    distribution = {k: stats(r[k] for r in rows) for k in ('motion_ms', 'lk_after_gray_ms', 'mpp_to_coarse_ms',
                                                            'mpp_out_to_coarse_ms', 'rga_ms')}
    distribution.update(residual_dispatch_ms=stats(dispatch), dispatch_over_1ms=sum(x > 1 for x in dispatch),
                        misses_29hz_period=sum(r['mpp_to_coarse_ms'] > 1000 / 29 for r in rows))
    return distribution


def compare(data):
    reference = data['fixed_original']['frames']
    assert len(reference) == 100
    parity = {}
    for name in ('fixed_async', 'fixed_worker'):
        frames = data[name]['frames']
        assert timeline(frames) == timeline(reference)
        parity[name] = {
            field: sum(a[field] != b[field] for a, b in zip(reference, frames))
            for field in ('pts', 'previous_pts', 'active', 'boxes')}
        parity[name].update({k: sum(a['sha256'][k] != b['sha256'][k] for a, b in zip(reference, frames))
                             for k in reference[0]['sha256']})
    order = ('1_async', '1_worker', '2_worker', '2_async')
    rows = {name: data[name]['frames'] for name in order}
    assert all(data[name]['frequency_hz'] == [1_000_000_000] * 2 for name in order)
    for name, run in rows.items():
        assert len(run) == data[name]['frames_in'] == data[name]['frames_out'] == 860
        assert timeline(run) == timeline(rows[order[0]])
        assert data[name]['persistent_residual_worker'] == name.endswith('_worker')
    per_run = {name: measure(run) for name, run in rows.items()}
    pooled = {arm: measure(list(chain.from_iterable(run for name,run in rows.items() if name.endswith('_' + arm))))
              for arm in ('async', 'worker')}
    return dict(fixed_frames=len(reference), fixed_parity_disagreements=parity, order=order,
                per_run=per_run, pooled=pooled, same_source_and_predecessors=True,
                npu_frequency_before_after_hz=data[order[0]]['frequency_hz'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('runs', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    report = compare({path.stem: json.loads(path.read_text()) for path in args.runs.glob('*.json')})
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
