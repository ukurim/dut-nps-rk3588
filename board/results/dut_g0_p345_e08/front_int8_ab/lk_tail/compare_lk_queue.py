"""Check fixed-frame equality and compare stock LK to the DUT two-thread queue."""
import argparse
import json
from pathlib import Path

from analyze import stats


def flow_ms(row):
    t = row['motion_profile']
    return (t['flow_end'] - t['pyramid_end']) / 1e6


def measure(rows):
    flow = [flow_ms(row) for row in rows if row['motion_profile']['previous_points']]
    return dict(lk_flow_ms=stats(flow), lk_flow_over_17ms=sum(x > 17 for x in flow),
                over_frame_period=sum(r['mpp_to_coarse_ms'] > 1000 / 29 for r in rows),
                **{k: stats(r[k] for r in rows) for k in (
                    'lk_after_gray_ms', 'motion_ms', 'mpp_to_coarse_ms', 'mpp_out_to_coarse_ms')})


def source(rows):
    return [(r['pts'], r['previous_pts']) for r in rows]


def compare(folder):
    order = ('live_1_tbb', 'live_1_queue', 'live_2_queue', 'live_2_tbb')
    trials = {k: json.loads((folder / (k + '.json')).read_text()) for k in ('fixed_tbb', 'fixed_queue', *order)}
    ref, candidate = (trials[k]['frames'] for k in ('fixed_tbb', 'fixed_queue'))
    assert len(ref) == len(candidate) == 100 and source(ref) == source(candidate)
    mismatches = {k: sum(a[k] != b[k] for a, b in zip(ref, candidate))
                  for k in ('pts', 'previous_pts', 'boxes', 'active')}
    mismatches.update({k: sum(a['sha256'][k] != b['sha256'][k] for a, b in zip(ref, candidate))
                       for k in ref[0]['sha256']})
    assert not any(mismatches.values()), mismatches
    for name, trial in trials.items():
        dispatch = trial['lk_queue_dispatches']
        assert dispatch['affine_difference'] == 0, name
        if name.endswith('_queue'):
            assert dispatch['flow'] == 4 * (trial['frames_out'] - 1), (name, dispatch)
        else:
            assert dispatch['flow'] == 0, name
    baseline_pts = source(trials[order[0]]['frames'])
    for name in order:
        trial = trials[name]
        assert trial['frequency_hz'] == [1_000_000_000] * 2, name
        assert trial['frames_out'] == trial['frames_in'] == 360, name
        assert source(trial['frames']) == baseline_pts, name
    grouped = {k: [r for name in order if name.endswith('_' + k) for r in trials[name]['frames']]
               for k in ('tbb', 'queue')}
    return dict(fixed_frames=len(ref), mismatches=mismatches, trial_order=order,
                dispatches={k: t['lk_queue_dispatches'] for k, t in trials.items()},
                same_source_and_predecessors=True,
                by_trial={k: measure(trials[k]['frames']) for k in order},
                pooled={k: measure(rows) for k, rows in grouped.items()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('runs', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    result = compare(args.runs)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    for name, modes in ((k, result[k]) for k in ('by_trial', 'pooled')):
        for mode, r in modes.items():
            print(name, mode, {s: [round(r[s][q], 2) for q in ('mean', 'p95', 'p99', 'max')]
                               for s in ('lk_flow_ms', 'mpp_to_coarse_ms')})
