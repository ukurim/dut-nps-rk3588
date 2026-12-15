"""Pair LK work, scheduler state and on-CPU samples by source frame."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

from analyze import stats, summarize

HERE = Path(__file__).resolve().parent
NPS = HERE.parents[2] / 'nps_phasep2_64_20261126' / 'p234_ab'
sys.path.insert(0, str(NPS))
from summarize_gmc_stacks import locate, maps, symbolize


def stack_leaves_for_frames(folder, frames):
    if not (folder / 'stacks.csv').exists():
        return {}
    regions = maps(folder)
    @lru_cache(maxsize=65536)
    def resolve(address):
        return locate(regions, int(address, 16))
    grouped = defaultdict(list)
    begins = [f['motion_profile']['pyramid_end'] for f in frames]
    with (folder / 'stacks.csv').open() as file:
        for op, tid, start, end, time, addresses in csv.reader(file):
            start, end, time = map(int, (start, end, time))
            i = bisect_right(begins, start) - 1
            if i < 0 or not start <= time <= end:
                continue
            frame = frames[i]
            if op == 'LK' and int(tid) == frame['motion_tid'] and end <= frame['motion_profile']['flow_end']:
                grouped[frame['pts']].append(resolve(addresses.split(';', 1)[0]))
    return grouped


def measure_run(folder):
    raw = json.loads((folder / 'replay.json').read_text())
    frames = raw['frames']
    summary = summarize(folder, frames)
    leaves = stack_leaves_for_frames(folder, frames)
    # Resolve runtime-function names. OpenCV's stripped compute functions retain their offsets.
    runtime = {(path, pc) for addresses in leaves.values() for path, pc in addresses
               if Path(path).name.startswith(('libtbb', 'libc-', 'libc.so'))}
    symbols = symbolize([{'stacks': [(address,) for address in runtime]}])
    for row in summary['diagnostics']:
        levels = [x for x in row['opencv_body'] if 'LKTrackerInvoker' in x['operation']]
        flow = row['stages']['flow']
        row.update(lk_parallel_calls=len(levels), lk_parallel_wall_ms=sum(x['wall_ms'] for x in levels),
                   lk_all_body_cpu_ms=sum(x['body_cpu_ms'] for x in levels),
                   lk_owner_body_cpu_ms=sum(x['owner_body_cpu_ms'] for x in levels),
                   lk_owner_cpu_outside_body_ms=sum(x['owner_cpu_ms'] - x['owner_body_cpu_ms'] for x in levels),
                   lk_flow_wall_ms=flow['wall_ms'])
        sampled = leaves.get(row['pts'], [])
        row['lk_samples'] = len(sampled)
        row['lk_leaf_modules'] = Counter(Path(address[0]).name for address in sampled)
        row['lk_leaf_symbols'] = Counter(
            f'{Path(address[0]).name}:{symbols.get(address, hex(address[1]))}' for address in sampled)
        row['lk_yield_samples'] = sum('sched_yield' in symbols.get(address, '') for address in sampled)
    sampled = [r for r in summary['diagnostics'] if r['lk_samples']]
    summary['samples'] = sum(r['lk_samples'] for r in sampled)
    summary['frames_with_stacks'] = len(sampled)
    summary['frequency_hz'] = raw['frequency_hz']
    summary['coverage'] = [raw['frames_out'], raw['frames_in']]
    summary['precision'] = raw['precision']
    flow_rows = [r for r in summary['diagnostics'] if r['lk_parallel_calls']]
    if flow_rows:
        summary['lk_work'] = {k: stats(r[k] for r in flow_rows) for k in (
            'lk_flow_wall_ms', 'lk_all_body_cpu_ms', 'lk_owner_cpu_outside_body_ms')}
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('runs', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    reports = {}
    for replay in sorted(args.runs.glob('*/replay.json')):
        name = replay.parent.name
        result = measure_run(replay.parent)
        reports[name] = result
        print(name, f"{result['coverage'][0]}/{result['coverage'][1]}", 'LK stacks',result['samples'],
              'flow Mean/P99/Max', *(round(result['phases']['flow']['wall_ms'][k],2) for k in ('mean','p99','max')))
        for row in sorted(result['diagnostics'], key=lambda r: -r['lk_flow_wall_ms'])[:5]:
            print('frame', row['frame'], 'wall', round(row['lk_flow_wall_ms'], 3), 'runnable wait',
                  round(row['stages']['flow']['runnable_wait_ms'], 3), 'body CPU', round(row['lk_all_body_cpu_ms'], 3),
                  'caller CPU outside body', round(row['lk_owner_cpu_outside_body_ms'],3),
                  'stack leaves',row['lk_leaf_modules'])
    args.out.write_text(json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__':
    main()
