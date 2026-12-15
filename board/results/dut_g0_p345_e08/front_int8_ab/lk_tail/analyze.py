"""Align the DUT LK/affine spans to the tracefs monotonic scheduler clock."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import mean


EVENT = re.compile(r'-(\d+)\s+\[(\d+)\]\s+\S+\s+(\d+)\.(\d+): (\w+): (.*)')
SWITCH = re.compile(r'prev_comm=(.*?) prev_pid=(\d+) .*?prev_state=(\S+) ==> next_comm=(.*?) next_pid=(\d+)')
WAKE = re.compile(r'\bpid=(\d+)\b')


def read_scheduler(path, tid):
    begins = {}
    intervals = []
    wakeups = []
    children = []
    first_switch = {}
    counts, first, last = None, None, None
    with gzip.open(path, 'rt') as lines:
        for line in lines:
            header = re.search(r'entries-in-buffer/entries-written:\s*(\d+)/(\d+)', line)
            if header:
                counts = tuple(map(int, header.groups()))
            event = EVENT.search(line)
            if not event:
                continue
            owner, cpu, sec, sub, kind, body = event.groups()
            stamp = int(sec) * 10**9 + int(sub.ljust(9, '0'))
            first = stamp if first is None else min(first, stamp)
            last = stamp if last is None else max(last, stamp)
            if kind == 'sched_switch':
                previous_task, old, state, next_task, new = SWITCH.match(body).groups()
                first_switch.setdefault(int(new), (stamp, int(cpu), int(old), previous_task, state))
                if int(old) == tid and cpu in begins:
                    intervals.append((begins.pop(cpu), stamp, state, cpu, next_task))
                if int(new) == tid:
                    begins[cpu] = stamp
            elif kind in ('sched_wakeup', 'sched_wakeup_new'):
                woken_tid = int(WAKE.search(body)[1])
                if woken_tid == tid:
                    wakeups.append(stamp)
                if kind == 'sched_wakeup_new' and int(owner) == tid:
                    children.append((stamp, woken_tid))
    if counts is None or counts[0] != counts[1] or not intervals:
        raise ValueError(f'Incomplete scheduler trace {path}, counts={counts}, motion TID={tid}')
    dispatches = [(stamp, child, first_switch[child]) for stamp, child in sorted(children)
                  if child in first_switch]
    return sorted(intervals), sorted(wakeups), first, last, counts[0], dispatches


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def phase(begin, end, intervals, starts, wakeups):
    on = runnable = sleeping = unknown = 0
    waits = []
    start_index = max(0, bisect_right(starts, begin) - 1)
    stop_index = min(len(intervals), bisect_right(starts, end))
    for i in range(start_index, stop_index):
        start, stop, state, cpu, task = intervals[i]
        on += overlap(begin, end, start, stop)
        if i + 1 == len(intervals):
            break
        restart = intervals[i + 1][0]
        waiting = overlap(begin, end, stop, restart)
        if not waiting:
            continue
        woken = bisect_left(wakeups, stop)
        if state.startswith('R'):
            runnable += waiting
        elif woken < len(wakeups) and wakeups[woken] <= restart:
            sleeping += overlap(begin, end, stop, wakeups[woken])
            runnable += overlap(begin, end, wakeups[woken], restart)
        else:
            unknown += waiting
        if waiting >= 1e6:
            waits.append(dict(at_ms=(stop - begin) / 1e6, wall_ms=waiting / 1e6,
                              prev_state=state, cpu=int(cpu), next_task=task))
    if abs((end - begin) - (on + runnable + sleeping + unknown)) > 5000:
        raise ValueError(f'Incomplete thread coverage in {begin}:{end}')
    return dict(wall_ms=(end - begin) / 1e6, scheduled_ms=on / 1e6,
                runnable_wait_ms=runnable / 1e6, sleep_ms=sleeping / 1e6,
                unclassified_ms=unknown / 1e6, waits=waits)


def read_body_trace(path):
    grouped = defaultdict(list)
    if not path.exists():
        return grouped
    with path.open() as data:
        for values in csv.reader(data):
            outer_a, outer_b, _, kind, size, a, b, owner, vol, preempt, calls, body, owner_body, longest, first, last = values
            if not calls or int(calls) == 0:
                continue
            grouped[(int(outer_a), int(outer_b))].append(dict(
                operation=kind, size=int(size), start_ns=int(a), end_ns=int(b),
                wall_ms=(int(b) - int(a)) / 1e6, owner_cpu_ms=int(owner) / 1e6,
                body_cpu_ms=int(body) / 1e6, owner_body_cpu_ms=int(owner_body) / 1e6,
                body_calls=int(calls), longest_body_wall_ms=int(longest) / 1e6,
                before_body_ms=(int(first) - int(a)) / 1e6, after_body_ms=(int(b) - int(last)) / 1e6,
                voluntary_switches=int(vol), involuntary_switches=int(preempt)))
    return grouped


def stats(items):
    items = sorted(items)
    result = dict(n=len(items), mean=mean(items), max=items[-1])
    for percentile in (50, 95, 99):
        at = (len(items) - 1) * percentile / 100
        left = int(at)
        right = min(left + 1, len(items) - 1)
        result[f'p{percentile}'] = items[left] + (at - left) * (items[right] - items[left])
    return result


def summarize(folder, frames):
    summary = dict(frames=len(frames), end_to_end=stats(f['mpp_to_coarse_ms'] for f in frames),
                   gmc=stats(f['motion_ms'] for f in frames),
                   gray_to_affine=stats(f['lk_after_gray_ms'] for f in frames))
    trace = folder / 'scheduler.txt.gz'
    if not trace.exists():
        return summary
    tids = {f['motion_tid'] for f in frames}
    tid, = tids
    intervals, wakeups, first, last, events, dispatches = read_scheduler(trace, tid)
    starts = [i[0] for i in intervals]
    bodies = [(a, b, span) for file in ('pyramid.csv', 'parallel.csv')
              for (a, b), spans in read_body_trace(folder / file).items() for span in spans]
    bodies.sort(key=lambda record: record[0])
    body_starts = [a for a, _, _ in bodies]
    scored = []
    for f in frames:
        t = f['motion_profile']
        lk_stamps = [f['gray_ready'], t['pyramid_end'], t['flow_end'], t['selection_end'], t['affine_ready']]
        assert first < f['lk_start'] <= lk_stamps[0] <= lk_stamps[1] <= lk_stamps[2] <= lk_stamps[3] <= lk_stamps[4] <= f['lk_end'] < last
        phases = {k: phase(a, b, intervals, starts, wakeups) for k, a, b in zip(
            ('pyramid', 'flow', 'selection', 'fit'), lk_stamps, lk_stamps[1:])}
        phases['gray_to_affine'] = phase(lk_stamps[0], lk_stamps[-1], intervals, starts, wakeups)
        body_start = bisect_left(body_starts, lk_stamps[0])
        body_stop = bisect_right(body_starts, lk_stamps[-1])
        matched = [dict(span, phase='pyramid' if b <= lk_stamps[1] else 'flow')
                   for a, b, span in bodies[body_start:body_stop] if b <= lk_stamps[-1]]
        row = dict(frame=f['frame'], pts=f['pts'], end_to_end_ms=f['mpp_to_coarse_ms'],
                   gmc_ms=f['motion_ms'], stages=phases, rga_ms=f['rga_ms'],
                   residual_dispatch_ms=(t['residual_start']-t['affine_ready'])/1e6,
                   residual_ms=f['residual_ms'], previous_points=t['previous_points'],
                   tracked_points=t['tracked_points'], inliers=t['inliers'], opencv_body=matched)
        eligible = [(wake, child, switch) for wake, child, switch in dispatches
                    if t['affine_ready'] <= wake <= switch[0] <= t['residual_start']]
        if len(eligible) == 1:
            wake, child, (start, cpu, previous, name, state) = eligible[0]
            row['residual_child_dispatch'] = dict(tid=child, cpu=cpu, previous_tid=previous,
                                                  previous_task=name, previous_state=state,
                                                  affine_to_wakeup_ms=(wake-t['affine_ready'])/1e6,
                                                  wakeup_to_cpu_ms=(start-wake)/1e6,
                                                  cpu_to_body_ms=(t['residual_start']-start)/1e6)
        scored.append(row)
    summary.update(trace_events=events, motion_tid=tid,
                   phases={k: {field: stats(r['stages'][k][field] for r in scored)
                               for field in ('wall_ms', 'scheduled_ms', 'runnable_wait_ms', 'sleep_ms', 'unclassified_ms')}
                           for k in scored[0]['stages']}, diagnostics=scored)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    reports = {}
    baseline = None
    for path in sorted(args.runs.glob('*/replay.json')):
        raw = json.loads(path.read_text())
        frames = raw['frames']
        pts = [(f['pts'], f['previous_pts']) for f in frames]
        if baseline is None:
            baseline = pts
        report = summarize(path.parent, frames)
        report.update(freq_hz=raw['frequency_hz'], same_source_and_predecessors=pts == baseline,
                      requested=raw['frames_in'])
        reports[path.parent.name] = report
        print(path.parent.name, len(frames), 'coarse', *(round(report['end_to_end'][k], 2) for k in ('mean', 'p95', 'p99', 'max')))
    args.output.write_text(json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__':
    main()
