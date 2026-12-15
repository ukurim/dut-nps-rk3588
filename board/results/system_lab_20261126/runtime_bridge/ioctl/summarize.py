"""Reconcile successful kernel ioctls with direction and byte ranges from the local ABI."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
scope_re = re.compile(r'BRIDGE_MARK (\w+) (\d+) (front|back) (\w+) ([BE])')
sync_re = re.compile(r'C_SYNC obj=(\d+) flags=(\d+) offset=(\d+) size=(\d+)')
cmd_re = re.compile(r'ioctl\(\d+</dev/dri/card1<[^>]*>>, (0x[0-9a-f]+) .* = ([-\d]+) ')
submit_cmd, sync_cmd = '0xc0686441', '0xc0206445'
checks = json.loads((root / 'checks.json').read_text())
arms = sorted({r['arm'] for r in checks})
assert len(checks) == 8 and len(arms) == 2
assert {r['frame'] for r in checks} == set(range(4))
assert len({tuple(r['heads'].values()) for r in checks}) == 4
for i in range(4):
    pair = [r for r in checks if r['frame'] == i]
    assert len(pair) == 2 and pair[0]['heads'] == pair[1]['heads']


def boundaries(active, match):
    arm, frm, graph, api, edge = match.groups()
    scope = (arm, int(frm), graph, api)
    if edge == 'B':
        assert active is None
        return scope
    assert active == scope
    return None


def csvfile(name, rows):
    with (root / name).open('w', newline='') as f:
        write = csv.DictWriter(f, fieldnames=rows[0])
        write.writeheader()
        write.writerows(rows)


syncs = defaultdict(list)
occurrences = Counter()
active = None
for line in (root / 'scope.log').read_text().splitlines():
    event = scope_re.search(line)
    if event:
        active = boundaries(active, event)
        if active:
            occurrences[active] += 1
        continue
    sync = sync_re.search(line)
    if sync and active:
        obj, flags, offset, size = map(int, sync.groups())
        syncs[active].append({'obj': obj, 'flags': flags, 'offset': offset, 'bytes': size})
assert active is None

cmd = defaultdict(Counter)
markers = Counter()
for line in (root / 'syscalls.log').read_text().splitlines():
    event = scope_re.search(line) if 'write(2' in line else None
    if event:
        active = boundaries(active, event)
        if active:
            markers[active] += 1
        continue
    if active and 'ioctl(' in line and '</dev/dri/card1<' in line:
        found = cmd_re.search(line)
        if not found:
            raise ValueError(f'Unparsed in-stage ioctl: {line}')
        number, ret = found.groups()
        if number in (submit_cmd, sync_cmd) and ret != '0':
            raise ValueError(f'Failed monitored request: {line}')
        if ret == '0':
            cmd[active][number] += 1
assert active is None and occurrences == markers

records, ranges = [], []
metrics = ['submit_count', 'sync_count', 'to_device_count', 'to_device_bytes',
           'from_device_count', 'from_device_bytes', 'bidirectional_count', 'bidirectional_bytes']
for scope in sorted(occurrences):
    arm, frm, graph, api = scope
    labels = {'arm': arm, 'frame': frm, 'graph': graph, 'api': api}
    assert cmd[scope][sync_cmd] == len(syncs[scope])
    counts = dict(api_calls=occurrences[scope], submit_count=cmd[scope][submit_cmd], sync_count=len(syncs[scope]))
    for flags, key in [(1, 'to_device'), (2, 'from_device'), (3, 'bidirectional')]:
        selected = [r for r in syncs[scope] if r['flags'] == flags]
        counts[key+'_count'] = len(selected)
        counts[key+'_bytes'] = sum(r['bytes'] for r in selected)
    assert sum(counts[s+'_count'] for s in ('to_device', 'from_device', 'bidirectional')) == counts['sync_count']
    records.append(dict(**labels, **counts))
    ranges.extend(dict(**labels, **r) for r in syncs[scope])
csvfile('stages.csv', records)
csvfile('ranges.csv', ranges)

stats = []
for arm in arms:
    for graph in ('front', 'back', 'both'):
        by_frame = []
        for i in range(4):
            items = [r for r in records if r['arm'] == arm and r['frame'] == i and
                     (graph == 'both' or r['graph'] == graph)]
            assert items and sum(r['submit_count'] for r in items) > 0
            by_frame.append({k: sum(r[k] for r in items) for k in metrics})
        same = all(d == by_frame[0] for d in by_frame)
        stats.append({'arm': arm, 'graph': graph, 'all_frames_equal': same, 'frames': by_frame})
(root / 'summary.json').write_text(json.dumps(stats, indent=2)+'\n')
for s in stats:
    print(s['arm'], s['graph'], s['all_frames_equal'], s['frames'][0])
