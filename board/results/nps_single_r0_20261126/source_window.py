"""Match the hardware decoder's published buffers against the original presentation timeline."""
from fractions import Fraction
import json
import subprocess

# qtdemux/parser and ffprobe can round the same tick to adjacent nanoseconds.
PTS_TOLERANCE_NS = 2000

def prefix_pts(path, count):
    probe = subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-read_intervals', f'%+#{count + 32}',
        '-show_packets', '-show_streams', '-show_entries', 'packet=pts:stream=time_base',
        '-of', 'json', str(path),
    ], capture_output=True, check=True, text=True)
    timeline = json.loads(probe.stdout)
    ticks = sorted(int(packet['pts']) for packet in timeline['packets'])
    if len(ticks) < count or len(ticks) != len(set(ticks)):
        raise ValueError('Source has insufficient or ambiguous presentation timestamps')
    scale = Fraction(timeline['streams'][0]['time_base']) * 1_000_000_000
    return [round((tick - ticks[0]) * scale) for tick in ticks[:count]]

def validate_window(rows, stamps, expected_pts, fixed):
    if len(stamps) != len(expected_pts):
        raise ValueError('Decoder and source windows have different lengths')
    mapping = {}
    for i, (hardware, original) in enumerate(zip(stamps, expected_pts), 1):
        pts = int(hardware[0])
        if abs(pts - original) > PTS_TOLERANCE_NS or pts in mapping:
            raise ValueError(f'Source frame {i} has original PTS {original}, hardware PTS {pts}')
        mapping[pts] = i
    for row in rows:
        index = mapping[row['pts']]
        if row['ingress'] != stamps[index-1][1]:
            raise ValueError(f'Source frame {index} ingress timestamp mismatch')
        row['frame'] = index
    if fixed and len(rows) != len(stamps):
        raise ValueError(f'Fixed window published {len(rows)} of {len(stamps)} source frames')
