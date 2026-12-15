"""Run the original HEVC MP4 and preserve gaps in the hardware timestamps."""
from argparse import Namespace
from bisect import bisect_left
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
import subprocess

import replay_dut as dut

video, output = map(Path, sys.argv[1:])
metadata = json.loads(subprocess.check_output([
    'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
    'stream=codec_name,width,height,time_base,nb_frames,avg_frame_rate', '-of', 'json', str(video)
]))['streams'][0]
assert metadata['codec_name'] == 'hevc'
dut.video_info = lambda _: metadata
first_packet = json.loads(subprocess.check_output([
    'ffprobe','-v','error','-select_streams','v:0','-read_intervals','%+#1',
    '-show_entries','packet=dts','-of','json',str(video)]))['packets'][0]
shift = round(max(0,-int(first_packet['dts'])) * Fraction(metadata['time_base']) * 1_000_000_000)
original_pts = dut.prefix_pts(video,int(metadata['nb_frames']))
expected = [pts+shift for pts in original_pts]
dut.prefix_pts = lambda _video,_count: expected
print('GStreamer timestamp shift in ns',shift,flush=True)
call = dut.Board.call
validate = dut.validate_window
fallback = False


def capture_call(self, name, *args):
    global fallback
    try:
        return call(self, name, *args)
    except RuntimeError as exc:
        if name != 'mot_window_times' or 'incomplete' not in str(exc):
            raise
        fallback = True


def validate_partial(rows, stamps, pts, fixed):
    if not fallback:
        return validate(rows, stamps, pts, fixed)

    def index(timestamp):
        pos = bisect_left(expected,timestamp)
        nearest = min(range(max(0,pos-1),min(len(expected),pos+1)),
                      key=lambda i: abs(expected[i]-timestamp))
        if abs(expected[nearest]-timestamp) > 2000:
            return None
        return nearest

    stages = {'ingress':1, 'decoded':2, 'appsink':3}
    stamps.fill(-1)
    stamps[:,0] = expected
    unmapped = dict.fromkeys(stages,0)
    for ln in Path(os.environ['DUT_HEVC_TIMESTAMPS']).read_text().splitlines():
        kind, ts, ns = ln.split()
        i = index(int(ts))
        if i is None:
            unmapped[kind] += 1
            continue
        stamps[i,stages[kind]] = int(ns)
    assert unmapped['ingress'] == unmapped['decoded'] == 0, unmapped
    for row in rows:
        i = index(row['pts'])
        assert i is not None and all(stamps[i,1:3]>=0), row['pts']
        row['frame'] = i+1
        # The original collector records the exact application timestamps.
        stamps[i,1:3] = row['ingress'], row['decoded']
    assert all(b['frame']>a['frame'] for a,b in zip(rows,rows[1:]))
    print('Unmapped timestamp events',unmapped,'missing source timestamps',
          {name:[i+1 for i,row in enumerate(stamps) if row[column]<0]
           for name,column in stages.items()})


dut.Board.call = capture_call
dut.validate_window = validate_partial
dut.run(Namespace(video=video, out=output, frames=len(expected), phase='live',
                  mask=2, split=True, samples=5, score=.25, verify=False,
                  fingerprints=False, feature_audit=False, optimize=['rgb','output','dfl'],
                  cross=True, depth=2, partition=dut.HERE/'partition_p3_p45',
                  early_encode=True, warm_workers=True))
