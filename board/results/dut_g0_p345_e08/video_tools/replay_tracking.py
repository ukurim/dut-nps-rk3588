"""Run the DUT H.264 replay with the existing ordered C++ MOT association."""
from argparse import Namespace
from bisect import bisect_left
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch
import sys

import numpy as np

import replay_dut as dut
from mot640 import StreamingTracker

video, output = map(Path,sys.argv[1:])
frame_count = int(dut.video_info(video)['nb_frames'])
source_pts = dut.prefix_pts(video,frame_count)
finish = dut.finish_detection
previous = -1
matrix = np.eye(3,dtype=np.float64)


def track_frame(g, rgb, stamps, pulled, ready, prep, ort, fingerprints):
    global previous
    result = finish(g,rgb,stamps,pulled,ready,prep,ort,fingerprints)
    start = monotonic_ns()
    pts = result['pts']
    pos = bisect_left(source_pts,pts,lo=previous+1)
    best = min(range(max(previous+1,pos-1),min(len(source_pts),pos+1)),
               key=lambda i:abs(source_pts[i]-pts))
    if abs(source_pts[best]-pts)>2000:
        raise ValueError(f'Unmatched tracking PTS {pts}')
    skipped = best-previous-1
    if skipped:
        tracker.skip(skipped)
    previous = best

    matrix[:2] = ready.result()[0]
    detections = np.zeros((len(result['boxes']),6),dtype=np.float32)
    if len(detections):
        detections[:,:5] = result['boxes']
    rows,_ = tracker.step(detections,matrix)
    tracks = [dict(id=int(r['id']), raw_id=int(r['raw_id']), box_xywh=r['xywh'].tolist(),
                   score=float(r['score']), detection_index=int(r['row'])) for r in rows]
    published = monotonic_ns()
    result.update(tracks=tracks, tracked_ns=published, tracking_ms=(published-start)/1e6,
                  mpp_to_track_ms=(published-result['ingress'])/1e6)
    return result


with StreamingTracker() as tracker, patch.object(dut,'finish_detection',track_frame):
    dut.run(Namespace(video=video,out=output,frames=frame_count,phase='live',
                      mask=2,split=True,samples=5,score=.25,verify=False,fingerprints=False,
                      feature_audit=False,optimize=['rgb','output','dfl'],cross=True,depth=2,
                      partition=dut.HERE/'partition_p3_p45',early_encode=True,warm_workers=True))
