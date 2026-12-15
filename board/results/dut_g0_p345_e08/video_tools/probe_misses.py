"""Measure raw classifier scores and isolate motion fusion at the same RGB inputs."""
from argparse import Namespace
from bisect import bisect_left
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import replay_dut as dut

video, reference, output = map(Path,sys.argv[1:])
frames = json.loads(reference.read_bytes())['frames']
count = len(frames)
observed = [r for r in frames if r['boxes']]
t_observed = [r['pts'] for r in observed]
empty = [r['frame'] for r in frames if not r['boxes']]
probe_frames = {i+di for i in empty for di in range(-3,4)}
probe_frames.update((1,40,100,150,220,300,400,460,550,720,840))
by_pts = {r['pts']:r['frame'] for r in frames if r['frame'] in probe_frames}
zeros = np.zeros((640,640),np.uint8)
finish = dut.finish_detection


def expected_box(pts):
    i = bisect_left(t_observed,pts)
    if i==0 or i==len(observed) or t_observed[i]==pts:
        return np.array(observed[min(i,len(observed)-1)]['boxes'][0][:4])
    left,right = observed[i-1],observed[i]
    weight = (pts-left['pts'])/(right['pts']-left['pts'])
    return (1-weight)*np.array(left['boxes'][0][:4])+weight*np.array(right['boxes'][0][:4])


def measure(g,geo,target):
    heads = g.logical_outputs()
    global_classes = []
    target_classes = []
    x1,y1,x2,y2 = target
    # Include one grid step around the inferred target center at each level.
    cx = (x1+x2)/2*geo['scale_x']+geo['left']
    cy = (y1+y2)/2*geo['scale_y']+geo['top']
    for level in dut.LEVELS:
        scores = heads[f'cls_p{level}'][0,0]
        stride = 1<<level
        x,y = round(cx/stride-.5),round(cy/stride-.5)
        neighborhood = scores[max(0,y-1):y+2,max(0,x-1):x+2]
        global_classes.append(float(scores.max()))
        target_classes.append(float(neighborhood.max()))
    old = g.score
    try:
        g.score = .01
        boxes = g.decode(geo)
    finally:
        g.score = old
    matches=[]
    for a,b,c,d,score in boxes:
        union = (c-a)*(d-b)+(x2-x1)*(y2-y1)
        overlap = max(0,min(c,x2)-max(a,x1))*max(0,min(d,y2)-max(b,y1))
        iou = overlap/(union-overlap)
        if iou>=.25:
            matches.append(dict(box=[a,b,c,d],score=score,iou=float(iou)))
    return dict(global_cls=global_classes,target_cls=target_classes,
                nearby=max(matches,key=lambda candidate:candidate['score'],default=None),
                boxes_over_0_10=sum(b[-1]>.10 for b in boxes),
                boxes_over_0_15=sum(b[-1]>.15 for b in boxes),
                boxes_over_0_20=sum(b[-1]>.20 for b in boxes))


def diagnose(g,rgb,stamps,pulled,ready,prep,ort,fingerprints):
    row = finish(g,rgb,stamps,pulled,ready,prep,ort,fingerprints)
    if row['pts'] not in by_pts:
        return row
    geo,_,_,front,_,_ = prep.result()
    target=expected_box(row['pts'])
    affine,plane,*_ = ready.result()
    real=measure(g,geo,target)
    g.prepare_residual(zeros)
    g.execute(front,encoding=g.encode())
    rgb_only=measure(g,geo,target)
    row['probe']=dict(real=real,rgb_only=rgb_only,expected_xyxy=target.tolist(),affine=affine.tolist(),
                      residual_nonzero_fraction=float(np.count_nonzero(plane)/plane.size),
                      residual_mean=float(plane.mean()))
    return row


with patch.object(dut,'finish_detection',diagnose):
    dut.run(Namespace(video=video,out=output,frames=count,phase='fixed',
                      mask=2,split=True,samples=2,score=.25,verify=False,fingerprints=False,
                      feature_audit=False,optimize=['rgb','output','dfl'],cross=True,depth=2,
                      partition=dut.HERE/'partition_p3_p45',early_encode=True,warm_workers=True))
