"""Force discontinuities between real frames to exercise the full-resolution fallback separately."""
import json
import os
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path
import subprocess
import sys

import numpy as np
from replay_flow import HERE,MeasuredFlow
from nps_video import setup_motion

def image(clip,frame):
    video=HERE.parents[1]/'nps_single_r0_20261126/mpp_main_h264/media'/f'Clip_{clip}.mp4'
    data=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(video),'-vf',f'select=eq(n\\,{frame-1})',
                                  '-vframes','1','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'])
    return np.frombuffer(data,np.uint8).reshape(1080,1920,3)

def once(arm):
    setup_motion('h264')
    os.environ.update(NPS_FLOW_METRICS='1',NPS_FLOW_FIXED='1')
    if arm=='guarded':
        os.environ.update(NPS_FLOW_NO_ERROR='1',NPS_FLOW_COMPARE='1')
    order=[(1,1),(4,61),(1,80),(4,119),(1,100),(4,1)]
    with closing(MeasuredFlow(True,True)) as motion:
        result=[]
        for clip,frame in order:
            early=Future()
            traces=[]
            motion.step(image(clip,frame),early,traces)
            result.append(dict(clip=clip,frame=frame,**traces[0].flow))
    return result

if __name__=='__main__':
    if len(sys.argv)==2:
        print(json.dumps(once(sys.argv[1])))
    else:
        arms={k:json.loads(subprocess.check_output([sys.executable,__file__,k],text=True)) for k in ('original','guarded')}
        assert len(arms['original'])==len(arms['guarded'])
        for l,r in zip(*arms.values()):
            assert all(l[k]==r[k] for k in ('clip','frame','affine_hex','residual_sha256'))
            for branch in ('rescue','main'):
                assert all(l[branch][k]==r[branch][k] for k in ('calls','points','valid'))
                assert r[branch]['points']==r[branch]['checked']
        assert sum(v['rescue']['checked'] for v in arms['guarded'])>0
        (HERE/'rescue_checks.json').write_text(json.dumps(arms,indent=2)+'\n')
        print('Full-resolution points verified',sum(v['rescue']['checked'] for v in arms['guarded']))
