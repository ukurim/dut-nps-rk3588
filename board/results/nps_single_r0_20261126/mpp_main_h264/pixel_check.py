"""Check the actual RGB frames returned by the two production MPP/RGA capture libraries."""
import ctypes as C
import json
import os
from contextlib import ExitStack
from pathlib import Path
import subprocess

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
NPS=HERE.parent
MAIN=NPS.parent/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so'
COUNT=120

class Capture:
    def __init__(self,path,lib):
        self.lib=C.CDLL(str(lib))
        self.lib.mot_error.restype=C.c_char_p
        self.ctx=C.c_void_p()
        self.lib.mot_open.argtypes=[C.POINTER(C.c_void_p),C.c_char_p]
        self.lib.mot_close.argtypes=[C.c_void_p]
        self.lib.mot_start_window.argtypes=[C.c_void_p,C.c_char_p,C.c_int,C.c_int]
        self.lib.mot_next_at.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_int),C.POINTER(C.c_longlong),C.POINTER(C.POINTER(C.c_uint8))]
        self.check(self.lib.mot_open(C.byref(self.ctx),None))
        try:
            self.check(self.lib.mot_start_window(self.ctx,os.fsencode(path),COUNT,0))
        except BaseException:
            self.close()
            raise

    def check(self,rc):
        if rc:
            raise RuntimeError(self.lib.mot_error().decode())

    def close(self):
        self.lib.mot_close(self.ctx)

    def frame(self):
        dims=(C.c_int*2)()
        ts=(C.c_longlong*4)()
        ptr=C.POINTER(C.c_uint8)()
        self.check(self.lib.mot_next_at(self.ctx,0,dims,ts,C.byref(ptr)))
        return ts[0],np.ctypeslib.as_array(ptr,shape=(*dims,3))

def gray_thumbnail(rgb,width,height):
    return cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(width,height),interpolation=cv2.INTER_AREA).astype('float32')

def align(current,reference):
    best=[]
    for i,thumb in enumerate(current):
        # Normalise the DC level so a colour-range difference does not obscure a one-frame shift.
        indices=range(max(0,i-1),min(len(reference),i+2))
        scores=[(float(np.abs((reference[j]-reference[j].mean())-(thumb-thumb.mean())).mean()),j-i) for j in indices]
        best.append(min(scores,key=lambda x:(x[0],abs(x[1])))[1])
    return best

def main():
    cv2.setNumThreads(2)
    all_clips={}
    for data in json.loads((HERE/'media.json').read_text()):
        source=Path(data['source']); codec_copy=Path(data['replay'])
        w,h=data['source_stream']['width'],data['source_stream']['height']
        small_w=240
        small_h=round(h*small_w/w)
        raw=subprocess.check_output(['ffmpeg','-v','error','-threads','2','-i',str(source),'-frames:v',str(COUNT),
            '-vf',f'scale={small_w}:{small_h}:flags=area','-filter_threads','1','-pix_fmt','gray','-f','rawvideo','pipe:1'])
        reference=np.frombuffer(raw,np.uint8).reshape(COUNT,small_h,small_w).astype('float32')
        old=[];new=[];results=[]
        with ExitStack() as stack:
            a=Capture(source,NPS/'capture_mpeg4.so');stack.callback(a.close)
            b=Capture(codec_copy,MAIN);stack.callback(b.close)
            for i in range(COUNT):
                at,ar=a.frame();bt,br=b.frame()
                if ar.shape!=br.shape or abs(at-bt)>2000:
                    raise ValueError(f'frame {i+1} shape/PTS mismatch {at} / {bt}')
                old.append(gray_thumbnail(ar,small_w,small_h));new.append(gray_thumbnail(br,small_w,small_h))
                results.append(dict(frame=i+1,pts=at,pts_delta_ns=bt-at,
                                    rgb_mae=cv2.norm(ar,br,cv2.NORM_L1)/ar.size,
                                    rgb_mse=cv2.norm(ar,br,cv2.NORM_L2SQR)/ar.size))
        offsets=dict(h264_against_mov_mpp=align(new,old),mov_against_source_software=align(old,reference),
                     h264_against_source_software=align(new,reference))
        all_clips[source.stem]=dict(frames=results,adjacent_frame_best_offset=offsets,
            zero_offset_frames={k:v.count(0) for k,v in offsets.items()},
            rgb_mae=float(np.mean([r['rgb_mae'] for r in results])),
            rgb_psnr_db=float(10*np.log10(255**2/np.mean([r['rgb_mse'] for r in results]))))
        print(source.stem,all_clips[source.stem]['zero_offset_frames'],all_clips[source.stem]['rgb_psnr_db'],flush=True)
    (HERE/'pixels.json').write_text(json.dumps(all_clips,indent=2)+'\n')

if __name__=='__main__':
    main()
