from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack,closing
import json
import cv2
import numpy as np
from nps_video import setup_motion
from nps_sample import R0,FullMotion,do_frame,geo_for,SCORE
from phase_graph import open_graph,BUNDLE,MODELS,HERE,Part
from verify_g0 import ordinary,Motion,rgb_canvas,residual_canvas
from models import cpu_session

def main():
    setup_motion('h264')
    expected=json.loads((BUNDLE/'example_reference.json').read_text())
    with ExitStack() as stack:
        graph=open_graph(stack,3,3)
        front=stack.enter_context(closing(Part(MODELS/'g0_front_int8.rknn')))
        back=stack.enter_context(closing(Part(MODELS/'g0_back_fp16.rknn')))
        decoder=cpu_session(MODELS/'g0_decoder.onnx',1)
        original_motion=Motion('lk')
        prod=stack.enter_context(closing(FullMotion(True,True)))
        r0=R0(stack,MODELS)
        pool=stack.enter_context(ThreadPoolExecutor(1))
        checks=[];outputs=[]
        for name in expected['input_files']:
            bgr=cv2.imread(str(BUNDLE/'example'/name)); rgb=np.ascontiguousarray(bgr[:,:,::-1])
            canvas,geo=rgb_canvas(bgr);plane=residual_canvas(original_motion.step(bgr),geo)
            reference_front=ordinary(front,{'image':canvas},True)
            reference_codes=ordinary(front,{'image':canvas},False)
            reference_back=ordinary(back,{'p2_feature':reference_front['p2_feature'],'residual':plane[None,None]},False)
            heads=graph.suffix(graph.prefix(rgb),np.rint(plane*255).astype(np.uint8))
            codes={n:int(np.count_nonzero(v!=(reference_back[n] if n in reference_back else reference_codes[n]))) for n,v in heads.items()}
            ort=decoder.run(None,{n:(reference_back[n].astype(np.float32) if n in reference_back else reference_front[n]) for n in heads})[0][0]
            calc=graph.decoder.run(None,heads)[0][0]
            keep=ort[4]>SCORE
            chk=dict(source=name,head_mismatches=codes,threshold_differences=int(np.count_nonzero(keep!=(calc[4]>SCORE))),
                     score_max=float(np.max(np.abs(ort[4,keep]-calc[4,keep]),initial=0)),bbox_max=float(np.max(np.abs(ort[:4,keep]-calc[:4,keep]),initial=0)))
            print(chk,flush=True);checks.append(chk)
            pub,_,_=do_frame(graph,prod,pool,r0,rgb,geo_for(rgb),SCORE)
            outputs.append(dict(source=name,detections=pub))
        (HERE/'native_example.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in outputs))
        (HERE/'head_parity.json').write_text(json.dumps(checks,indent=2)+'\n')
        assert all(not any(r['head_mismatches'].values()) and r['threshold_differences']==0 and r['score_max']<1e-5 and r['bbox_max']<.002 for r in checks)
if __name__=='__main__':main()
