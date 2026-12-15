"""Compare streamed native bridges against conventional RKNN I/O on identical inputs."""
import argparse
import ctypes as C
from contextlib import closing, ExitStack
import json
import sys

import cv2
import numpy as np

from g0_pair import open_graph, dims, HERE, MODELS, Part
from models import Input, Output, check, cpu_session
sys.path.append(str(MODELS.parent))
from motion import Motion, rgb_canvas, residual_canvas

def ordinary(part,feeds,want_float,fp16_inputs=False):
    descriptors=(Input*len(part.inputs))()
    owners=[]
    for a in part.inputs:
        x=np.ascontiguousarray(feeds[a.name.decode()],dtype=np.float16 if fp16_inputs else np.float32)
        owners.append(x)
        descriptors[a.index]=Input(index=a.index,buf=x.ctypes.data,size=x.nbytes,pass_through=0,type=int(fp16_inputs),fmt=0)
    check(part.lib.rknn_inputs_set(part.ctx,len(descriptors),descriptors),'reference inputs')
    out=(Output*len(part.outputs))()
    heads={}
    for a in part.outputs:
        dtype=np.float32 if want_float else (np.int8 if a.type==2 else np.float16)
        y=np.empty(dims(a),dtype)
        heads[a.name.decode()]=y
        out[a.index]=Output(index=a.index,buf=y.ctypes.data,size=y.nbytes,want_float=int(want_float),is_prealloc=1)
    check(part.lib.rknn_run(part.ctx,None),'reference run')
    check(part.lib.rknn_outputs_get(part.ctx,len(out),out,None),'reference outputs')
    check(part.lib.rknn_outputs_release(part.ctx,len(out),out),'reference output release')
    return heads

def main():
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--arms',nargs='+',default=['lateboth','lateboth_int8'])
    args=cli.parse_args()
    cv2.setNumThreads(4)
    rows=[]
    for arm in args.arms:
        with ExitStack() as stack:
            g=open_graph(stack,arm)
            front=stack.enter_context(closing(Part(MODELS/'g0_front_int8.rknn')))
            precision='fp16' if arm in ('lateboth','lateboth_sdk') else 'int8'
            back=stack.enter_context(closing(Part(MODELS/f'g0_back_{precision}.rknn')))
            reference_decoder=cpu_session(MODELS/'g0_decoder.onnx',2)
            motion=Motion('lk')
            for file in sorted((MODELS.parent/'example').glob('*.jpg')):
                img=cv2.imread(str(file))
                img_rgb=np.ascontiguousarray(img[:,:,::-1])
                canvas,geo=rgb_canvas(img)
                plane_f=residual_canvas(motion.step(img),geo)
                plane=np.rint(plane_f*255).astype(np.uint8)
                real=ordinary(front,{'image':canvas},True)
                ref=ordinary(back,dict(real,residual=plane_f[None,None]),False)
                got=g.suffix(g.prefix(img_rgb),plane)
                err={k:int(np.count_nonzero(x!=got[k])) for k,x in ref.items()}
                row=dict(file=file.name,arm=arm,different_elements=err)
                if arm in ('lateboth','lateboth_sdk'):
                    ort=reference_decoder.run(None,{k:x.astype(np.float32) for k,x in got.items()})[0][0]
                    native=g.decoder.run(None,got)[0][0]
                    keep=ort[4]>.005
                    row['decoder_gate_differences']=int(np.count_nonzero((native[4]>.005)!=keep))
                    row['decoder_max_box_abs']=float(np.max(np.abs(native[:4,keep]-ort[:4,keep]),initial=0))
                    row['decoder_max_score_abs']=float(np.max(np.abs(native[4,keep]-ort[4,keep]),initial=0))
                    row['decoder_retained_cells']=int(np.count_nonzero(keep))
                rows.append(row)
                print(json.dumps(row),flush=True)
    (HERE/'g0_validation.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert all(not any(r['different_elements'].values()) for r in rows)
    assert all(r.get('decoder_gate_differences',0)==0 and r.get('decoder_max_box_abs',0)<.002 and
               r.get('decoder_max_score_abs',0)<.00001 for r in rows)

if __name__=='__main__':
    main()
