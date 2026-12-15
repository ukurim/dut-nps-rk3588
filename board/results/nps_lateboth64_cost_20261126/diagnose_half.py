"""Locate any half-precision projection difference at graph input boundaries."""
from contextlib import closing, ExitStack
import ctypes as C
import json
import cv2
import numpy as np
from verify_g0 import ordinary, Part, MODELS, open_graph, HERE, Motion, rgb_canvas, residual_canvas
from raw import array

def differences(a,b):
    eq=dict(elements=a.size,diff=int(np.count_nonzero(a!=b)),maxdiff=float(np.max(np.abs(a.astype(np.float32)-b.astype(np.float32)))))
    if a.dtype==np.float16 and b.dtype==np.float16:
        eq['example']=[[float(a.flat[i]),float(b.flat[i])] for i in np.flatnonzero(a.ravel()!=b.ravel())[:4]]
    return eq

def copy_out(x):
    return {k:y.copy() for k,y in x.items()}

def trunc16(x):
    y=x.astype(np.float16)
    single=y.astype(np.float32)
    return np.where(np.abs(single)>np.abs(x),np.nextafter(y,np.float16(0)),y).astype(np.float16)

if __name__=='__main__':
    results={}
    with ExitStack() as stack:
        g=open_graph(stack,'lateboth')
        front=stack.enter_context(closing(Part(MODELS/'g0_front_int8.rknn')))
        back=stack.enter_context(closing(Part(MODELS/'g0_back_fp16.rknn')))
        motion=Motion('lk')
        for file in sorted((MODELS.parent/'example').glob('*.jpg')):
            img=cv2.imread(str(file));rgb=np.ascontiguousarray(img[:,:,::-1])
            x,geo=rgb_canvas(img);r=residual_canvas(motion.step(img),geo)
            plane=np.rint(r*255).astype(np.uint8)
            f32=ordinary(front,{'image':x},True)
            q8=ordinary(front,{'image':x},False)
            feed=dict(f32,residual=r[None,None])
            reference=ordinary(back,feed,False)
            again=ordinary(back,feed,False)
            own=copy_out(g.suffix(g.prefix(rgb),plane))
            f={};p={}
            for level,(src,dst,c,cells,zp,scale) in zip((2,3,4),g.features):
                name=f'p{level}_feature';n=(c+15)//16
                src_linear=array(src)[:n*cells*16].reshape(n,cells,16).transpose(0,2,1).reshape(-1,cells)[:c].reshape(q8[name].shape)
                dst_linear=array(dst)[:c*cells*2].view(np.float16).reshape(c//8,cells,8).transpose(0,2,1).reshape(q8[name].shape)
                logical=(q8[name].astype(np.float32)-zp)*scale
                f[name]={'different_rounded_by_channel':[int(v) for v in np.count_nonzero(f32[name].astype(np.float16)!=dst_linear,axis=(0,2,3))], 'front_raw_mismatch':differences(src_linear,q8[name]),
                         'front_float_get_vs_dequant':differences(f32[name],logical),
                         'rounded_front_vs_our_native_input':differences(f32[name].astype(np.float16),dst_linear)}
                p[name]=np.copy(dst_linear)
            p['residual']=array(g.res_mem)[:640*640*2].view(np.float16).reshape(1,1,640,640).copy()
            f['residual']=differences(feed['residual'].astype(np.float16),p['residual'])
            samples={'std_f32_repeat':again,'native':own,'std_precast_half_as_fp32':ordinary(back,{k:v.astype(np.float32) for k,v in p.items()},False),
                     'std_explicit_fp16':ordinary(back,p,False,fp16_inputs=True), 'std_round_reference':ordinary(back,{k:v.astype(np.float16) for k,v in feed.items()},False,fp16_inputs=True),
                     'std_explicit_fp16_trunc':ordinary(back,{k:trunc16(v) for k,v in feed.items()},False,fp16_inputs=True),
                     'std_trunc_as_fp32':ordinary(back,{k:trunc16(v).astype(np.float32) for k,v in feed.items()},False)}
            res={}
            for tag,heads in samples.items():res[tag]={k:differences(heads[k],v) for k,v in reference.items()}
            res['native_vs_fp16']={k:differences(own[k],v) for k,v in samples['std_explicit_fp16'].items()}
            print(file.name,{t:sum(a['diff'] for a in h.values()) for t,h in res.items()},flush=True)
            print({k:t for k,t in f.items()},flush=True)
            results[file.name]={'heads':res,'features':f}
    (HERE/'half_diagnosis.json').write_text(json.dumps(results,indent=2)+'\n')
