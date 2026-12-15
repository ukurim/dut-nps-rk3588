import ctypes as C
import json
from pathlib import Path
from models import G0, TensorAttr, check

def query(g,idx,cmd):
    a=TensorAttr(index=idx)
    check(g.lib.rknn_query(g.ctx,cmd,C.byref(a),C.sizeof(a)),'tensor query')
    return a

def details(a):
    return dict(name=a.name.decode(),index=a.index,shape=list(a.dims[:a.n_dims]),fmt=a.fmt,type=a.type,
                scale=a.scale,zp=a.zp,qnt_type=a.qnt_type,size=a.size,size_with_stride=a.size_with_stride,
                w_stride=a.w_stride,h_stride=a.h_stride,n_elems=a.n_elems)
if __name__=='__main__':
    g=G0('sparse','dma')
    try:
        info={}
        for side,attrs,cmds in [('front',g.front.outputs,[2,9,11]),('back',g.back.inputs,[1,8,10])]:
            info[side]={name:{str(k):details(query(getattr(g,side),a.index,k)) for k in cmds} for name,a in attrs.items()}
        Path('attrs.json').write_text(json.dumps(info,indent=2)+'\n')
        for side,v in info.items():
            print(side,[(k,a['shape'],a['size_with_stride'],a['fmt'],a['scale'],a['zp']) for k,a in v['p2_feature'].items()])
    finally:g.close()
