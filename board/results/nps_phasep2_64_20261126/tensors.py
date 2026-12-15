from contextlib import closing
import json
from pathlib import Path
from query import Part, query, details
HERE=Path(__file__).resolve().parent
models=HERE.parents[2]/'RK3588_NPS_PhaseP2_64_AdaptedR0_20261126/models'
out={}
for stem in ('g0_front_int8','g0_back_fp16'):
    with closing(Part(models/(stem+'.rknn'))) as g:
        table=out[stem]={}
        for mode,attrs,codes in [('in',g.inputs,(1,8)),('out',g.outputs,(2,9))]:
            for a in attrs:
                key=mode+' '+a.name.decode()
                table[key]=[details(query(g,a.index,code)) for code in codes]
                print(stem,key,[(x['shape'],x['fmt'],x['type'],x['size_with_stride'],round(x['scale'],5),x['zp']) for x in table[key]])
(HERE/'attrs.json').write_text(json.dumps(out,indent=2)+'\n')
