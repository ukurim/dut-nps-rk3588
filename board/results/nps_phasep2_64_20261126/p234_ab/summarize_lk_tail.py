"""Summarize existing native LK stage timestamps from diagnostic replay."""
import json
from pathlib import Path

from summarize import CLIPS, stats

HERE=Path(__file__).resolve().parent
KEYS=('gray_to_pyramid_ms','pyramid_to_flow_ms','flow_to_selection_ms','selection_to_affine_ms',
      'affine_to_residual_ms','gray_to_affine_ms','tracked','inliers','wait_residual_ms','mpp_to_coarse_ms')

def load():
    rows=[]
    for rd in (1,2):
        for clip in CLIPS:
            p=HERE/'lk_tail'/f'{rd}_{clip}'/'live_1_1_2.json'
            d=json.loads(p.read_text())
            assert d['model']=='nps_p234_schedule_p34_on_r0' and d['phase']=='live'
            assert d['stats']['source_frames']==120 and d['stats']['frequency_hz']==[10**9,10**9]
            assert (d['front_mask'],d['back_mask'],d['r0_mask'],d['cross_inflight'])==(1,2,4,2)
            for row in d['frames']:
                t=row['motion_native_times']
                gray=row['gray_ready']
                pyr,flow,sel,affine=(t[k] for k in ('pyramid_end','flow_end','selection_end','affine_ready'))
                residual=t['residual_done']
                assert gray<=pyr<=flow<=sel<=affine<=residual<=row['lk_end']
                record=dict(round=rd,clip=clip,frame=row['frame'],gray_to_pyramid_ms=(pyr-gray)/1e6,
                    pyramid_to_flow_ms=(flow-pyr)/1e6,flow_to_selection_ms=(sel-flow)/1e6,
                    selection_to_affine_ms=(affine-sel)/1e6,affine_to_residual_ms=(residual-affine)/1e6,
                    gray_to_affine_ms=(affine-gray)/1e6,tracked=t['tracked_points'],inliers=t['inliers'],
                    wait_residual_ms=row['wait_residual_ms'],mpp_to_coarse_ms=row['mpp_to_coarse_ms'])
                rows.append(record)
    return rows

if __name__=='__main__':
    rows=load()
    by_lk=sorted(rows,key=lambda r:-r['gray_to_affine_ms'])
    by_wall=sorted(rows,key=lambda r:-r['mpp_to_coarse_ms'])
    summary=dict(n=len(rows),inspected_stages={field:stats(r[field] for r in rows) for field in KEYS},
        worst_lk=by_lk[:12],worst_coarse=by_wall[:12])
    (HERE/'lk_tail_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for r in by_lk[:6]:
        print({k:round(v,2) for k,v in r.items()})
