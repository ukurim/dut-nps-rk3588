"""Evaluate the same 360 labeled source frames for archived and current NPS configurations."""
import json
from pathlib import Path
from quality import labels,score

HERE=Path(__file__).resolve().parent
root=HERE.parent
bundle=root.parents[2]/'RK3588_NPS_PhaseP2_64_AdaptedR0_20261126'
patterns={
    'phase_original':'raw/fixed_{clip}_coverage_phase',
    'late_both':'raw/fixed_{clip}_coverage_late',
    'external_gate':'gate_ab/raw/fixed_{clip}_external',
    'pyramid_shared':'pyramid_ab/fixed/1_{clip}_alias',
    'scharr_serial':'pyramid_ab/level0_fixed/1_{clip}_serial',
    'flow_original':'flow_ab/fixed/1_{clip}_original',
    'flow_skip_photo_guarded':'flow_ab/fixed/1_{clip}_guarded',
    'flow_spatial_order':'flow_ab/tile_fixed/1_{clip}_tile',
}
def main():
    gt=labels()
    reference={}
    arms={}
    for arm,pattern in patterns.items():
        docs=[]
        diff=0
        for clip in (1,4,15):
            file=root/pattern.format(clip=clip)/'fixed_1_1_2.json'
            data=json.loads(file.read_text())
            assert data['stats']['frame_ids']==list(range(1,121))
            assert data['nps_score']==0.23267723619937897
            if arm=='phase_original':
                reference[clip]=data
            expected=reference[clip]
            assert expected['source_reference_pts_ns']==data['source_reference_pts_ns']
            for a,b in zip(data['frames'],expected['frames']):
                assert (a['pts'],a['frame'])==(b['pts'],b['frame'])
                diff+=int(a['detections']!=b['detections'])
            docs.append((1,clip,data))
        arms[arm]=dict(different_final_frames_from_phase=diff,**score(docs,gt))
        if arm not in ('late_both','phase_original'):
            assert diff==0, (arm,diff)
    metrics=json.loads((bundle/'validation_metrics.json').read_text())
    sim=metrics['simulator_lk128']
    host={k:100*m['mAP50-95'] for k,m in [
        ('original_p2_teacher_mixed',metrics['matched_teacher_mixed_lk128']['refined']),
        ('phasep2_mixed',sim['mixed']['refined']),('phasep2_full_int8_g0',sim['int8']['refined'])]}
    out=dict(fixed_board=arms,host_LK128_refined_mAP50_95=host,publication_threshold=0.23267723619937897,
             board_ap_method='Single-class 101-point interpolated AP using only published final rows; tie-break by source and row. Fixed positive GT only. All source frames included.')
    (HERE/'precision_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(host)
    print({k:(d['different_final_frames_from_phase'],round(d['mAP50_95_at_publish_threshold'],2)) for k,d in arms.items()})
if __name__=='__main__':main()
