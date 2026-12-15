"""Combine the completed paired video and operator measurements for the comparison."""
import json
import sys
from pathlib import Path
from subprocess import run

HERE=Path(__file__).resolve().parent
variants=[('mixed_fast','lateboth'),('mixed_reference','lateboth'),('fast_int8','lateboth_int8'),('extra_int8','lateboth_int8')]
stages=['front','gray','lk_after_gray','motion_to_affine','residual','registration_diff_mask',
        'residual_blur','residual_resize_pad','motion_to_plane','front_wait','feature_conversion_and_sync',
        'bridge_total','back_rknn_run','bridge_and_back','decode_nms','pull_to_coarse','mpp_to_coarse']
def read(path):
    return json.loads(path.read_bytes())

def main():
    comparisons={}
    for folder,arm in variants:
        root=HERE/folder
        run([sys.executable,str(HERE/'analysis.py'),str(root)],check=True,stdout=-1)
        by=read(root/'analysis/windows.json')
        paired=read(root/'analysis/paired.json')['fixed/all/'+arm]['common']
        assert paired['count']==paired['affine_identical']==180
        for clip in ('39','87'):
            old=by['fixed/'+clip+'/current'];new=by['fixed/'+clip+'/'+arm]
            assert old['refined']==new['refined'] and old['processed']==new['processed']==90
        fixed={}
        for k in stages:
            a=paired['current_ms'][k];b=paired['candidate_ms'][k]
            if a and b:
                fixed[k]=dict(mean_current=a['mean'],mean_new=b['mean'],delta_mean=round(b['mean']-a['mean'],3),
                              p95_current=a['p95'],p95_new=b['p95'])
        live={}
        for clip in ('all','39','87'):
            live[clip]={}
            for label in ('current',arm):
                w=by['live/'+clip+'/'+label]
                live[clip][label]=dict(source_samples=w['input'],published=w['processed'],dropped=w['dropped'],
                                        mpp_to_coarse_ms=w['ms']['mpp_to_coarse'],
                                        pull_to_coarse_ms=w['ms']['pull_to_coarse'])
        comparisons[folder]=dict(paired=paired['count'],identical_affines=paired['affine_identical'],
                                 fast_path_frames=by['fixed/all/'+arm]['fast_full_residual_frames'],fixed=fixed,live=live)
    summary=dict(layer_probe=read(HERE/'layers/summary.json'),comparisons=comparisons)
    (HERE/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main()
