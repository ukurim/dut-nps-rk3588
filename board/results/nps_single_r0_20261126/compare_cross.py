"""Compare serial/cross schedules on the same source including frame admission and fixed outputs."""
import argparse
import json
from pathlib import Path

def read_windows(root):
    rows=[]
    for p in sorted(root.glob('*.json')):
        if p.name=='video_results.json':continue
        obj=json.loads(p.read_bytes())
        if 'frames' in obj and 'source_times' in obj:rows.append((p,obj))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('serial',type=Path);p.add_argument('cross',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    serial=read_windows(args.serial);cross=read_windows(args.cross)
    records=[]
    for bfile,b in cross:
        for afile,a in serial:
            if (a['phase']!=b['phase'] or a['mp4']!=b['mp4'] or a['stats']['source_frames']!=b['stats']['source_frames']
                    or afile.stem.split('_')[1]!=bfile.stem.split('_')[1]):
                continue
            if [r[0] for r in a['source_times']] != [r[0] for r in b['source_times']]:
                raise ValueError('Different source PTS')
            by_a={r['pts']:r for r in a['frames']};by_b={r['pts']:r for r in b['frames']}
            pair=sorted(by_a.keys() & by_b.keys())
            equal=sum(by_a[k]['detections']==by_b[k]['detections'] for k in pair)
            stage={}
            for k in ['mpp_to_coarse_ms','mpp_to_final_ms','pull_to_final_ms','rgb_front_ms','back_run_ms','queue_to_pull_ms','r0_queue_and_service_ms','residual_ms']:
                x=a['stats']['ms'][k];y=b['stats']['ms'][k]
                stage[k]={q:[x[q],y[q],y[q]-x[q]] for q in ('mean','p95')}
            records.append(dict(serial=str(afile),cross=str(bfile),phase=a['phase'],source=len(a['source_times']),
                                serial_published=len(by_a),cross_published=len(by_b),common_frames=len(pair),
                                exact_boxes_for_common_pts=equal,stage=stage,
                                cross_rear_queue=b['stats']['ms'].get('rear_queue_ms')))
            if a['phase']=='fixed' and (len(pair)!=len(a['source_times']) or equal!=len(pair)):
                print('fixed output difference',afile,bfile,equal,len(pair))
    if not records:raise ValueError('No comparable completed windows')
    args.output.write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
