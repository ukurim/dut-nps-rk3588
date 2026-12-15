import csv
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
def dist(values):
    a=np.asarray(values,dtype=float)
    if not len(a):
        return None
    return dict(n=len(a),mean_ms=round(float(a.mean()),3),p95_ms=round(float(np.percentile(a,95)),3))

def overlap(a,b):
    return min(a[1],b[1])>max(a[0],b[0])

def aggregate(files):
    frames=[]
    source=0
    paired=both_started=both_npu=next_front=next_before_ready=0
    clock=set()
    per_seq={}
    for path in files:
        data=json.loads(path.read_text())
        assert data['independent_tracking'] and data['early_residual']
        rows=data['frames']
        with path.with_suffix('.mot').open() as stream:
            identities=[(int(x[0]),int(x[1])) for x in csv.reader(stream)]
        assert len(set(identities))==len(identities)==sum(r['tracks'] for r in rows)
        assert len(rows)==len({r['frame'] for r in rows})
        first=next((r['frame'] for r in rows if r['eligible']),None)
        for row in rows:
            due=row['eligible'] and (data['mode']=='full' or row['frame']==first or row['frame']%2==1)
            assert bool(row['refined'])==bool(due)
        assert all(r['ingress']<=r['decoded']<=r['pulled']<=r['coarse']<=r['associated']<=r['end'] for r in rows)
        assert all(a['frame']<b['frame'] and a['end']<=b['end'] for a,b in zip(rows,rows[1:]))
        for a,b in zip(rows,rows[1:]):
            if a['refined']:
                paired+=1
                next_before_ready+=int(b['prefix_start']<a['end'])
                next_front+=int(overlap((b['prefix_start'],b['prefix_end']),(a['submitted'],a['end'])))
        for row in rows:
            chunks=row['chunks']
            assert sum(c['valid'] for c in chunks)==row['refined']
            assert row['refined']==0 or row['refined']==row['eligible']
            assert [c['mask'] for c in chunks]==[2 if i%2==0 else 4 for i in range(len(chunks))]
            if len(chunks)>1:
                both_started+=1
                both_npu+=int(any(overlap(l['npu'],r['npu']) for l in chunks[::2] for r in chunks[1::2]))
        frames+=rows
        source+=data['source_frames']
        clock.update(data['freq_hz'])
        per_seq.setdefault(path.name[:2],[]).extend(rows)
    executed=[r for r in frames if r['refined']]
    tracks=[r for r in frames if r['tracks']]
    def times(rows,a,b):
        return dist([(r[b]-r[a])/1e6 for r in rows])
    return dict(source=source,processed=len(frames),drop=source-len(frames),has_tracks=len(tracks),
        refreshed=len(executed),refined_boxes=sum(r['refined'] for r in frames),
        carried_boxes=sum(r['carried'] for r in frames),clock_hz=sorted(clock),
        mpp_to_coarse=times(frames,'ingress','coarse'),mpp_to_publish=times(frames,'ingress','end'),
        mpp_to_track_publish=times(tracks,'ingress','end'),mpp_to_refined=times(executed,'ingress','end'),
        r0_submit_to_ready=times(executed,'submitted','end'),
        two_core_frames=both_started,overlapping_r0_npu_calls=both_npu,
        next_admitted_after_refresh=paired,next_prefix_begins_before_publication=next_before_ready,
        next_prefix_overlaps_r0=next_front,stages={
            k:times(frames,a,b) for k,a,b in [
              ('mpp','ingress','decoded'),('pull_wait','decoded','pulled'),('original_rgb','pulled','ready'),
              ('prefix_with_input_output','prefix_start','prefix_end'),('lk_residual','lk_start','lk_end'),
              ('after_prefix_wait','prefix_end','joined'),('motion_after_residual','lk_end','motion_worker_done'),('bridge_suffix_with_io','joined','suffix_end'),
              ('decode_nms','suffix_end','coarse'),('association_including_backend_queue','coarse','associated'),
              ('post_assoc_to_publish','associated','end')]},
        per_sequence={k:dict(processed=len(rows),refined_boxes=sum(r['refined'] for r in rows),
              publish=times(rows,'ingress','end'),coarse=times(rows,'ingress','coarse'),
              submit_to_ready=times([r for r in rows if r['refined']],'submitted','end'))
              for k,rows in per_seq.items()})

def main():
    results={}
    for decoder,runs in [('onnx',('measure_onnx_ab','measure_onnx_ba')),('sparse',('measure_sparse_ab','measure_sparse_ba'))]:
        for mode in ('full','odd'):
            files=[here/run/f'{seq}_{mode}.json' for run in runs for seq in ('39','07','87')]
            results[decoder+'_'+mode]=aggregate(files)
    checked=[r for file in (here/'measure_validation').glob('*_full.json') for r in json.loads(file.read_text())['frames']]
    assert len(checked)==90
    errors=np.max([r['decoder_validation'] for r in checked],axis=0)
    summary=dict(weights=str(here.parents[2]/'RK3588_640_G0_INT8_R0_weights_20261125'),
        publication='current-frame R0 on refresh, same-ID transport or coarse on skipped refresh; no F2',
        validation=dict(frames=len(checked),nms_boxes=sum(r['detections'] for r in checked),
                        decoder_max_xyxy_error_px=float(max(errors[:4])),decoder_max_score_error=float(errors[4]),
                        r0=json.loads((here/'measure_validation/verification.json').read_text())),
        results=results)
    (here/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['validation'])
    for k,x in results.items():
        print(k, x['processed'],x['refreshed'], 'coarse',x['mpp_to_coarse'], 'published',x['mpp_to_publish'],
              'refined',x['mpp_to_refined'],'service R0',x['r0_submit_to_ready'],'decode',x['stages']['decode_nms'],
              'overlap',x['overlapping_r0_npu_calls'],x['two_core_frames'],x['next_prefix_overlaps_r0'],x['next_admitted_after_refresh'])

if __name__=='__main__':
    main()
