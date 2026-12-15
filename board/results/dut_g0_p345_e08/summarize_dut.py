"""Summarize repeated real-time runs and the fixed-frame export verification."""
import hashlib
import json
from pathlib import Path

from replay_dut import MODEL, ONNX, VIDEO, summarize


HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/(name+'.json')).read_text())


def compare(tag, names):
    windows = [load(name) for name in names]
    assert all(w['phase']=='live' and w['frequency_hz']==[10**9,10**9] for w in windows)
    rows = [frame for w in windows for frame in w['frames']]
    for frame in rows:
        frame['mpp_out_to_coarse_ms'] = (frame['coarse']-frame['decoded']) / 1e6
    isolated = [iteration for w in windows for iteration in w['isolated_iterations']]
    timings = {k: summarize([r[k] for r in rows]) for k in rows[0] if k.endswith('_ms')}
    fps = [(len(w['frames'])-1)*1e9/(w['frames'][-1]['coarse']-w['frames'][0]['coarse'])
           for w in windows]
    return dict(name=tag, files=names, mask=windows[0]['mask'],
                source_frames=sum(w['frames_in'] for w in windows), published=len(rows),
                elapsed_publish_fps=fps, frequency_hz=windows[0]['frequency_hz'],
                detections=sum(len(r['boxes']) for r in rows), replay_ms=timings,
                isolated_samples=len(isolated),
                isolated_ms={k:summarize([r[k] for r in isolated]) for k in isolated[0]})


def fixed_check():
    original, cut = [load(n)['frames'] for n in ('fixed_1', 'fixed_split')]
    assert len(original)==len(cut)==100
    assert [r['pts'] for r in original]==[r['pts'] for r in cut]
    return dict(frames=len(original), box_rows_exact=sum(a['boxes']==b['boxes'] for a,b in zip(original,cut)),
                motion_gate_exact=sum(a['active']==b['active'] for a,b in zip(original,cut)),
                max_classifier_probability_delta_fp32=max(d['max_abs'] for run in (original,cut)
                    for frame in run if 'onnx_delta' in frame for name,d in frame['onnx_delta'].items()
                    if name.startswith('cls_')))


if __name__=='__main__':
    runs = {
        'whole_one_vs_three_cores': [compare('whole_core0', ['live_1_1','live_2_1']),
                                     compare('whole_mask7', ['live_1_7','live_2_7'])],
        'whole_vs_split': [compare('whole_core0', ['cross_1_mono','cross_2_mono']),
                          compare('split_core0_core1', ['cross_1_split','cross_2_split'])],
    }
    paths = [MODEL, ONNX, VIDEO, HERE/'front.rknn', HERE/'rear.rknn']
    summary = dict(inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                   fixed=fixed_check(), **runs)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for pair in runs.values():
        print([(v['name'],v['published'],v['isolated_ms']['npu_ms']['mean'],
                v['replay_ms']['mpp_to_coarse_ms']['mean'],
                v['replay_ms']['mpp_to_coarse_ms']['p95']) for v in pair])
    print(summary['fixed'])
