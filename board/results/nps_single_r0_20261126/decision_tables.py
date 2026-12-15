"""Pool the three supplied MOVs separately from the public three-object supplement."""
import json
from collections import defaultdict
from pathlib import Path
from summarize_runs import dist, pooled

root=Path(__file__).resolve().parent
windows=defaultdict(list)
paired=defaultdict(dict)
for path in sorted((root/'runs').glob('*/*_1_*.json')):
    phase,round_n,clip,arm=path.parent.name.split('_')
    result=json.loads(path.read_text())
    if result['phase']!=phase or Path(result['mp4']).stem!='Clip_'+clip:
        raise ValueError(path)
    rows=result['frames']
    for selection in ([clip,'supplied'] if clip in ('1','4','15') else [clip]):
        windows[(phase,selection,arm)].append((path,result))
    if phase=='live' and clip!='34':
        paired[(round_n,clip)][arm]={r['frame']:r for r in rows}
summary={}
for (phase,selection,arm),items in windows.items():
    stats=pooled(items)
    if phase=='fixed':
        assert stats['published']==stats['source_frames']
    freqs={f for _,d in items for f in d['stats']['frequency_hz']}
    stats['window_start_end_npu_hz']=sorted(freqs)
    summary.setdefault(phase,{}).setdefault(selection,{})[arm]=stats
arms=set.intersection(*(set(w) for w in paired.values()))
cross_samples=defaultdict(list)
cross_refined=defaultdict(list)
for context,runs in paired.items():
    for frame in set.intersection(*(set(runs[a]) for a in arms)):
        current={a:runs[a][frame] for a in arms}
        for arm,row in current.items():
            cross_samples[arm].append(row['mpp_to_coarse_ms'])
        if all(row['r0_boxes'] for row in current.values()):
            for arm,row in current.items():
                cross_refined[arm].append(row['mpp_to_final_ms'])
summary['matched_live_pts_supplied']={a:{'coarse_ms':dist(cross_samples[a]),'actual_refined_ms':dist(cross_refined[a])} for a in sorted(arms)}
out=root/'decision.json'
out.write_text(json.dumps(summary,indent=2)+'\n')
