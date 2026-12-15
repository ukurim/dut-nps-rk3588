import os
"""Expose the native BoT-SORT association source row in the experiment."""
from pathlib import Path

project=Path(os.environ['RK3588_SDK_PROJECT'])
here=Path(__file__).resolve().parent


def edit(code,old,new):
    if code.count(old)!=1:
        raise ValueError(f'Expected exactly one source occurrence: {old}')
    return code.replace(old,new)


types=(project/'include/aerial/types.hpp').read_text()
types=edit(types,'    double seconds_since_update = 0;','    double seconds_since_update = 0;\n    int source_row = -1;')
(here/'aerial/types.hpp').write_text(types)
source=(project/'src/bot_sort.cpp').read_text()
source=edit(source,'    double last_detection_time = 0;','    double last_detection_time = 0;\n    int source_row = -1;')
source=edit(source,'            track.detection_updated = false;','            track.detection_updated = false;\n            track.source_row = -1;')
for track,det in [('pool[match.first]','high[match.second]'),
                  ('remaining_tracked[match.first]','low[match.second]'),
                  ('unconfirmed[match.first]','remaining_high[match.second]')]:
    line=f'correct(*{track}, *{det}, timestamp);'
    # Add braces to the matching loop when a second statement is introduced.
    start=source.index(line)
    loop=source.rfind('for (const auto& match : ',0,start)
    stop=source.index(')',loop)+1
    header=source[loop:stop]
    body=f'''{header} {{
            {line}
            {track}->source_row = int({det}-detections.data());
        }}'''
    source=edit(source,source[loop:start+len(line)],body)
source=edit(source,'            initiate(track, detection);',
            '            initiate(track, detection);\n            track.source_row = int(&detection-detections.data());')
# Expose the source row of a tentative (new) match without changing its internal confirmation state.
source=edit(source,'            if (!track.confirmed) continue;',
            '            if (!track.confirmed && !track.detection_updated) continue;')
source=edit(source,'                              track.detection_updated, since_update});',
            '                              track.detection_updated, since_update, track.source_row});')
(here/'track_rows.cpp').write_text(source)
