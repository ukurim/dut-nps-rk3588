"""Render tracked boxes and recent observed centers at the original video PTS."""
from collections import deque
from pathlib import Path
from statistics import median
import json
import math
import subprocess
import sys


HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Tail,DejaVu Sans,18,&H559CFF63,&H559CFF63,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Box,DejaVu Sans,18,&H009CFF63,&H009CFF63,&H00101010,&H00000000,0,0,0,0,100,100,0,0,1,1,0,7,0,0,0,1
Style: ID,DejaVu Sans,18,&H00FFFFFF,&H00FFFFFF,&H00101010,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,1,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ass_time(cs):
    seconds, cs = divmod(cs,100)
    minutes, seconds = divmod(seconds,60)
    hours, minutes = divmod(minutes,60)
    return f'{hours}:{minutes:02}:{seconds:02}.{cs:02}'


def polygon(points):
    return 'm '+' l '.join([' '.join(map(str,points[0])),
                             ' '.join(f'{x} {y}' for x,y in points[1:])])


def rectangle(x1,y1,x2,y2):
    return polygon([(x1,y1),(x2,y1),(x2,y2),(x1,y2)])


def segment(a,b):
    dx,dy = b[0]-a[0],b[1]-a[1]
    length = math.hypot(dx,dy)
    if length==0:
        return ''
    nx,ny = -dy*1.5/length,dx*1.5/length
    return polygon([(round(p[0]+sign*nx),round(p[1]+sign*ny))
                    for p,sign in ((a,1),(b,1),(b,-1),(a,-1))])


def render(video, record, target):
    source = json.loads(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_entries',
        'packet=pts','-of','json',str(video)]))
    pts = sorted(int(p['pts']) for p in source['packets'])
    data = json.loads(record.read_bytes())
    rows = {row['frame']:row for row in data['frames']}
    assert len(pts)==len(data['source_times'])==860
    assert all(abs(row['pts']*90000/1e9-pts[i-1])<1 for i,row in rows.items())
    bounds = [0]+[round((a+b)*50/90000) for a,b in zip(pts,pts[1:])]
    period = median(b-a for a,b in zip(pts,pts[1:]))
    bounds.append(math.ceil((pts[-1]+period)*100/90000))
    assert all(a*900<=tick<b*900 for a,tick,b in zip(bounds,pts,bounds[1:]))

    history = {}
    lines = []
    for frame,(a,b) in enumerate(zip(bounds,bounds[1:]),1):
        t0,t1 = ass_time(a),ass_time(b)
        tracks = rows.get(frame,{}).get('tracks',[])
        for t in tracks:
            x,y,w,h = t['box_xywh']
            x1,y1,x2,y2 = map(round,(x,y,x+w,y+h))
            x1,x2 = max(0,x1),min(1280,x2)
            y1,y2 = max(0,y1),min(720,y2)
            w,h = x2-x1,y2-y1
            if min(w,h)<1:
                continue
            c = (round((x1+x2)/2),round((y1+y2)/2))
            points = history.setdefault(t['id'],deque(maxlen=12))
            if points and points[-1][0] != frame-1:
                points.clear()
            points.append((frame,c))
            centers = [p[1] for p in points]
            trail = ' '.join(segment(a,b) for a,b in zip(centers,centers[1:])).strip()
            if trail:
                lines.append(f'Dialogue: 0,{t0},{t1},Tail,,0,0,0,,{{\\an7\\pos(0,0)\\p1}}{trail}')
            width = max(1,min(2,w//2,h//2))
            path = ' '.join([rectangle(0,0,w,width),rectangle(0,h-width,w,h),
                             rectangle(0,width,width,h-width),rectangle(w-width,width,w,h-width)])
            lines.append(f'Dialogue: 1,{t0},{t1},Box,,0,0,0,,{{\\an7\\pos({x1},{y1})\\p1}}{path}')
            label_x = min(max(x1,2),1165)
            label_y = y1-3 if y1>=25 else min(y2+22,718)
            lines.append(f'Dialogue: 2,{t0},{t1},ID,,0,0,0,,{{\\an1\\pos({label_x},{label_y})}}ID {t["id"]}   {t["score"]:.2f}')
    target.write_text(HEADER+'\n'.join(lines)+'\n')


if __name__=='__main__':
    render(*map(Path,sys.argv[1:]))
