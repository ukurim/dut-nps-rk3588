"""Encode a replay copy with the UAVSwarm H.264 settings and retain the NPS packet PTS."""
import json
import subprocess
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

def inspect(path):
    command = ['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_streams',
               '-show_entries','packet=pts,dts:stream=codec_name,profile,width,height,has_b_frames,pix_fmt,avg_frame_rate,time_base,color_space,color_range','-of','json',str(path)]
    data=json.loads(subprocess.check_output(command))
    stream=data['streams'][0]
    tick=Fraction(stream['time_base'])
    return stream,[int(p['pts'])*tick for p in data['packets']]

def main():
    directory=HERE/'media'
    directory.mkdir(exist_ok=True)
    manifest=[]
    for clip in (1,4,15):
        source=ROOT/f'Clip_{clip}.mov'
        target=directory/f'Clip_{clip}.mp4'
        original,pts=inspect(source)
        timebase=Fraction(original['time_base'])
        assert timebase.numerator==1
        tmp=target.with_suffix('.pending.mp4')
        command=['ffmpeg','-v','warning','-nostdin','-n','-threads','3','-i',str(source),'-map','0:v:0','-an',
                 '-c:v','libx264','-threads','3','-filter_threads','1','-preset','ultrafast','-crf','16',
                 '-g','60','-sc_threshold','0','-bf','0','-pix_fmt','yuv420p','-vsync','0',
                 '-video_track_timescale',str(timebase.denominator),str(tmp)]
        if not target.exists():
            subprocess.run(command,check=True)
            check_path=tmp
        else:
            check_path=target
        encoded,out_pts=inspect(check_path)
        assert pts==out_pts, (source, 'source/output PTS differ')
        assert encoded['codec_name']=='h264' and encoded['has_b_frames']==0
        assert all(original[k]==encoded[k] for k in ('width','height','pix_fmt','avg_frame_rate'))
        if check_path==tmp:
            tmp.rename(target)
        manifest.append(dict(source=str(source),replay=str(target),source_stream=original,h264_stream=encoded,
                             identical_pts=len(pts),encode_command=command))
        print(source.name,encoded['profile'],len(pts),'identical PTS',flush=True)
    (HERE/'media.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':
    main()
