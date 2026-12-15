"""Extract selected original NPS clips from the public ZIP's byte-range index."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zipfile
import zlib

HERE=Path(__file__).resolve().parent/'media'
URL='https://www.datadepot.rcac.purdue.edu/bouman/data/uav/Videos.zip'
CA=os.environ.get('NPS_CA_FILE','/etc/ssl/certs/ca-certificates.crt')
INDEX=json.loads((HERE/'zip_index.json').read_text())
ANNOTATIONS='https://charlesbouman.org/UAV_Dataset/Video_Annotation-v2.zip'
def materialize(num):
    item=next(r for r in INDEX if r[0]==f'Videos/Clip_{num}.mov')
    name,size,length,offset,crc,method=item
    next_offset=min([r[3] for r in INDEX if r[3]>offset]+[2035633376])
    dest=HERE/Path(name).name
    if not dest.exists():
        raw=subprocess.check_output(['curl','--cacert',CA,'-fsSL','--retry','2','--max-time','90','--range',f'{offset}-{next_offset-1}','--max-filesize',str(next_offset-offset),URL+f'?npsclip={num}'])
        assert raw[:4]==b'PK\x03\x04' and len(raw)==next_offset-offset
        n,e=struct.unpack_from('<HH',raw,26)
        assert raw[30:30+n].decode()==name and method==8
        video=zlib.decompress(raw[30+n+e:30+n+e+size],-15)
        assert len(video)==length and zlib.crc32(video)==crc
        dest.write_bytes(video)
    video=dest.read_bytes()
    assert len(video)==length and zlib.crc32(video)==crc
    annotation=HERE/f'Clip_{num}_refined.txt'
    if not annotation.exists():
        archive=subprocess.check_output(['curl','--cacert',CA,'-fsSL','--retry','2','--max-time','60',ANNOTATIONS])
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            annotation.write_bytes(z.read(f'Video_Annotation-v2/refined_gt/Clip_{num}_refined.txt'))
    txt=annotation.read_bytes()
    from collections import Counter
    tracks=Counter(int(v[0]) for v in csv.reader(io.StringIO(txt.decode())) if v)
    media=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames','-of','json',str(dest)]))['streams'][0]
    return dict(name=dest.name,source=URL,zip_crc32=f'{crc:08x}',sha256=hashlib.sha256(video).hexdigest(),annotation_source=ANNOTATIONS,first_120_annotated_objects_histogram=dict(Counter(tracks[i] for i in range(1,121))),video=media)
if __name__=='__main__':
    rows=[materialize(int(n)) for n in sys.argv[1:]]
    (HERE/'sources.json').write_text(json.dumps(rows,indent=2)+'\n')
