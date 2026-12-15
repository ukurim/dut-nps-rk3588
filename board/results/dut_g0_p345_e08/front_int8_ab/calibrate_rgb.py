"""Fetch 64 deterministic DUT detection train images and export 640 RGB calibration arrays."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen

import cv2
import numpy as np

staging, manifest = map(Path,sys.argv[1:])
staging = staging.resolve()
staging.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(1)
dataset = 'aegean-ai/dut-anti-uav'
params = dict(dataset=dataset,config='detection',split='train')
base = 'https://datasets-server.huggingface.co/rows?'
offsets = [325 + 650*i for i in range(8)]


def fetch(url):
    with urlopen(url,timeout=40) as response:
        return response.read()


def get_rows(offset):
    data=json.loads(fetch(base+urlencode(dict(**params,offset=offset,length=8))))
    assert data['num_rows_total']==5200 and len(data['rows'])==8
    assert [r['row_idx'] for r in data['rows']]==list(range(offset,offset+8))
    return data['rows']


def calibration_sample(record):
    index=record['row_idx']
    row=record['row']
    url=row['image']['src']
    if urlparse(url).scheme!='https':
        raise ValueError(f'Untrusted asset URL for row {index}')
    data=fetch(url)
    bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f'Decode training image {index}')
    y,x=bgr.shape[:2]
    scale=640/max(y,x)
    h,w=min(640,int(np.ceil(y*scale))),min(640,int(np.ceil(x*scale)))
    top,left=(640-h)//2,(640-w)//2
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    canvas=np.full((640,640,3),114,np.uint8)
    cv2.resize(rgb,(w,h),dst=canvas[top:top+h,left:left+w],interpolation=cv2.INTER_LINEAR)
    n=staging/f'train_{index:05d}.npy'
    value=np.ascontiguousarray(canvas.transpose(2,0,1)[None],dtype=np.float32)
    value/=np.float32(255.)
    np.save(n,value)
    return dict(row=index,image_id=row['image_id'],source_sha256=hashlib.sha256(data).hexdigest(),
                canvas_sha256=hashlib.sha256(value).hexdigest(),file=n.name)


with ThreadPoolExecutor(6) as pool:
    rows=sum(pool.map(get_rows,offsets),[])
    records=list(pool.map(calibration_sample,rows))
(staging/'dataset.txt').write_text(''.join(str(staging/r['file'])+'\n' for r in records))
manifest.write_text(json.dumps(dict(**params,offsets=offsets,rows=records,
                                    input='RGB letterbox 640, FP32 NCHW / 255'),indent=2)+'\n')
print(f'Wrote {len(records)} official training samples for the RGB front')
