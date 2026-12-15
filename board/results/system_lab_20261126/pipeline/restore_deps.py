"""Restore missing Python 3.8 wheels from the board's original pip HTTP cache."""
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

CACHE=(Path.home()/'.cache/pip/http-v2')
OUT=Path(sys.argv[1])
PKGS={'numpy':'1.24.4','onnxruntime':'1.19.2','opencv_python':'5.0.0.93',
      'flatbuffers':'25.12.19','protobuf':'3.20.3','coloredlogs':'15.0.1','humanfriendly':'10.0','packaging':'26.2'}
OUT.mkdir(parents=True,exist_ok=True)
found={}
for p in CACHE.rglob('*.body'):
    if not zipfile.is_zipfile(p):
        continue
    with zipfile.ZipFile(p) as f:
        for name,version in PKGS.items():
            if name+'-'+version+'.dist-info/WHEEL' not in f.namelist():
                continue
            f.extractall(OUT)
            found[name]=dict(version=version,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
assert set(found)==set(PKGS), found
(OUT/'manifest.json').write_text(json.dumps(found,indent=2))
