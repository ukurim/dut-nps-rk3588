"""Restore the project's pinned ARM64 RKNN Toolkit2 environment under /tmp."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

here = Path(__file__).resolve().parent
base = here.parents[1]/'system_lab_20261126/p2_model/fixture_npu'
rows = json.loads((base/'wheels.json').read_bytes())['downloaded']
out = Path('/tmp/nps_partition_compiler')
wheel_dir = out/'wheels'
wheel_dir.mkdir(parents=True,exist_ok=True)
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()
available = {}
for path in (Path.home()/'.cache/pip/http-v2').rglob('*.body'):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            key=next((k.split('/')[0] for k in z.namelist() if k.endswith('.dist-info/WHEEL')),None)
        if key: available.setdefault(key.lower(),[]).append(path)
def prepare(row):
    dest=wheel_dir/row['filename']
    if dest.exists():
        assert sha(dest)==row['sha256']
        return
    key=(row['filename'].split('-')[0]+'-'+row['version']+'.dist-info').lower()
    for path in available.get(key,[]):
        if sha(path)==row['sha256']:
            shutil.copyfile(path,dest)
            return
    assert row['url'].startswith('https://files.pythonhosted.org/packages/')
    with urllib.request.urlopen(row['url'],timeout=30) as resp,dest.with_suffix('.download').open('wb') as f:
        shutil.copyfileobj(resp,f)
    assert sha(dest.with_suffix('.download'))==row['sha256']
    dest.with_suffix('.download').replace(dest)
with ThreadPoolExecutor(4) as threads:
    list(threads.map(prepare,rows))
installer=out/'installer';installer.mkdir(exist_ok=True)
with zipfile.ZipFile(next(wheel_dir.glob('pip-*.whl'))) as z:z.extractall(installer)
env=dict(os.environ,PYTHONPATH=str(installer)+':/tmp/mot_system_lab_20261126_deps',PIP_NO_CACHE_DIR='1')
subprocess.run([sys.executable,'-m','pip','install','--no-deps','--no-index','--no-compile','--no-build-isolation',
                '--disable-pip-version-check','--target',str(out/'site'),*[str(wheel_dir/r['filename']) for r in rows if r['name']!='pip']],check=True,env=env)
