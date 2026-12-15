"""Reuse the NPS chunk queue with one persistent helper for two-thread DUT LK."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / 'nps_phasep2_64_20261126' / 'pyramid_ab'

with TemporaryDirectory() as folder:
    folder = Path(folder)
    queue = (SOURCE / 'gmc_chunk_queue.hpp').read_text()
    original = 'std::array<std::thread,3> helpers_;'
    if queue.count(original) != 1:
        raise ValueError('The helper declaration in the shared queue has changed')
    (folder / 'gmc_chunk_queue.hpp').write_text(queue.replace(original, 'std::array<std::thread,1> helpers_;'))
    cpp = folder / 'stages.cpp'
    cpp.write_text((SOURCE / 'stages.cpp').read_text())
    flags = subprocess.check_output(['pkg-config', '--cflags', 'opencv4'], text=True).split()
    subprocess.run(['g++', '-O3', '-std=c++17', '-pthread', '-fPIC', '-shared', '-DNPS_GMC_POOL',
                    '-DNPS_GMC_SHARED_QUEUE', *flags, str(cpp), '-Wl,--no-as-needed', '-lopencv_video',
                    '-lopencv_imgproc', '-lopencv_core', '-ldl', '-o', str(HERE / 'lk_two_worker_queue.so')], check=True)
