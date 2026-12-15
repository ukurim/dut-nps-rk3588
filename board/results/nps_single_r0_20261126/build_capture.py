"""Build the NPS MOV capture from the existing MPP pipeline, selecting the MPEG-4 Part 2 parser."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

here=Path(__file__).resolve().parent
base=here.parent/'lk_rescue_cpu_640/build/board/results'
with tempfile.TemporaryDirectory() as work:
    src=Path(work)/'results'
    shutil.copytree(base,src,ignore=shutil.ignore_patterns('*.so','*.mp4','*.pyc','__pycache__'))
    file=src/'r0_single_int8_20261121/video_r0.cpp'
    old=file.read_text()
    assert old.count('qtdemux ! h264parse !')==1
    file.write_text(old.replace('qtdemux ! h264parse !','qtdemux ! mpeg4videoparse !'))
    # Reuse the installed DMA allocator from the original capture library.
    sdk=Path(work)/'sdk'
    inc=sdk/'include';inc.mkdir(parents=True)
    inc.joinpath('dma_alloc.h').write_text('#pragma once\n#include <cstddef>\n#define DMA_HEAP_DMA32_PATH "/dev/dma_heap/system-dma32"\nint dma_buf_alloc(const char*,size_t,int*,void**);\nvoid dma_buf_free(size_t,int*,void*);\n')
    rk=here.parents[1]/'vendor_runtime/librknnrt.so'
    inc.joinpath('librknnrt.so').symlink_to(rk)
    inc.joinpath('rknn_api.h').symlink_to(os.environ['RKNN_API_HEADER'])
    basecap=base/'g0_dual_r0_640/capture_track_early.so'
    flags=subprocess.check_output(['pkg-config','--cflags','--libs','gstreamer-1.0','gstreamer-app-1.0','gstreamer-video-1.0','gstreamer-allocators-1.0','opencv4'],text=True).split()
    py=subprocess.check_output(['python3-config','--includes','--embed','--ldflags'],text=True).split()
    # The original archive exports the tracking, motion and allocation functions.
    # Only the capture front changes here. Use local binding for its exported functions.
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-DZ1_INPUT_SIDE=640',
                    '-I'+str(inc),'-I'+str(src/'g0r0_ab_ROaBr2Bf'),str(src/'full_mot_arm/frontend.cpp'),
                    *flags,*py,str(basecap),str(rk),'-lrga','-pthread','-Wl,-Bsymbolic-functions',
                    '-o',str(here/'capture_mpeg4.so')],check=True)
