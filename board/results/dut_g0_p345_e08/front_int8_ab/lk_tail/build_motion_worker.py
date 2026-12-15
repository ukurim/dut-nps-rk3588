"""Build the shared fast motion code locally with its existing worker switch."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / 'nps_lateboth64_cost_20261126'
sys.path.insert(0, str(SOURCE))
from build_motion import SRC, motion_source

with TemporaryDirectory() as folder:
    src = Path(folder) / 'motion.cpp'
    src.write_text(motion_source())
    flags = subprocess.check_output(['pkg-config', '--cflags', '--libs', 'opencv4'],text=True).split()
    subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-pthread',
                    '-DNPS_FAST_FULL_AFFINE', '-I' + str(SRC), '-I' + str(SOURCE),
                    str(src), *flags, '-o', str(HERE / 'full_motion_worker.so')], check=True)
