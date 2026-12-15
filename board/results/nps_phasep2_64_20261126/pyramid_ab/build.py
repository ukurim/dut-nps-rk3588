from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

here=Path(__file__).resolve().parent
base=here.parents[1]/'nps_lateboth64_cost_20261126'
sys.path.insert(0,str(base))
from build_motion import SRC,motion_source,replace

header=(SRC/'p2_residual_opt_20261121/scheduled_lk_opt.hpp').read_text()
header=replace(header,'#include "../g0_dual_r0_640/stripe_corners.hpp"',
               '#include "g0_dual_r0_640/stripe_corners.hpp"\n#include "pyramid.hpp"')
header=replace(header,'class ScheduledLk {','class ScheduledLk {\n    pyr_ab::Builder pyramid_builder_;')
begin=header.index('            cv::buildOpticalFlowPyramid(')
end=header.index(');',begin)+2
header=header[:begin]+'            pyramid_builder_.run(image,current_pyramid_);'+header[end:]
header=replace(header,'stripe_corners_.detect(image,next_)','stripe_corners_.detect(pyr_ab::pixels_only(image),next_)')
header=replace(header,'find_corners(image,next_)','find_corners(pyr_ab::pixels_only(image),next_)')
src=motion_source()
src=replace(src,'#include "p2_residual_opt_20261121/scheduled_lk_opt.hpp"','#include "scheduled_local.hpp"')
src=replace(src,'struct Motion {','struct Motion {\n    pyr_ab::InputPlanes planes;')
src=replace(src,'cv::resize(gray,half,{width/2,height/2});','state->planes.resize(gray,half,{width/2,height/2});')
src+='\nextern "C" void nps_pyramid_metrics(pyr_ab::Metrics* out) { *out=pyr_ab::last; }\n'
flags=subprocess.check_output(['pkg-config','--cflags','--libs','opencv4'],text=True).split()
with TemporaryDirectory() as temp:
    p=Path(temp)
    (p/'scheduled_local.hpp').write_text(header)
    (p/'motion.cpp').write_text(src)
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-pthread','-DNPS_FAST_FULL_AFFINE',
                    '-I'+str(here),'-I'+str(SRC),'-I'+str(base),str(p/'motion.cpp'),*flags,'-o',str(here/'pyramid_motion.so')],check=True)
