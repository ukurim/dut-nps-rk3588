from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

here=Path(__file__).resolve().parent
base=here.parents[1]/'nps_lateboth64_cost_20261126'
sys.path.insert(0,str(base))
from build_motion import motion_source,replace,SRC

header=(SRC/'p2_residual_opt_20261121/scheduled_lk_opt.hpp').read_text()
header=replace(header,'#include "../g0_dual_r0_640/stripe_corners.hpp"',
               '#include "g0_dual_r0_640/stripe_corners.hpp"\n#include "flow.hpp"')
for images in ('previous_pyramid_,current_pyramid_','previous_,image'):
    args=images+',prev_,forward_,status_,errors_'
    header=replace(header,'cv::calcOpticalFlowPyrLK('+args+');','nps_flow::run('+args+',0);')
src=replace(motion_source(),'#include "p2_residual_opt_20261121/scheduled_lk_opt.hpp"','#include "scheduled_local.hpp"')
src=replace(src,'cv::calcOpticalFlowPyrLK(pyramid_a,pyramid_b,points,forward,status,errors);',
            'nps_flow::run(pyramid_a,pyramid_b,points,forward,status,errors,1);')
src=replace(src,'++state->ordinal;', '++state->ordinal;\n        nps_flow::stats[0]={};nps_flow::stats[1]={};')
src+='\nextern "C" void nps_read_flow(nps_flow::Stats* out) {std::copy_n(nps_flow::stats,2,out);}\n'
flags=subprocess.check_output(['pkg-config','--cflags','--libs','opencv4'],text=True).split()
with TemporaryDirectory() as temp:
    p=Path(temp)
    (p/'scheduled_local.hpp').write_text(header)
    (p/'motion.cpp').write_text(src)
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-pthread','-DNPS_FAST_FULL_AFFINE',
                    '-I'+str(here),'-I'+str(SRC),'-I'+str(base),str(p/'motion.cpp'),*flags,
                    '-o',str(here/'flow_motion.so.building')],check=True)
    (here/'flow_motion.so.building').replace(here/'flow_motion.so')
