"""Build only the LK+residual part of the deployed C++ source, with the full-plane residual."""
from pathlib import Path
import argparse
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'lk_rescue_cpu_640/build/board/results'
NATIVE = SRC / 'g0_dual_r0_640/native.cpp'

def section(src, start, end):
    assert src.count(start) == 1 and src.count(end) == 1, (start, end)
    return src[src.index(start):src.index(end)]

def replace(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)

def motion_source():
    original = NATIVE.read_text()
    # Keep the same ScheduledLk, rescue, timestamp/callback and corner-refresh ordering.
    state = section(original, 'struct MotionTrace {', '\n}\nextern "C" {')
    state = replace(state, '    ResidualPath residual{true};', '    FullResidual residual;')
    state = replace(state, '    std::array<HalfNv12,2> luma;', '')
    state = replace(state, '    bool concurrent_residual=false;', '''    bool concurrent_residual=false;
    const bool persistent_residual=std::getenv("NPS_RESIDUAL_WORKER")!=nullptr;
    std::unique_ptr<ResidualWorker> residual_worker;''')
    step = section(original, 'int motion_run_profiled(', 'int motion_run_timed(')
    step = replace(step, 'int motion_run_profiled(', 'int nps_motion_run(')
    step = replace(step, 'GstSample* sample,', 'size_t plane_bytes,')
    start = step.index('        ensure(!state->full_lk')
    end = step.index('        *gray_ready=', start)
    step = step[:start] + """
        ensure(plane_bytes == 640u*640u, "expected 640 square uint8 residual output");
        cv::cvtColor(cv::Mat(height,width,CV_8UC3,const_cast<unsigned char*>(rgb)),gray,cv::COLOR_RGB2GRAY);
        resize_motion(gray,half,{width/2,height/2},MotionResize::Gray);
""" + step[end:]
    step = replace(step, 'state,half,previous=state->previous,shape=', 'state,gray,previous=state->previous_gray,shape=')
    step = replace(step, 'state->residual.step_half(half,previous,shape,fit,trace?&marks:nullptr);',
                   'state->residual.write(gray, previous, shape, fit, plane, marks);')
    step = replace(step, '                std::copy_n(state->residual.plane().data,160*160,plane);', '')
    step = replace(step, '        std::future<void> residual_job;', '''        if(state->concurrent_residual && state->persistent_residual && !state->residual_worker) {
            int cpu=-1;
            if(const char* text=std::getenv("NPS_RESIDUAL_CPU")) {
                size_t used=0;
                cpu=std::stoi(text,&used);
                ensure(text[used]=='\\0' && cpu>=0 && cpu<CPU_SETSIZE,"invalid NPS residual CPU");
            }
            state->residual_worker=std::make_unique<ResidualWorker>(cpu);
        }
        ResidualJob pending_residual;
        auto& residual_job=pending_residual.result;''')
    step = replace(step, '''            if(state->concurrent_residual)
                residual_job=std::async(std::launch::async,std::move(residual));''', '''            if(state->residual_worker)
                residual_job=state->residual_worker->submit(std::move(residual));
            else if(state->concurrent_residual)
                residual_job=std::async(std::launch::async,std::move(residual));''')
    step = replace(step, 'if(state->fallback_enabled) state->previous_gray=gray;', 'state->previous_gray=gray;')
    shape = section((SRC/'p2_residual_opt_20261121/split_opt.hpp').read_text(), 'struct Shape {', 'struct Context {')
    source = """
#include "lk_latency_jrtgKGuG/lk.hpp"
#include "p2_residual_opt_20261121/scheduled_lk_opt.hpp"
#include <sched.h>
#include <memory>
#include <string>
#include "residual_worker.hpp"
using Clock = std::chrono::steady_clock;
using Point = Clock::time_point;
constexpr int side = 640;
static void ensure(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
static thread_local std::string last_error;
template<class F> int checked(F f) {
    try { f(); return 0; }
    catch(const std::exception& e) { last_error=e.what(); return -1; }
}
""" + shape + '\n#include "full_residual.hpp"\nnamespace {\n' + state + """
}
extern "C" {
const char* nps_motion_error() { return last_error.c_str(); }
Motion* nps_motion_open(int overlap) {
    auto* state = new Motion;
    state->concurrent_residual=overlap!=0;
    return state;
}
void nps_motion_close(Motion* state) { delete state; }
""" + step + '}\n'
    return source

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fast-affine',action='store_true',help='Build the optional full-resolution affine sampler')
    parser.add_argument('--fixed-gmc-out',type=Path,help='Build a fast affine library with explicit dispatch scope')
    args=parser.parse_args()
    fast=args.fast_affine or args.fixed_gmc_out is not None
    source=motion_source()
    with tempfile.TemporaryDirectory() as td:
        source_path = Path(td)/'nps_motion.cpp'
        source_path.write_text(source)
        # The shared object contains CPU code only and uses the board's OpenCV version.
        flags = subprocess.check_output(['pkg-config','--cflags','--libs','opencv4'],text=True).split()
        if fast:
            flags.append('-DNPS_FAST_FULL_AFFINE')
        if args.fixed_gmc_out is not None:
            flags.append('-DNPS_FIXED_GMC_SCOPE')
        output = args.fixed_gmc_out.resolve() if args.fixed_gmc_out is not None else HERE / ('full_motion_fast.so' if fast else 'full_motion.so')
        tmp_so = output.with_suffix('.so.building')
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-pthread',
                        '-I'+str(SRC),'-I'+str(HERE),str(source_path),*flags,'-o',str(tmp_so)],check=True)
        tmp_so.replace(output)

if __name__=='__main__':
    main()
