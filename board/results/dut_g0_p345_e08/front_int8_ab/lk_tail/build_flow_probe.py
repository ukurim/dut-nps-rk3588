"""Build the existing OpenCV probe with all LK levels and outer-LK stack sampling."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / 'nps_phasep2_64_20261126' / 'pyramid_ab'
body = (SOURCE / 'stages.cpp').read_text()
sample_gate = 'if(end-start>=5000000 || (++probes%63)==1) emit(local,start,end,true);'
if body.count(sample_gate) != 1:
    raise ValueError('The filter in the shared OpenCV probe has changed')
body = body.replace(sample_gate, '''if(std::strstr(tag,"LKTrackerInvoker") || end-start>=5000000 || (++probes%63)==1)
            emit(local,start,end,true);''')
body += r'''

namespace cv {
void calcOpticalFlowPyrLK(InputArray prev, InputArray next, InputArray points,
                          InputOutputArray tracked, OutputArray status, OutputArray errors,
                          Size window, int levels, TermCriteria criteria, int flags, double min_eigen) {
    static const auto lk = original<decltype(&calcOpticalFlowPyrLK)>(
        "_ZN2cv20calcOpticalFlowPyrLKERKNS_11_InputArrayES2_S2_RKNS_17_InputOutputArrayERKNS_12_OutputArrayES8_NS_5Size_IiEEiNS_12TermCriteriaEid");
    static const int output = trace_fd("DUT_LK_STACK_FILE");
    auto invoke = [&] { lk(prev,next,points,tracked,status,errors,window,levels,criteria,flags,min_eigen); };
    if (output < 0) { invoke(); return; }
    thread_local GmcStackSampler sampler;
    if (!sampler.begin()) {
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true))
            std::fprintf(stderr,"DUT LK stack sampler: %s\n",std::strerror(sampler.error()));
        invoke();
        return;
    }
    const auto start=stamp(CLOCK_MONOTONIC);
    try { invoke(); }
    catch(...) { sampler.end(output,"LK",0,0); throw; }
    sampler.end(output,"LK",start,stamp(CLOCK_MONOTONIC));
}
}
'''

with TemporaryDirectory() as folder:
    src = Path(folder) / 'flow_probe.cpp'
    src.write_text(body)
    flags = subprocess.check_output(['pkg-config', '--cflags', 'opencv4'], text=True).split()
    subprocess.run(['g++', '-O3', '-std=c++17', '-pthread', '-fPIC', '-shared', '-DNPS_GMC_STACKS',
                    '-I' + str(SOURCE), *flags, str(src), '-Wl,--no-as-needed', '-lopencv_video',
                    '-lopencv_imgproc', '-lopencv_core', '-ldl', '-o', str(HERE / 'flow_probe.so')], check=True)
