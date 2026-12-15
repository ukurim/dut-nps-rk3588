"""Record executable inputs to the system panel. No device settings are written."""
import hashlib
import json
import os
import platform
from pathlib import Path
from time import strftime
p=Path(__file__).resolve().parent
results=p.parents[1]
root=results.parents[1]
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1024*128),b''):
            h.update(b)
    return h.hexdigest()
g=results/'g0_dual_r0_640'
w=root/'RK3588_640_G0_INT8_R0_weights_20261125'
inputs=[g/'replay.py',g/'models.py',g/'improved_mot/online.py',g/'improved_mot/realtime_640.py',g/'improved_mot/cpp_640_ab/backend_protocol.json',
 results/'rgb_input_fusion_640/prepare.py',results/'rgb_input_fusion_640/pack.so',results/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so',
 root/'board/vendor_runtime/librknnrt.so',root/'RK3588_640_full_BoTSORT_cpp_20261125/libmot640_stream.so']
inputs+=list((w/'g0').glob('*.rknn'))+list((w/'g0').glob('decoder.onnx'))
for d in [w/'r0_bn_npu',g/'batch2',g/'batch3']:
    inputs+=list(d.glob('backbone*fp16.rknn'))+list(d.glob('cpu_head*.onnx'))
sysfiles=list(Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_governor'))
sysfiles+=list(Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_max_freq'))
npu=Path('/sys/class/devfreq/fdab0000.npu')
sysfiles+=[npu/k for k in ('governor','min_freq','max_freq','available_frequencies')]
power={}
for f in Path('/sys/class/hwmon').glob('hwmon*/*_input'):
    if f.name.startswith(('power','energy')): power[str(f)]=f.read_text().strip()
out=dict(created=strftime('%Y-%m-%d %H:%M:%S %z'),kernel=platform.release(),clk_tck=os.sysconf('SC_CLK_TCK'),governors={str(f):f.read_text().strip() for f in sysfiles},power_or_energy_hwmon=power,
 sha256={str(f.relative_to(root)):digest(f) for f in inputs})
(p/'board_manifest.json').write_text(json.dumps(out,indent=2))
