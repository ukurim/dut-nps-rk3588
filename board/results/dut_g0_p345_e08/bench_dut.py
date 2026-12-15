"""Run DUT arms in a rotating order, with timestamped process and device resource samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic_ns, sleep

from pressure_media import packets, retime
from fractions import Fraction

HERE = Path(__file__).resolve().parent
VIDEO = HERE/'decode_probe/video03_h264.mp4'
ENV = HERE/'env.sh'
# One changed strategy per arm; the original stage settings remain available.
ARMS = {'base': [], 'rgb': ['--optimize','rgb'], 'gate': ['--optimize','gate'],
        'output': ['--optimize','output'], 'dfl': ['--optimize','dfl'],
        'comb': ['--optimize','rgb','gate','output','dfl'],
        'cross_base': ['--cross'], 'cross': ['--cross','--optimize','rgb','gate','output','dfl'],
        'cross3': ['--cross','--depth','3','--optimize','rgb','gate','output','dfl']}
COMBINED = ARMS['comb']
for boundary in ('p3_p45','p34_p5'):
    partition = ['--partition',str(HERE/f'partition_{boundary}')]
    ARMS[f'{boundary}_serial'] = COMBINED + partition
    ARMS[f'{boundary}_cross'] = ARMS['cross'] + partition
    ARMS[f'{boundary}_early'] = ARMS['cross'] + partition + ['--early-encode']
ARMS['cpp'] = []
ARMS['py_same_post'] = ARMS['cross']
ARMS['p3_p45_early_keep'] = ['--cross','--optimize','rgb','output','dfl',
                              '--partition',str(HERE/'partition_p3_p45'),'--early-encode']
ARMS['p3_p45_worker_warm'] = ARMS['p3_p45_early_keep'] + ['--warm-workers']


def cpp_command(video, result, count, phase, fixed_hashes=False):
    results = HERE.parent
    capture = results/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so'
    motion = results/'nps_lateboth64_cost_20261126/full_motion_fast.so'
    return [str(ENV),'--exec',str(HERE/'dut_native'),str(capture),str(motion),str(HERE),
            str(video),str(result),str(count),phase,*(['hash'] if fixed_hashes else [])]


def arm_order(arms, round_index):
    offset = (round_index//2) % len(arms)
    rotated = arms[offset:] + arms[:offset]
    return rotated[::-1] if round_index % 2 else rotated


def integer(path):
    try:
        return int(path.read_text().strip())
    except (ValueError, OSError):
        return None


def sample(pid, path):
    proc = Path(f'/proc/{pid}')
    cpu = {}
    for task in (proc/'task').glob('*'):
        try:
            fields = (task/'stat').read_text().split(') ',1)[1].split()
            cpu[task.name] = int(fields[11]) + int(fields[12])
        except OSError:
            pass
    fields = (proc/'stat').read_text().split(') ',1)[1].split()
    dma = {}
    for fd in (proc/'fdinfo').glob('*'):
        try:
            info = dict(line.split(':',1) for line in fd.read_text().splitlines() if ':' in line)
        except OSError:
            continue
        if 'exp_name' in info and 'size' in info and 'ino' in info:
            dma[info['ino'].strip()] = int(info['size'])
    try:
        loads = re.findall(r'Core\d:\s*(\d+)%',Path('/sys/kernel/debug/rknpu/load').read_text())
    except OSError:
        loads = []
    freq = Path('/sys/class/devfreq/fdab0000.npu/cur_freq')
    row = dict(ns=monotonic_ns(), pid=pid, cpu_ticks=int(fields[11])+int(fields[12]), thread_ticks=cpu,
               rss_bytes=int(fields[21])*os.sysconf('SC_PAGE_SIZE'), dma_fd_bytes=sum(dma.values()) if dma else None,
               npu_util_pct=[int(v) for v in loads], npu_hz=integer(freq),
               cpu_khz={f.parent.parent.name:integer(f) for f in Path('/sys/devices/system/cpu').glob('cpu[0-9]*/cpufreq/scaling_cur_freq')},
               temperature_mc={f.parent.name:integer(f) for f in Path('/sys/class/thermal').glob('thermal_zone*/temp')})
    path.write(json.dumps(row)+'\n')


def run(command, base, *, unpaced=False, same_post=False):
    with base.with_suffix('.log').open('w') as log, base.with_suffix('.resources.jsonl').open('w') as resources:
        env = dict(os.environ)
        if unpaced:
            env['LD_PRELOAD'] = str(HERE/'dut_unpaced.so')
        if same_post:
            env['DUT_BOARD_NMS'] = '1'
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            while child.poll() is None:
                try:
                    sample(child.pid, resources)
                except (FileNotFoundError, ProcessLookupError):
                    pass
                sleep(.10)
        finally:
            status = child.wait()
        if status:
            raise RuntimeError(f'Run status {status}: {base.with_suffix(".log").read_text()}')
    print(base.name, flush=True)


def main(a):
    a.directory.mkdir(parents=True,exist_ok=True)
    paths=[HERE/name for name in ('replay_dut.py','dut_kernels.cpp','dut_kernels.so','front.rknn','rear.rknn')]
    paths += [a.video, HERE/'env.sh']
    if 'cpp' in a.arms:
        paths += [HERE/'dut_native',HERE/'dut_native.cpp']
    if 'cpp' in a.arms or 'py_same_post' in a.arms:
        paths += [HERE/'dut_post.so']
    for suffix in ('p3_p45','p34_p5'):
        if any(arm.startswith(suffix) for arm in a.arms):
            paths += sorted((HERE/f'partition_{suffix}').glob('*.rknn'))
    if 0 in a.hz:
        paths.append(HERE/'dut_unpaced.so')
    capture = HERE.parent/'lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so'
    motion = HERE.parent/'nps_lateboth64_cost_20261126/full_motion_fast.so'
    paths += [capture,motion]
    source=packets(a.video)
    scale=Fraction(source['streams'][0]['time_base'])*1_000_000_000
    start=int(source['packets'][0]['pts'])
    (a.directory/'manifest.json').write_text(json.dumps(dict(
        files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        kernel=list(os.uname()), clock_ticks=os.sysconf('SC_CLK_TCK'),
        thermal_types={p.parent.name:p.read_text().strip() for p in Path('/sys/class/thermal').glob('thermal_zone*/type')},
        arms=a.arms, execution_order=[arm_order(a.arms,i) for i in range(a.rounds)],
        rates=a.hz,rounds=a.rounds,frames=a.frames,opencv_threads=2,unpaced_latest=a.unpaced_latest,
        original_pts_ns_by_source_frame=[round((int(p['pts'])-start)*scale) for p in source['packets']],
        input_packet_sha256=[p['data_hash'] for p in source['packets']]),indent=2)+'\n')
    for hz in a.hz:
        video = a.video
        if hz not in (0,25):
            video = a.directory/f'input_{hz}hz.mp4'
            video.write_bytes(retime(bytearray(a.video.read_bytes()), Fraction(hz,25)))
            target = packets(video)
            assert target['packets'] == source['packets']
            assert Fraction(target['streams'][0]['r_frame_rate']) == hz
        for round_index in range(a.rounds):
            for arm in arm_order(a.arms,round_index):
                tag = a.directory/f'{hz}_{round_index+1}_{arm}'
                result = tag.with_suffix('.json')
                if result.exists():
                    continue
                phase = 'live' if hz or a.unpaced_latest else 'fixed'
                command = [str(ENV),str(HERE/'replay_dut.py'),'--video',str(video),'--out',str(result),
                           '--split','--mask','2','--frames',str(a.frames),'--samples','1',
                           '--phase',phase,*ARMS[arm]]
                if arm=='cpp':
                    command = cpp_command(video,result,a.frames,phase)
                run(command,tag,unpaced=hz==0,same_post=arm=='py_same_post')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    cli.add_argument('--video',type=Path,default=VIDEO)
    cli.add_argument('--frames',type=int,default=100)
    cli.add_argument('--rounds',type=int,default=3)
    cli.add_argument('--hz',type=int,choices=(0,25,30,50),nargs='+',default=[25])
    cli.add_argument('--arms',choices=ARMS,nargs='+',required=True)
    cli.add_argument('--unpaced-latest',action='store_true',help='At rate 0, drop stale frames instead of applying keep-all backpressure')
    args=cli.parse_args()
    args.directory=args.directory.resolve()
    args.video=args.video.resolve()
    # Monitor on an efficiency core; the DUT child sets its own A76 affinity.
    if 0 in os.sched_getaffinity(0):
        os.sched_setaffinity(0,{0})
    main(args)
