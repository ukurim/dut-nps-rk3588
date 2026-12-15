"""Link the existing RK3588 workspace's private runtime and model files into this snapshot."""
import argparse
from pathlib import Path


SNAPSHOT = Path(__file__).resolve().parents[1]
RESULTS = Path('board/results')
DUT = RESULTS / 'dut_g0_p345_e08'
NPS = RESULTS / 'nps_phasep2_64_20261126'
RUNTIME = (
    'board/vendor_runtime/librknnrt.so',
    'board/results/full_mot_arm/gst_registry',
    'board/results/nps_single_r0_20261126/nps_crop.so',
    'board/results/nps_single_r0_20261126/capture_mpeg4.so',
    'board/results/nps_lateboth64_cost_20261126/full_motion_fast.so',
    'board/results/nps_lateboth64_cost_20261126/full_motion.so',
    'board/results/nps_lateboth64_cost_20261126/g0_bridge.so',
    'board/results/rgb_input_fusion_640/pack.so',
    'board/results/lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so',
)
EXTRA = (
    'board/results/dut_g0_p345_e08/dut_native',
    'board/results/dut_g0_p345_e08/decode_probe/video03_h264.mp4',
    'board/results/full_mot_arm/python_deps',
    'RK3588_640_full_BoTSORT_cpp_20261125/libmot640_stream.so',
    'RK3588_DUT_G0_P345_E08_source/dut_g0_p345_e08_fp32.onnx',
    'RK3588_DUT_G0_P345_E08_source/best.pt',
    'RK3588_DUT_G0_P345_E08_source/video03_demo.mp4',
    'board/results/yolo960_split_int8_Y1xCMV',
)


def link(src, dest):
    if dest.is_symlink() and dest.resolve() == src.resolve():
        return
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f'Conflicting local asset {dest.relative_to(SNAPSHOT)}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(src, target_is_directory=src.is_dir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if not (workspace / DUT / 'replay_dut.py').is_file() or workspace == SNAPSHOT:
        parser.error('Point to the original board workspace')
    assets = {Path(name) for name in (*RUNTIME, *EXTRA) if (workspace / name).exists()}
    folders = (DUT, DUT / 'front_int8_ab', DUT / 'partition_p3_p45', DUT / 'partition_p34_p5',
               DUT / 'front_int8_ab/lk_tail', NPS / 'rear_io', NPS / 'gate_ab', NPS / 'p234_ab', NPS / 'pyramid_ab',
               RESULTS / 'nps_single_r0_20261126/partition',
               Path('RK3588_NPS_PhaseP2_64_AdaptedR0_20261126/models'),
               Path('RK3588_NPS_LateBoth64_AdaptedR0_20261126/models'))
    for folder in folders:
        for file in (workspace / folder).glob('*'):
            if file.is_file() and file.suffix in ('.rknn', '.onnx', '.so') and not file.name.startswith('check'):
                assets.add(file.relative_to(workspace))
    for name in sorted(assets):
        link(workspace / name, SNAPSHOT / name)
    missing = [name for name in RUNTIME if not (workspace / name).exists()]
    print(f'{len(assets)} local assets linked')
    for name in missing:
        print(f'Missing original asset: {name}')
    return int(bool(missing))


if __name__ == '__main__':
    raise SystemExit(main())
