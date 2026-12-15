"""Pair current and Late-Both G0 on the production MPP, motion, C++ MOT and dual-R0 scheduler."""
import argparse
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path.insert(0, str(RESULTS / 'rgb_input_fusion_640'))
from run_panel import TRACKER, WINDOWS, online, realtime_640, replay
sys.path.insert(0, str(HERE))
import numpy as np


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def replay_window(graph, refs, clip, count, arm, phase, dest, frozen, workload_reference):
    from motion_pair import motion_variant

    fixed = phase == 'fixed'
    video = TRACKER / 'risk_ablation/video' / f'UAVSwarm-{clip}.mp4'
    os.environ['LK87_FALLBACK_AUDIT'] = str(dest / 'fallback.csv')
    upstream = {}
    run = online.run
    detect = replay.Board.detect

    def traced_run(*args, **kwargs):
        return run(*args, **kwargs, profile_motion=True)

    def observe(board, *args, **kwargs):
        n_timings = len(graph.timings)
        rgb, affine, detected, row = detect(board, *args, **kwargs)
        assert len(graph.timings) == n_timings + 1
        row['lk_affine'] = affine.tolist()
        if fixed:
            # Preserve real G0 outputs independently of a frozen downstream workload.
            row['measured_g0_boxes_sha256'] = hashlib.sha256(detected.tobytes()).hexdigest()
        timings = getattr(graph, 'timings', None)
        if timings:
            row['g0_api'] = dict(timings[-1])
        boxes = detected
        if frozen and fixed:
            frame = row['frame']
            if arm == 'current':
                upstream[frame] = detected.copy()
            else:
                boxes = workload_reference[frame]
        row['tracking_input_boxes'] = len(boxes)
        return rgb, affine, boxes, row

    with ExitStack() as stack:
        split = stack.enter_context(realtime_640(refs, parallel_rescue=True))
        stack.enter_context(motion_variant(full_residual=arm != 'current'))
        stack.enter_context(patch.object(online, 'run', traced_run))
        stack.enter_context(patch.object(replay.Board, 'detect', observe))
        online.replay(graph, refs, clip, dest, count, TRACKER/'cpp_640_ab/backend_protocol.json',
                      source=video, backend='cpp', fixed=fixed, r0_split_at=split)
    output = dest / f'{clip}.json'
    data = json.loads(output.read_bytes())
    rows = data['frames']
    assert data['source_frames'] == count and data['g0_mask'] == 1 and data['r0_masks'] == [2, 4]
    assert data['association_backend'] == 'cpp' and not data['f2'] and data['motion_profiled']
    assert data['lk_input'] == 'rgb' and data['r0_head_threads'] == [1, 1]
    assert len(rows) and all('motion_profile' in row and len(row['lk_affine']) == 2 for row in rows)
    if fixed:
        assert [row['frame'] for row in rows] == list(range(1, count+1))
    if upstream:
        np.savez(dest/'workload_boxes.npz', **{str(i): arr for i, arr in upstream.items()})
    # Base replay assumes the production G0 and reports its default bundle as 'weights'.
    # Store separate fields so the candidate G0 is explicitly identified in its raw file.
    data['r0_weights'] = data['weights']
    root = HERE.parents[2]
    data['g0_weights'] = str(root / ('RK3588_640_G0_INT8_R0_weights_20261125/g0' if arm == 'current'
                              else 'RK3588_NPS_LateBoth64_AdaptedR0_20261126/models'))
    del data['weights']
    data['g0_variant'] = arm
    data['g0_decoder_implementation'] = graph.decode_implementation
    data['residual_size'] = 160 if arm == 'current' else 640
    fast_residual = arm != 'current' and os.environ.get('NPS_FULL_FAST_AFFINE') == '1'
    if arm != 'current':
        data['residual_kernel_full'] = ('deployed_affine_with_perspective_fallback' if fast_residual
                                        else 'original_warpPerspective')
    for row in rows:
        m = row['motion_profile']['residual_marks']
        row['full_residual_fast_hit'] = fast_residual and m[0] < m[1] == m[2] == m[3] == m[4]
    data['downstream_workload'] = 'fixed_current_detections' if fixed and frozen else 'per_model'
    output.write_text(json.dumps(data, allow_nan=False) + '\n')
    return dict(source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                published=len(rows), full_fast_residual=fast_residual, detections=sum(r['detections'] for r in rows),
                refined=sum(r['refined'] for r in rows), freq_hz=data['freq_hz'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--clips', nargs='+', choices=tuple(WINDOWS), default=['39','87'])
    p.add_argument('--arms', nargs='+', choices=('current','lateboth','lateboth_int8'), default=['current','lateboth'])
    p.add_argument('--frames', type=int, default=90)
    p.add_argument('--rounds', type=int, default=1, help='Live 30 Hz runs after one all-frame pass')
    p.add_argument('--live-only', action='store_true')
    p.add_argument('--fixed-workload', action='store_true', help='In fixed phase feed baseline G0 boxes to both trackers')
    p.add_argument('--reverse', action='store_true')
    args = p.parse_args()
    if args.frames < 1 or args.rounds < 0 or (args.live_only and args.rounds == 0):
        p.error('Invalid window/round count')
    if len(set(args.arms)) != len(args.arms) or len(set(args.clips)) != len(args.clips):
        p.error('Duplicate arm or clip')
    if args.fixed_workload and ('current' not in args.arms or args.live_only):
        p.error('Fixed workload requires a fixed pass and the current G0')
    from g0_pair import open_graph
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    replay.cv2.setNumThreads(4)
    os.environ['LK_STRIPE_FIRST_REFRESH'] = '1'
    phases = ([] if args.live_only else ['fixed']) + [f'live{i+1}' for i in range(args.rounds)]
    with ExitStack() as stack:
        graphs = {arm:open_graph(stack,arm) for arm in args.arms}
        refs = [stack.enter_context(closing(replay.Refiner(mask,1,True,True))) for mask in (2,4)]
        for phase_index, phase in enumerate(phases):
            for clip_index, clip in enumerate(args.clips):
                count = args.frames
                order = list(args.arms)
                if (phase_index + clip_index + args.reverse) % 2:
                    order.reverse()
                if phase == 'fixed' and args.fixed_workload:
                    order.remove('current')
                    order.insert(0, 'current')
                for pos, arm in enumerate(order):
                    dest = args.out / phase / clip / arm
                    dest.mkdir(parents=True, exist_ok=True)
                    done = dest/'done.json'
                    if done.exists():
                        meta = json.loads(done.read_bytes())
                        fast = arm != 'current' and os.environ.get('NPS_FULL_FAST_AFFINE') == '1'
                        if (meta['source_frames'], meta['fixed_workload'], meta['position'],
                                meta.get('full_fast_residual',False)) != (count, args.fixed_workload, pos, fast):
                            raise ValueError(f'Incompatible completed window {dest}')
                        continue
                    frozen = {}
                    if args.fixed_workload and phase == 'fixed' and arm != 'current':
                        with np.load(dest.parent/'current/workload_boxes.npz') as archive:
                            frozen = {int(key):archive[key] for key in archive}
                    print(phase, clip, arm, count, flush=True)
                    stats = replay_window(graphs[arm], refs, clip, count, arm, phase, dest, args.fixed_workload, frozen)
                    write_json(done, dict(phase=phase, clip=clip, arm=arm, source_frames=count,
                                          fixed_workload=args.fixed_workload, position=pos, **stats))


if __name__ == '__main__':
    main()
