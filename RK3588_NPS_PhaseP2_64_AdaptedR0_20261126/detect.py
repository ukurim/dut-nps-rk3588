"""Run NPS G0 late fusion and native R0 refinement on a clip or frame directory."""
import argparse
import itertools
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np

from motion import Motion, rgb_canvas, residual_canvas


ROOT = Path(__file__).resolve().parent
IMAGE_EXT = {'.jpg', '.jpeg', '.bmp', '.png', '.webp'}


def nms(prediction, conf=.001, iou=.7):
    raw = np.asarray(prediction)
    if raw.shape != (1, 5, 33600) or not np.isfinite(raw).all():
        raise ValueError(f'Invalid decoded G0 output, shape {raw.shape}')
    candidate = raw[0].T
    keep = np.flatnonzero(candidate[:, 4] > conf)
    keep = keep[np.argsort(-candidate[keep, 4], kind='stable')[:30000]]
    xywh = candidate[keep, :4]
    boxes = np.column_stack((xywh[:, :2]-.5*xywh[:, 2:], xywh[:, :2]+.5*xywh[:, 2:]))
    area = np.prod(xywh[:, 2:], axis=1)
    score = candidate[keep, 4]
    selected = []
    remaining = np.arange(len(score))
    while remaining.size and len(selected) < 300:
        index = remaining[0]
        selected.append(index)
        others = remaining[1:]
        intersect = np.maximum(0., np.minimum(boxes[index, 2:], boxes[others, 2:]) -
                               np.maximum(boxes[index, :2], boxes[others, :2])).prod(axis=1)
        remaining = others[intersect <= iou*(area[index]+area[others]-intersect)]
    return np.column_stack((boxes[selected], score[selected], np.zeros(len(selected), np.float32)))


def image_key(path):
    match = re.fullmatch(r'(.*?)(\d+)', path.stem)
    return (match[1], int(match[2])) if match else (path.stem, None)


def frames(source):
    if source.is_dir() or source.suffix.lower() in IMAGE_EXT:
        files = sorted((p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXT), key=image_key) if source.is_dir() else [source]
        prior = None
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Could not decode {path}')
            key = image_key(path)
            reset = prior is None
            if key[1] is not None and prior is not None:
                reset = key[0] != prior[0] or prior[1] is None or key[1] != prior[1]+1
            prior = key
            yield path.name, image, reset
    else:
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened():
                raise ValueError(f'Could not open {source}')
            index = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                index += 1
                yield str(index), image, index == 1
        finally:
            capture.release()


def native_boxes(rows, geo, threshold):
    rows = rows[rows[:, 4] >= threshold].copy()
    for axis, shift, scale in (([0, 2], 'left', 'scale_x'), ([1, 3], 'top', 'scale_y')):
        rows[:, axis] = (rows[:, axis]-geo[shift])/geo[scale]
    return [dict(xyxy=row[:4].tolist(), score=float(row[4]), class_id=int(row[5])) for row in rows]


def run(args):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from g0_backend import G0Runner
    from refine import R0Refiner, select_candidates

    if args.g0_precision is None:
        settings = args.models/'g0_config.json'
        args.g0_precision = json.loads(settings.read_text(encoding='utf-8'))['precision'] if settings.exists() else 'int8'
    if not args.input.exists() or not 0. <= args.score <= 1. or (args.limit is not None and args.limit < 1):
        raise ValueError('Check input path, score [0,1] and positive frame limit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.input.resolve():
        raise ValueError('Input and output must be different files')
    cv2.setNumThreads(args.threads)
    times, detections = [], 0
    with ExitStack() as stack:
        g0 = G0Runner(args.models, backend=args.backend, precision=args.g0_precision)
        stack.callback(g0.close)
        masks = [None]
        if args.backend == 'rknn':
            from rknnlite.api import RKNNLite
            masks = [RKNNLite.NPU_CORE_1, RKNNLite.NPU_CORE_2][:args.r0_workers]
        refiners = []
        for mask in masks:
            refiner = R0Refiner(args.models, backend=args.backend, core_mask=mask, variant='bn')
            refiners.append(refiner)
            stack.callback(refiner.close)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        images = frames(args.input)
        stack.callback(images.close)
        timer = time.perf_counter()
        stream = stack.enter_context(args.output.open('x', encoding='utf-8'))
        for index, (name, bgr, reset) in enumerate(itertools.islice(images, args.limit), 1):
            start = time.perf_counter()
            if reset:
                registration = Motion(args.motion)
            motion_future = pool.submit(registration.step, bgr)
            rgb, geo = rgb_canvas(bgr)
            features = g0.front_rgb(rgb)
            residual = residual_canvas(motion_future.result(), geo)
            joined = time.perf_counter()
            coarse = nms(g0.finish(features, residual))
            coarse = coarse[coarse[:, 4] >= args.score]
            detected = time.perf_counter()
            refined = coarse.copy()
            selected = select_candidates(coarse, budget=32)
            if len(selected):
                native_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                groups = np.array_split(selected, min(len(selected), len(refiners)))
                futures = [pool.submit(refiner.refine, native_rgb, coarse[ids], geo, len(ids))
                           for refiner, ids in zip(refiners, groups)]
                for ids, future in zip(groups, futures):
                    refined[ids] = future.result()
            published = native_boxes(refined, geo, args.score)
            stream.write(json.dumps(dict(frame=index, source=name, width=bgr.shape[1], height=bgr.shape[0],
                                         detections=published), allow_nan=False) + '\n')
            done = time.perf_counter()
            times.append([1000*(joined-start), 1000*(detected-joined), 1000*(done-detected), 1000*(done-start)])
            detections += len(published)
        if not times:
            raise ValueError(f'No decoded frames in {args.input}')
    summary = dict(frames=len(times), boxes=detections, backend=args.backend,
                   g0_precision=args.g0_precision if args.backend == 'rknn' else 'fp32', motion=args.motion,
                   decoded_input_to_buffered_output_ms={
                       stage: dict(mean=float(np.mean(series)), p95=float(np.percentile(series, 95)))
                       for stage, series in zip(('rgb_front_and_motion_join', 'g0_back_decode_nms', 'r0_and_output', 'total'), np.array(times).T)},
                   elapsed_s_including_read_and_write=time.perf_counter()-timer)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Video, one image or directory of ordered clip frames')
    parser.add_argument('--output', required=True, type=Path, help='New JSONL file with native xyxy boxes')
    parser.add_argument('--backend', choices=('onnx', 'rknn'), default='rknn')
    parser.add_argument('--g0-precision', choices=('int8', 'fp16', 'mixed'), help='RKNN G0 precision; mixed uses INT8 front and FP16 back')
    parser.add_argument('--models', type=Path, default=ROOT/'models')
    parser.add_argument('--motion', choices=('lk', 'sift'), default='lk')
    parser.add_argument('--score', type=float, default=.23267723619937897, help='Publication threshold after NMS and R0')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--threads', type=int, default=2, help='OpenCV threads')
    parser.add_argument('--r0-workers', choices=(1, 2), type=int, default=2, help='Number of independent NPU R0 instances')
    run(parser.parse_args())
