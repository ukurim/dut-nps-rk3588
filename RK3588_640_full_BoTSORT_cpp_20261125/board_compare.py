"""Pair real Python/C++ board logs by video, round and source frame.

Each fields JSON maps video, round, source_frame, mpp, first, association to
the actual column names in that group's CSV or JSONL logs. One record denotes
one delivered source frame. Timestamp columns must use the declared same clock.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np


FIELDS = ("video", "round", "source_frame", "mpp", "first", "association")
TO_MS = {"s": 1000., "ms": 1., "us": .001, "ns": .000001}


def timestamp(value):
    # Preserve integer nanosecond timestamps until after subtraction.
    if isinstance(value, bool):
        raise ValueError("A boolean is not a timestamp")
    try:
        return int(value) if isinstance(value, str) else value
    except ValueError:
        return float(value)


def read_fields(path):
    with path.open(encoding="utf-8-sig") as stream:
        fields = json.load(stream)
    if set(fields) != set(FIELDS) or any(not isinstance(x, str) or not x for x in fields.values()):
        raise ValueError("Each fields JSON must map exactly: " + ", ".join(FIELDS))
    return fields


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            yield from csv.DictReader(stream)
        elif path.suffix.lower() == ".jsonl":
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{number} must contain a JSON object")
                yield value
        else:
            raise ValueError(f"Expected .csv or .jsonl log: {path}")


def read_group(paths, fields, timestamp_unit, association_unit):
    result = {}
    for path in paths:
        for number, row in enumerate(records(path), 1):
            value = {key: row[column] for key, column in fields.items()}
            video, run = str(value["video"]).strip(), str(value["round"]).strip()
            if not video or not run:
                raise ValueError(f"{path}:{number} has empty video or round")
            frame_value = value["source_frame"]
            # int() accepts integer strings but rejects fractional frame indices.
            if isinstance(frame_value, bool):
                raise ValueError(f"{path}:{number} has a boolean source frame")
            frame = int(frame_value)
            if frame < 0 or (isinstance(frame_value, float) and frame != frame_value):
                raise ValueError(f"{path}:{number} has an invalid source frame")
            mpp, first = timestamp(value["mpp"]), timestamp(value["first"])
            association = float(value["association"])
            if not all(math.isfinite(x) for x in (mpp, first, association)):
                raise ValueError(f"{path}:{number} has nonfinite timing")
            if first < mpp or association < 0:
                raise ValueError(f"{path}:{number} has negative latency or association duration")
            key = video, run, frame
            if key in result:
                raise ValueError(f"Duplicate delivered source frame {key}")
            result[key] = dict(first_ms=(first - mpp) * TO_MS[timestamp_unit],
                               association_ms=association * TO_MS[association_unit])
    if not result:
        raise ValueError("Every group must contain delivered source frames")
    return result


def statistics(rows):
    rows = list(rows)
    if not rows:
        return dict(delivered=0)
    association = np.asarray([row["association_ms"] for row in rows])
    first = np.asarray([row["first_ms"] for row in rows])
    return dict(delivered=len(rows),
                association_mean_ms=float(np.mean(association)),
                association_p95_ms=float(np.percentile(association, 95)),
                first_mean_ms=float(np.mean(first)),
                first_p95_ms=float(np.percentile(first, 95)))


def grouped(data):
    groups = defaultdict(list)
    for (video, run, _), record in data.items():
        groups[video, run].append(record)
    return {video: {run: statistics(groups[video, run])
                    for v, run in sorted(groups) if v == video}
            for video in sorted({key[0] for key in groups})}


def compare(python, cpp):
    common = sorted(python.keys() & cpp.keys())
    if not common:
        raise ValueError("The two groups have no common video/round/source-frame keys")
    videos = {key[0] for key in python} | {key[0] for key in cpp}
    for video in sorted(videos):
        rounds = {run for v, run, _ in common if v == video}
        if len(rounds) < 2:
            raise ValueError(f"{video} needs at least two common rounds of paired delivered frames")
    py_paired = {key: python[key] for key in common}
    cpp_paired = {key: cpp[key] for key in common}
    py_stats, cpp_stats = statistics(py_paired.values()), statistics(cpp_paired.values())
    paired_differences = [dict(
        first_ms=cpp[key]["first_ms"] - python[key]["first_ms"],
        association_ms=cpp[key]["association_ms"] - python[key]["association_ms"])
        for key in common]
    metrics = ("association_mean_ms", "association_p95_ms", "first_mean_ms", "first_p95_ms")
    return dict(
        all_deliveries=dict(
            python=dict(overall=statistics(python.values()), per_video_round=grouped(python)),
            cpp=dict(overall=statistics(cpp.values()), per_video_round=grouped(cpp))),
        paired=dict(
            frames=len(common), source_key="video, round, source_frame",
            python=dict(overall=py_stats, per_video_round=grouped(py_paired)),
            cpp=dict(overall=cpp_stats, per_video_round=grouped(cpp_paired)),
            cpp_minus_python={metric: cpp_stats[metric] - py_stats[metric] for metric in metrics},
            per_frame_cpp_minus_python=statistics(paired_differences),
            python_unpaired=len(python) - len(common), cpp_unpaired=len(cpp) - len(common)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-log", type=Path, action="append", required=True)
    parser.add_argument("--cpp-log", type=Path, action="append", required=True)
    parser.add_argument("--python-fields", type=Path, required=True)
    parser.add_argument("--cpp-fields", type=Path, required=True)
    parser.add_argument("--timestamp-unit", choices=TO_MS, required=True)
    parser.add_argument("--association-unit", choices=TO_MS, required=True)
    parser.add_argument("--clock-description", required=True,
                        help="Actual common clock used by both MPP and first-publication timestamps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.clock_description.strip():
        parser.error("--clock-description must identify the timestamp clock")
    if args.out.exists():
        raise FileExistsError(args.out)
    py_fields, cpp_fields = read_fields(args.python_fields), read_fields(args.cpp_fields)
    python = read_group(args.python_log, py_fields, args.timestamp_unit, args.association_unit)
    cpp = read_group(args.cpp_log, cpp_fields, args.timestamp_unit, args.association_unit)
    result = compare(python, cpp)
    result.update(completed=True, units="ms", timestamp_clock=args.clock_description,
                  input_timestamp_unit=args.timestamp_unit, input_association_unit=args.association_unit,
                  python_logs=[str(path) for path in args.python_log],
                  cpp_logs=[str(path) for path in args.cpp_log],
                  python_fields=py_fields, cpp_fields=cpp_fields,
                  percentile="NumPy linear interpolation, applied separately to paired per-frame latencies")
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["paired"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
