"""Compare the shipped two-frame LK example with the RK3588 PC simulation."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='JSONL from detect.py on the bundled example')
    args = parser.parse_args()
    reference = json.loads((root/'example_reference.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in args.output.read_text(encoding='utf-8').splitlines()]
    if [r['source'] for r in rows] != reference['input_files']:
        raise ValueError('Expected both bundled frames in their original order')
    measured = rows[-1]
    expected = reference['detections']
    if len(measured['detections']) != len(expected) or not expected:
        raise ValueError(f"Expected {len(expected)} positive detections on {measured['source']}, got {len(measured['detections'])}")
    results = []
    for actual, target in zip(measured['detections'], expected):
        error = float(np.max(np.abs(np.array(actual['xyxy']) - target['xyxy'])))
        score_error = abs(actual['score'] - target['score'])
        results.append(dict(max_native_px=error, score_abs=score_error))
        if actual['class_id'] != target['class_id'] or error > reference['max_native_px'] or score_error > reference['max_score_abs']:
            raise ValueError(f"Board output differs from the host simulator: {results[-1]}")
    print(json.dumps(dict(frame=measured['source'], boxes=len(expected), differences=results, passed=True), indent=2))


if __name__ == '__main__':
    main()
