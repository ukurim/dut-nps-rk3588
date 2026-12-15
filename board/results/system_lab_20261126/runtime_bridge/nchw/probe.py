"""Check logical NCHW submission against archived E3 heads, then time the rear graph."""
import argparse
import csv
import json
import sys
from contextlib import closing
from pathlib import Path
from time import monotonic_ns

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
ARCHIVE = LAB / 'scheduler/lean_run'
sys.path.insert(0, str(LAB.parent / 'g0_dual_r0_640'))
from models import G0
from input_format import install


def run(output):
    output.mkdir(parents=True)
    freq = Path('/sys/class/devfreq/fdab0000.npu/cur_freq')
    rows = []
    with closing(G0('sparse', 'dma')) as graph, np.load(ARCHIVE / 'inputs.npz') as inputs, np.load(ARCHIVE / 'reference_heads.npz') as golden:
        suffix = {'base': graph.suffix, 'nchw': install(graph).suffix}
        fixtures = []
        checks = []
        for index in range(4):
            graph.input_pixels[:] = inputs[f'rgb{index}']
            outputs = graph.front.run({'image': graph.input_pixels})
            fixture = ({name: value.copy() for name, value in outputs.items()}, inputs[f'res{index}'])
            fixtures.append(fixture)
            for kind, call in suffix.items():
                for name, value in call(*fixture).items():
                    reference = golden[f'{index}_{name}']
                    error = value.astype(np.int16) - reference
                    checks.append(dict(input=index, arm=kind, output=name, changed=int(np.count_nonzero(error)),
                                       max_abs=int(np.abs(error).max())))
        (output / 'checks.json').write_text(json.dumps(checks, indent=2) + '\n')
        if any(item['changed'] for item in checks):
            raise ValueError('Output differs from the archived E3 reference')
        for block, kind in enumerate(('base', 'nchw', 'nchw', 'base', 'nchw', 'base', 'base', 'nchw')):
            for step in range(20):
                fixture = fixtures[step % len(fixtures)]
                start = monotonic_ns()
                suffix[kind](*fixture)
                elapsed = (monotonic_ns() - start) / 1e6
                rows.append(dict(arm=kind, block=block, sample=step, input=step % 4,
                                 warmup=int(step < 4), suffix_ms=elapsed, frequency_hz=int(freq.read_text())))
    with (output / 'samples.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for arm in ('base', 'nchw'):
        values = [r['suffix_ms'] for r in rows if r['arm'] == arm and not r['warmup']]
        stats[arm] = dict(n=len(values), mean=np.mean(values), p50=np.percentile(values, 50),
                          p95=np.percentile(values, 95), p99=np.percentile(values, 99))
    (output / 'summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
