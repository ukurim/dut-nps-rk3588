"""Tag production RKNN API calls around fixed, alternating E3 images and residuals."""
import argparse
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
IMPL = HERE.parent / 'impl'
sys.path[:0] = [str(IMPL), str(HERE.parent / 'nchw')]
from models import G0, LIB, WEIGHTS

HEADS = [f'{kind}_p{scale}' for scale in (2, 3, 4) for kind in ('reg', 'cls')]
API = ['mem_sync', 'inputs_set', 'run', 'outputs_get', 'outputs_release']


def instrument(stack, graph, graph_name, state):
    def wrapper(original, method):
        def call(*args):
            if state['frame'] < 0:
                return original(*args)
            name = method if method != 'mem_sync' else f'mem_sync_{args[2]}'
            scope = f"{state['arm']} {state['frame']} {graph_name} {name}"
            os.write(2, f'BRIDGE_MARK {scope} B\n'.encode())
            try:
                return original(*args)
            finally:
                os.write(2, f'BRIDGE_MARK {scope} E\n'.encode())
        return call

    for method in API:
        name = 'rknn_' + method
        stack.enter_context(patch.object(graph.lib, name, wrapper(getattr(graph.lib, name), method)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('candidate', choices=['nchw', 'native_fd'])
    args = parser.parse_args()
    fixtures = HERE.parents[1] / 'scheduler/lean_run'
    sources = [Path(LIB), WEIGHTS/'g0/late_front.rknn', WEIGHTS/'g0/late_back.rknn',
               fixtures/'inputs.npz', fixtures/'reference_heads.npz', Path(__file__),
               IMPL/'bridge.py' if args.candidate == 'native_fd' else HERE.parent/'nchw/input_format.py',
               HERE.parents[1]/'front_focus/cache/ioctl_args.so']
    manifest = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    rows = []
    with np.load(fixtures / 'inputs.npz') as z, np.load(fixtures / 'reference_heads.npz') as expected:
        with ExitStack() as owner:
            graphs = {}
            states = {}
            for arm in ('base', args.candidate):
                graph = owner.enter_context(closing(G0('sparse', 'dma')))
                if arm == 'native_fd':
                    from bridge import install
                    install(graph, arm)
                if arm == 'nchw':
                    from input_format import install
                    install(graph)
                states[arm] = {'arm': arm, 'frame': -1}
                instrument(owner, graph.front, 'front', states[arm])
                instrument(owner, graph.back, 'back', states[arm])
                graphs[arm] = graph
            for frame in range(-1, 4):
                i = frame % 4
                rgb, residual = z[f'rgb{i}'], z[f'res{i}']
                for arm in (graphs if i % 2 == 0 else reversed(list(graphs))):
                    graph = graphs[arm]
                    states[arm]['frame'] = frame
                    graph.input_pixels[:] = rgb
                    front = graph.front.run({'image': graph.input_pixels})
                    heads = graph.suffix(front, residual)
                    states[arm]['frame'] = -1
                    assert sorted(heads) == sorted(HEADS)
                    for k in HEADS:
                        arr, ref = heads[k], expected[f'{i}_{k}']
                        if arr.dtype != ref.dtype or arr.shape != ref.shape or not np.array_equal(arr, ref):
                            raise ValueError(f'Incorrect tensor at {arm}/{frame}/{k}')
                    if frame >= 0:
                        rows.append({'arm': arm, 'frame': frame, 'input': i,
                                     'heads': {k: hashlib.sha256(heads[k].tobytes()).hexdigest() for k in HEADS}})
    (args.out / 'checks.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
