"""Compare complete G0 tensors on the actual board's RGB output, including letterbox padding."""
import hashlib
import json
from contextlib import closing
from types import SimpleNamespace

from run_panel import OUT, TRACKER, WINDOWS, realtime_640, replay
from prepare import fused_prepare


def main():
    np = replay.np
    replay.cv2.setNumThreads(4)
    baseline = SimpleNamespace(canvas=np.empty((1,640,640,3),np.uint8),
                               input_pixels=np.empty((1,640,640,3),np.int8),_padding_geometry=None)
    checks = {}
    with realtime_640([]), closing(replay.G0('sparse','dma')) as graph:
        for clip,n in WINDOWS.items():
            path = TRACKER/'risk_ablation/video'/('UAVSwarm-'+clip+'.mp4')
            digest = hashlib.sha256()
            with closing(replay.Board(cv_threads=4)) as board:
                board.call('mot_start_window',board.capture,bytes(path),n,0)
                for i in range(n):
                    rgb,stamps = board.pull(i%3)
                    assert round(stamps[0]*30/1e9)==i
                    replay.G0.prepare_rgb(baseline,rgb)
                    fused_prepare(graph,rgb)
                    if not np.array_equal(graph.input_pixels,baseline.input_pixels):
                        raise AssertionError(f'G0 RGB tensor differs: {clip}, source frame {i+1}')
                    digest.update(graph.input_pixels)
                checks[clip] = dict(checked=n,height=rgb.shape[0],width=rgb.shape[1],
                                    tensor_sha256=digest.hexdigest(),different_bytes=0)
    (OUT/'board_pixels.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    main()
