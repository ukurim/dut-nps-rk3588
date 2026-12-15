"""Keep Board capture/RGA/LK policy intact, replace only the residual plane for Late-Both."""
from contextlib import contextmanager
import ctypes as C
import os
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

import numpy as np

from replay import Board, MotionTrace, Ready

HERE = Path(__file__).resolve().parent


class FullMotion:
    def __init__(self, overlap, fast=None, *, library=None):
        if fast is None:
            fast = os.environ.get('NPS_FULL_FAST_AFFINE') == '1'
        filename = 'full_motion_fast.so' if fast else 'full_motion.so'
        self.lib = lib = C.CDLL(str(library or HERE/filename))
        lib.nps_motion_error.restype = C.c_char_p
        lib.nps_motion_open.argtypes = [C.c_int]
        lib.nps_motion_open.restype = C.c_void_p
        lib.nps_motion_close.argtypes = [C.c_void_p]
        lib.nps_motion_close.restype = None
        lib.nps_motion_run.argtypes = [C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_size_t,
                                       C.c_void_p,C.c_void_p,C.POINTER(C.c_int64),Ready,C.POINTER(MotionTrace)]
        self.handle = lib.nps_motion_open(overlap)

    def step(self, rgb, early, traces):
        start = monotonic_ns()
        affine = np.empty((2,3),np.float64)
        plane = np.empty((640,640),np.uint8)
        gray_ready = C.c_int64()
        trace = MotionTrace()
        @Ready
        def ready():
            early.gray_ready = gray_ready.value
            early.set_result((affine,plane,start,monotonic_ns()))
        try:
            if not rgb.flags.c_contiguous or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
                raise ValueError('Expected contiguous native RGB')
            code = self.lib.nps_motion_run(self.handle,rgb.ctypes.data,*rgb.shape[:2],plane.nbytes,
                                           affine.ctypes.data,plane.ctypes.data,C.byref(gray_ready),ready,
                                           C.byref(trace) if traces is not None else None)
            if code:
                raise RuntimeError(self.lib.nps_motion_error().decode())
            if traces is not None:
                traces.append(trace)
        except BaseException as exc:
            if not early.done():
                early.set_exception(exc)
            raise
        return monotonic_ns()

    def close(self):
        self.lib.nps_motion_close(self.handle)


@contextmanager
def motion_variant(full_residual):
    """Use inside realtime_640. Set replay.run(profile_motion=True) to serialize row timestamps."""
    if not full_residual:
        yield
        return
    original_init, original_close = Board.__init__, Board.close

    def init(board, cv_threads=2, overlap_corners=False, lk_input='rgb', profile_motion=False,
             residual_kernel='opencv'):
        if lk_input!='rgb':
            raise ValueError('The native-resolution residual needs RGB-decoded input')
        # The inactive stock Motion object must not open the active worker's audit files.
        audits = {k:os.environ.pop(k) for k in ('LK87_FALLBACK_AUDIT','LK87_POINT_AUDIT','LK87_CORNER_AUDIT')
                  if k in os.environ}
        try:
            original_init(board,cv_threads,overlap_corners,lk_input,profile_motion,residual_kernel)
        finally:
            os.environ.update(audits)
        try:
            board.nps_motion = FullMotion(overlap_corners)
        except BaseException:
            original_close(board)
            raise

    def residual(board, rgb, early, sample=None):
        assert sample is None
        return board.nps_motion.step(rgb,early,board.motion_traces)

    def close(board):
        try:
            original_close(board)
        finally:
            board.nps_motion.close()

    with patch.object(Board,'__init__',init), patch.object(Board,'residual',residual), patch.object(Board,'close',close):
        yield
