"""In-process bindings for the 640 G0 improved BoT-SORT. No tracker subprocess."""
import ctypes as C
from pathlib import Path

import numpy as np


ROW = np.dtype([('row','i4'), ('raw_id','i4'), ('id','i4'), ('score','f4'),
                ('xywh','f8',(4,))], align=True)


class Info(C.Structure):
    _fields_ = [('matrix', C.c_double*9), ('cpd_ms', C.c_double),
                ('bot_ms', C.c_double), ('identity_ms', C.c_double),
                ('cpd_accepted', C.c_int32), ('fields', C.c_int32),
                ('changed_high', C.c_int32), ('changed_low', C.c_int32)]


class Tracker:
    """Create one instance per video. row refers to boxes[row] on this call."""
    def __init__(self, library=None):
        path = Path(library) if library else Path(__file__).with_name('libmot640.so')
        self.lib = C.CDLL(str(path.resolve()))
        self.lib.mot640_create.argtypes = []
        self.lib.mot640_create.restype = C.c_void_p
        self.lib.mot640_destroy.argtypes = [C.c_void_p]
        self.lib.mot640_destroy.restype = None
        self.lib.mot640_error.argtypes = []
        self.lib.mot640_error.restype = C.c_char_p
        self.lib.mot640_step.argtypes = [C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,
                                         C.c_void_p,C.c_int,C.POINTER(Info)]
        self.lib.mot640_step.restype = C.c_int
        self.ctx = self.lib.mot640_create()
        if not self.ctx:
            raise RuntimeError(self.lib.mot640_error().decode())
        self.buffer = np.empty(300, dtype=ROW)

    def step(self, boxes, lk_matrix):
        boxes = np.ascontiguousarray(boxes, dtype=np.float32)
        matrix = np.ascontiguousarray(lk_matrix, dtype=np.float64)
        if boxes.ndim != 2 or boxes.shape[1] != 6 or len(boxes) > len(self.buffer):
            raise ValueError('Expected up to 300 detector rows in xyxy,score,class order')
        if matrix.shape != (3,3):
            raise ValueError('Expected the same previous-to-current 3x3 LK used by G0')
        info = Info()
        n = self.lib.mot640_step(self.ctx, boxes.ctypes.data, len(boxes), matrix.ctypes.data,
                                 self.buffer.ctypes.data, len(self.buffer), C.byref(info))
        if n < 0:
            raise RuntimeError(self.lib.mot640_error().decode())
        return self.buffer[:n].copy(), info

    def close(self):
        if self.ctx:
            self.lib.mot640_destroy(self.ctx)
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, 'ctx', None):
            self.close()


class StreamingTracker(Tracker):
    """Board runtime with distinct skipped-tick and observed-empty-frame semantics."""
    def __init__(self):
        super().__init__(Path(__file__).with_name('libmot640_stream.so'))
        self.lib.mot640_skip.argtypes = [C.c_void_p, C.c_int]
        self.lib.mot640_skip.restype = C.c_int
        self.lib.mot640_details.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
        self.lib.mot640_details.restype = C.c_char_p

    def skip(self, ticks):
        if self.lib.mot640_skip(self.ctx, ticks) < 0:
            raise RuntimeError(self.lib.mot640_error().decode())

    def details(self):
        events = C.c_int()
        reason = self.lib.mot640_details(self.ctx, C.byref(events))
        return reason.decode(), events.value
