import ctypes as C
from pathlib import Path

import cv2
import numpy as np

lib = C.CDLL(str(Path(__file__).with_name('pack.so')))
pack = lib.pack_integer_rgb
pack.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int]
pack.restype = None


def fused_prepare(graph, rgb, direct=False):
    h,w = rgb.shape[:2]
    scale = 640/max(w,h)
    rw,rh = [min(640,int(np.ceil(v*scale))) for v in (w,h)]
    x,y = (640-rw)//2,(640-rh)//2
    pixels = graph.input_pixels.view(np.uint8)
    if graph._padding_geometry != (rw,rh):
        pixels.fill(242)
        graph._padding_geometry = (rw,rh)
    region = pixels[0,y:y+rh,x:x+rw]
    factor = w//rw
    # OpenCV's very narrow rows can use a scalar kernel with different 2:1 rounding.
    if (factor in (1,2,3) and (factor!=2 or rw>=8) and (w,h)==(rw*factor,rh*factor)
            and rgb.dtype==np.uint8 and rgb.strides[1:]==(3,1)):
        pack(rgb.ctypes.data,rgb.strides[0],region.ctypes.data,region.strides[0],rw,rh,factor)
    else:
        scratch = graph.canvas[0,y:y+rh,x:x+rw]
        cv2.resize(rgb,(rw,rh),dst=scratch)
        np.bitwise_xor(scratch,128,out=region)
