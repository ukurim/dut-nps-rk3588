import json
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
from prepare import fused_prepare

rng = np.random.default_rng(907)
graph = SimpleNamespace(canvas=np.empty((1,640,640,3),np.uint8),
                        input_pixels=np.empty((1,640,640,3),np.int8),_padding_geometry=None)
sizes = [(1920,1080),(1280,624),(640,296),(448,272),(1080,1920),(722,1280),
         (481,640),(637,640),(795,1920),(2,2),(367,641),(640,640),(1920,1080),
         (2,1280),(10,1280),(14,1280),(16,1280)]
count = 0
for n in range(3):
    for w,h in sizes:
        buf = rng.integers(0,256,(h,w+9,3),dtype=np.uint8)
        rgb = buf[:,2:w+2] if n!=2 else np.ascontiguousarray(buf[:,2:w+2])
        rw,rh = [min(640,int(np.ceil(v*(640/max(w,h))))) for v in (w,h)]
        left,top = (640-rw)//2,(640-rh)//2
        ref = np.full((640,640,3),114,np.uint8)
        ref[top:top+rh,left:left+rw] = cv2.resize(rgb,(rw,rh))
        fused_prepare(graph,rgb)
        np.testing.assert_array_equal(ref^128,graph.input_pixels[0].view(np.uint8))
        count += 1
Path(__file__).with_name('pixel_check.json').write_text(json.dumps(dict(cases=count,
    channels_per_tensor=640*640*3,mismatches=0,shapes=sizes,opencv=cv2.__version__),indent=2)+'\n')
print(count,'tensors match exactly')
