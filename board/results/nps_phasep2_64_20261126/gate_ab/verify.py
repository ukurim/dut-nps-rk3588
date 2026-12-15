import ctypes as C
from contextlib import ExitStack
from pathlib import Path
import json
import cv2
import numpy as np
from gate_graph import HERE, open_gate_graph
from phase_graph import BUNDLE, open_graph
from nps_video import setup_motion, setup_frequencies
from motion import Motion, residual_canvas, rgb_canvas

def main():
    setup_motion('h264')
    image_files = sorted((BUNDLE/'example').glob('*.jpg'))
    motion = Motion('lk')
    with ExitStack() as stack:
        old = open_graph(stack,1,2)
        new = open_gate_graph(stack,1,2)
        records = []
        for p in image_files:
            bgr=cv2.imread(str(p))
            rgb=np.ascontiguousarray(bgr[:,:,::-1])
            _, geo=rgb_canvas(bgr)
            actual=np.rint(residual_canvas(motion.step(bgr),geo)*255).astype(np.uint8)
            pulse=np.zeros_like(actual)
            pulse[-1,-1]=1
            dense=np.random.default_rng(1813).integers(0,256,actual.shape,dtype=np.uint8)
            f1, f2 = old.prefix(rgb), new.prefix(rgb)
            for label,plane in [('dense',dense),('zero',np.zeros_like(actual)),('last_pixel_one',pulse),('video',actual)]:
                a,b=old.suffix(f1,plane),new.suffix(f2,plane)
                different={key:int(np.count_nonzero(a[key]!=b[key])) for key in a}
                gate=C.c_uint16.from_address(new.gate.contents.virt_addr).value
                assert gate==(0x3c00 if plane.any() else 0)
                same_pack=C.string_at(old.res_mem.contents.virt_addr,plane.size*2)==C.string_at(new.res_mem.contents.virt_addr,plane.size*2)
                records.append(dict(image=p.name,case=label,nonzero=int(np.count_nonzero(plane)),gate=int(bool(gate)),
                                    packed_equal=same_pack,six_head_differences=different))
        (HERE/'board_checks.json').write_text(json.dumps(dict(checks=records,frequency_hz=setup_frequencies()),indent=2)+'\n')
        assert all(r['packed_equal'] and not any(r['six_head_differences'].values()) for r in records),records
        print('Exact pack and six-head parity for',len(records),'cases')
if __name__=='__main__':main()
