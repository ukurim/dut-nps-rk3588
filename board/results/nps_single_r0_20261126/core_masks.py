"""Open the verified NPS mixed-precision G0 with explicit front and back core masks."""
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
COST = HERE.parent / 'nps_lateboth64_cost_20261126'
sys.path.insert(0, str(COST))
import g0_pair

def open_nps_graph(stack, front_mask, back_mask):
    masks = {'g0_front_int8': front_mask, 'g0_back_fp16': back_mask}
    if any(mask not in (1, 2, 3) for mask in masks.values()):
        raise ValueError('NPS reserves core 2 for adapted R0; allowed G0 masks are 1, 2, 3')
    api = g0_pair.Part
    class MaskedPart(api):
        def __init__(self, path):
            super().__init__(path)
            try:
                self.applied_mask = masks[path.stem]
                self.mask_rc = self.lib.rknn_set_core_mask(self.ctx, self.applied_mask)
                if self.mask_rc != 0:
                    raise RuntimeError(f'{path.name}: mask {self.applied_mask} returned {self.mask_rc}')
            except BaseException:
                self.close()
                raise
    # Only construction uses this factory. Both contexts have their selected masks before I/O binding.
    with patch.object(g0_pair, 'Part', MaskedPart):
        return g0_pair.open_graph(stack, 'lateboth')
