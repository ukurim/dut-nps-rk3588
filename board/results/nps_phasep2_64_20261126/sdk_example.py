"""Use the packaged sample CLI with the same vendor runtime as the production capture."""
from pathlib import Path
import sys
import runpy
from unittest.mock import patch
from rknnlite.api.rknn_runtime import RKNNRuntime

here=Path(__file__).resolve().parent
root=here.parents[2]
bundle=root/'RK3588_NPS_PhaseP2_64_AdaptedR0_20261126'
vendor=root/'board/vendor_runtime/librknnrt.so'
sys.path.insert(0,str(bundle))
sys.argv=[str(bundle/'detect.py'),'--input',str(bundle/'example'),'--output',str(here/'sdk_verified.jsonl'),'--r0-workers','1']
with patch.object(RKNNRuntime,'_get_rknn_api_lib_path',lambda self:str(vendor)):
    runpy.run_path(sys.argv[0],run_name='__main__')
