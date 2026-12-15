"""Sample process-aggregate CPU counters and board sensors against CLOCK_MONOTONIC."""
import csv
import os
import re
import threading
from pathlib import Path
from time import monotonic_ns

def sample_until(stop, path):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    zones = {p.parent: p.read_text().strip() for p in Path('/sys/class/thermal').glob('thermal_zone*/type')}
    temp = next((p/'temp' for p,n in zones.items() if 'npu' in n), None)
    board = Path('/sys/class/devfreq/fdab0000.npu/cur_freq')
    load = Path('/sys/kernel/debug/rknpu/load')
    with path.open('w') as f:
        writer = csv.writer(f)
        writer.writerow(('ns','cpu_ticks','rss_kib','core0_pct','core1_pct','core2_pct','npu_hz','npu_temp_mC'))
        while not stop.is_set():
            fields = Path('/proc/self/stat').read_text().split(') ')[1].split()
            loads = re.findall(r'Core\d:\s*(\d+)%',load.read_text()) if load.exists() else []
            writer.writerow([monotonic_ns(),int(fields[11])+int(fields[12]),int(fields[21])*os.sysconf('SC_PAGE_SIZE')//1024,
                             *(loads if len(loads)==3 else ['']*3),board.read_text().strip(),temp.read_text().strip() if temp else ''])
            stop.wait(.10)

class Sample:
    def __init__(self,path):
        self.stop=threading.Event()
        self.worker=threading.Thread(target=sample_until,args=(self.stop,path))
    def __enter__(self):
        self.worker.start()
    def __exit__(self,*exc):
        self.stop.set()
        self.worker.join()
