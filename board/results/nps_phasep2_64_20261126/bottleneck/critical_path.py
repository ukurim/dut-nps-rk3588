"""Attribute end-to-end wall time on the same population of PhaseP2 frames."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
STAGES = (
    "decode_mpp_ms", "queue_to_pull_ms", "rga_ms", "rgb_front_ms", "rear_queue_ms",
    "wait_residual_ms", "bridge_and_back_ms", "decode_ms", "r0_queue_and_service_ms",
)
DETAILS = (
    "mpp_to_coarse_ms", "mpp_to_final_ms", "front_run_ms", "back_run_ms", "r0_queue_ms",
    "motion_ms", "gray_ready_ms", "lk_after_gray_ms", "residual_ms", "diff_mask_ms",
    "blur_ms", "resize_ms", "motion_start_delay_ms", "time_until_motion_ready_ms",
    "join_dispatch_ms", "previous_coarse_still_busy_ms",
)


def describe(rows):
    stats = {}
    for name in STAGES + DETAILS:
        v = sorted(row[name] for row in rows)
        qi = (len(v)-1)*0.95
        i = int(qi)
        stats[name] = {"mean": mean(v), "p95": v[i] + (v[min(i+1,len(v)-1)]-v[i])*(qi-i)}
    return {"frames": len(rows), "stages": stats, "clips": dict(Counter(r["clip"] for r in rows))}


def main():
    all_rows = []
    for run in (1, 2):
        for clip in (1, 4, 15):
            path = HERE.parent / "raw" / f"live{run}_{clip}_coverage_phase" / "live_1_1_2.json"
            data = json.loads(path.read_text())
            assert data["stats"]["frequency_hz"] == [10**9, 10**9]
            assert (data["front_mask"],data["back_mask"],data["r0_mask"],data["cross_inflight"]) == (1,2,4,2)
            previous_coarse = 0
            for row in data["frames"]:
                rear = row["rear_worker"]
                ready = row["lk_end"]
                front = row["front_end"]
                row.update(
                    clip=clip, run=run,
                    gray_ready_ms=(row["gray_ready"]-row["lk_start"])/1e6,
                    motion_start_delay_ms=(row["lk_start"]-row["rgb_start"])/1e6,
                    time_until_motion_ready_ms=max(0,ready-rear)/1e6,
                    join_dispatch_ms=(row["join"]-max(rear,ready))/1e6,
                    previous_coarse_still_busy_ms=max(0,min(previous_coarse,rear)-front)/1e6,
                )
                assert row["join_dispatch_ms"] >= 0
                assert abs(sum(row[k] for k in STAGES)-row["mpp_to_final_ms"]) < 0.00001
                previous_coarse = row["coarse"]
                all_rows.append(row)
    positive = [row for row in all_rows if row["r0_boxes"]]
    tail = sorted(positive,key=lambda row: -row["mpp_to_final_ms"])[:math.ceil(len(positive)*0.05)]
    result = {k: describe(v) for k,v in [("published",all_rows),("refined",positive),("slowest_refined",tail)]}
    export = ("clip","run","frame","r0_boxes")+STAGES+DETAILS
    result["slowest_frames"] = [{k:row[k] for k in export} for row in tail]
    (HERE/"critical_path.json").write_text(json.dumps(result,indent=2)+"\n")
    for key in STAGES+DETAILS:
        print(key,*(round(result[group]["stages"][key]["mean"],2) for group in ("published","refined","slowest_refined")))
    print("Slowest refined frames by clip",result["slowest_refined"]["clips"])

if __name__=="__main__":
    main()
