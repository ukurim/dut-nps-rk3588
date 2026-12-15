# DUT INT8 前图与 LK 尾延迟

## INT8 前图 A/B

640×640 DUT G0 P345 E08。前图采用 W8A8，校准取 DUT 公开检测训练集的 64 张 RGB 图。后图与运动编码用 FP16。两种精度同码流各两轮，每轮 360 个同源帧，RK3588 NPU 起止频率 1 GHz。时延单位为 ms。

| 阶段 | 全 FP16 平均 / P95 | INT8 RGB 前图平均 / P95 |
| --- | ---: | ---: |
| 前图 `rknn_run` | 21.11 / 21.64 | 10.71 / 11.34 |
| P345 桥接 | 同一 DMA-BUF 直连 | 0.51 / 0.54 |
| MPP 进包到粗框 | 30.12 / 30.85 | 26.85 / 29.36 |

INT8 前图下，720 帧中 718 帧由 CPU GMC＋运动编码决定汇合时刻。前图结束后，等待运动分支的平均时间约 6.73 ms。A/B 的整链 P99 为 31.60 和 34.79 ms，四个无框源帧相同。无标注片段只能核对发布覆盖和检测行为，精度以正式验证集的 AP 和召回为准。[逐轮统计](../board/results/dut_g0_p345_e08/front_int8_ab/summary.json) · [训练校准清单](../board/results/dut_g0_p345_e08/front_int8_ab/calibration.json)

## 已抓到的 LK 慢帧

- 全 FP16 第 322 帧的 LK 跟点为 **20.75 ms**，同源对照约 **11.2 ms**。跟点分块累计 CPU 时间约 **21.4 ms**，尖峰的前三层由调用线程独自处理。调度探针给出 0 ms 可运行等待，81 个线程栈样本有 80 个落在 OpenCV 跟点代码。辅助线程未参与的具体原因待确认。
- INT8 第 119 帧的跟点为 **15.29 ms**，其中 **6.93 ms** 属于可运行但未获 CPU 的等待。仿射后的帧差线程还经历了一次独立等待。[精选分块和调度证据](../board/results/dut_g0_p345_e08/front_int8_ab/lk_tail/selected_lk_evidence.json)

常驻帧差线程把仿射就绪到帧差开算的最大值从 **6.69 降到 0.054 ms**。双线程 LK 小块队列在两侧都使用常驻帧差线程时将粗框 P99 从 **31.19 降到 29.33 ms**，原帧差派发条件下 **30.21 → 30.58 ms**。两组固定 100 帧核对的仿射、帧差、六头和框逐值一致。实时对照未遇到跟点超过 17 ms 的样本，两个改动保留为实验开关。[帧差派发 A/B](../board/results/dut_g0_p345_e08/front_int8_ab/lk_tail/residual_comparison.json) · [原帧差派发下的 LK 队列 A/B](../board/results/dut_g0_p345_e08/front_int8_ab/lk_tail/lk_queue_summary.json) · [常驻帧差下的 LK 队列 A/B](../board/results/dut_g0_p345_e08/front_int8_ab/lk_tail/lk_queue_worker_summary.json)
