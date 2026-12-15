# RK3588 无人机小目标检测部署

在迅为 iTOP-RK3588 开发板（ARM64 Linux）上部署 DUT 和 NPS 两套 640×640 小目标检测链路，用 H.264 视频回放测试从硬解进包到检测出框的延迟。

## 实现重点

- **视频链路**：MPP 硬解，RGA 转色，CPU 用稀疏 LK 做帧间配准并生成帧差，RKNN 执行检测，最后经 NMS 输出检测框。
- **并行与内存**：将 RGB 前图、运动编码和检测头拆到 NPU 三核，用双槽复用缓冲区，通过 DMA-BUF 在子图间传递特征。NPS 绑定 RKNN 原生输出，只读取候选位置的回归数据，再做 R0 精修。

## 板端延迟

| 测试 | 结果 |
| --- | --- |
| DUT 三核 FP16，720p H.264、25 Hz | 粗框平均 **31.12 ms**，P95 **32.68 ms**，P99 **34.79 ms**，输出 100/100 帧。[记录](board/results/dut_g0_p345_e08/OPTIMIZATION_REPORT.md) |
| DUT RGB 前图 INT8，FP16 / INT8 同码流 A/B | 前图推理平均 **21.11 → 10.71 ms**，粗框平均 **30.12 → 26.85 ms**，粗框 P99 **31.60 → 34.79 ms**。[记录](docs/DUT_INT8_LK.md) |
| NPS PhaseP2 + R0，三段 H.264 各四轮，常规 / 原生输出 A/B | 精修框平均 **45.21 → 38.63 ms**，P95 **63.75 → 44.54 ms**。[记录](board/results/nps_phasep2_64_20261126/REPORT.md) |

延迟从 MPP 收到压缩帧起算，粗框计到 NMS 出框，精修框计到本帧 R0 出框。INT8 加快了 RGB 分支，CPU 配准与运动编码成了多数帧的等待点。

[DUT 源码](board/results/dut_g0_p345_e08) · [NPS 源码](board/results/nps_phasep2_64_20261126) · [板端复现](docs/REPRODUCE.md) · [来源与许可](docs/SOURCES.md)
