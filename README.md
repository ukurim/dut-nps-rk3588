# RK3588 无人机拦截视觉前端

在迅为 iTOP-RK3588 开发板（ARM64 Linux）上部署 640×640 无人机小目标检测。DUT G0 P345 E08 输出粗框，NPS PhaseP2 64 对当帧候选追加 R0 精修。两套链路均用板端 H.264 实时回放验证。

## DUT 三核调度与双槽流水线

```mermaid
flowchart TD
    Input["H.264 视频"] --> MPP["MPP 硬解"]
    MPP -->|"NV12 DMA-BUF"| RGA["RGA 转色"]
    RGA --> Slots["双槽 A/B · 原尺寸 RGB"]
    Slots --> Pack["NEON 缩放并写入预绑定输入"]
    Slots --> LK["CPU · 稀疏 LK 配准与帧差"]
    Pack --> Front["Core 0 · RGB 前图"]
    LK --> Motion["Core 1 · Motion Encode"]
    Front -->|"P3/P4/P5 共享 DMA-BUF"| Ready["同帧 RGB 与运动特征就绪"]
    Motion -->|"运动特征共享 DMA-BUF"| Ready
    Ready --> P3["Core 1 · P3 检测头"]
    Ready --> P45["Core 2 · P4/P5 检测头"]
    P3 --> Post["同步输出 · 稀疏 DFL · NMS"]
    P45 --> Post
    Post --> Output["粗框就绪"]
```

**三核调度**。Core 0 跑 RGB 前图。CPU 帧差就绪后，Core 1 可提前执行运动编码，与 RGB 前图重叠。两路特征就绪后，Core 1 跑 P3，Core 2 并行跑 P4/P5。每槽持有独立的 RKNN 上下文和缓冲区，允许相邻帧重叠执行。[调度代码](board/results/dut_g0_p345_e08/partition_runtime.py) · [异核重叠记录](board/results/dut_g0_p345_e08/OPTIMIZATION_REPORT.md)

NPS 的三核分工是 Core 0 跑 INT8 RGB 前图，Core 1 跑 P2 运动融合后图，Core 2 对当帧候选运行 R0 骨干。[NPS 流水线图与逐段计时](docs/LATENCY_PIPELINE.md#nps--phasep2-64单-r0)

## DMA-BUF 零拷贝链路

- **MPP → RGA**。RGA 直接导入解码帧的 NV12 DMA-BUF fd。转色后，NEON 将缩放和补边结果直接写入预绑定的 RKNN 输入缓冲。
- **RKNN 子图间**。DUT FP16 的前后图共享特征缓冲区，省去整块中间张量复制。固定 100 帧核对了生产者与消费者的设备号、inode、offset 和有效区字节。[缓冲核对](board/results/dut_g0_p345_e08/OPTIMIZATION_REPORT.md)
- **NPS 后图输出**。绑定原生 P2 输出，CPU 同步后只整理候选位置的回归数据。固定 360 帧验证了六个输出头以及 216 个精修框一致。[NPS 输出改造](board/results/nps_phasep2_64_20261126/REPORT.md)

## 板端延迟

| 测试 | 平均 | P95 |
| --- | ---: | ---: |
| DUT 三核 FP16 粗框，720p H.264 @ 25 Hz，输出 100/100 帧。[板测](board/results/dut_g0_p345_e08/OPTIMIZATION_REPORT.md) | **31.12 ms** | **32.68 ms** |
| NPS PhaseP2 + R0 精修框，三段 H.264 各四轮。[板测](board/results/nps_phasep2_64_20261126/REPORT.md) | **38.63 ms** | **44.54 ms** |

延迟从 MPP 收到压缩帧起算，粗框计到 NMS 出框，精修框计到本帧 R0 出框。

| 改造 | 同组板测结果 |
| --- | --- |
| DUT 双槽两核 → 三核拆分并提前编码，30 Hz | 粗框平均 **39.33 → 32.22 ms**，P95 **46.78 → 33.95 ms** |
| DUT 开流前预热工作线程，30 Hz | 粗框 P99 **66.29 → 33.10 ms** |
| DUT RGB 前图 FP16 → INT8，同码流 | 前图推理平均 **21.11 → 10.71 ms**，粗框平均 **30.12 → 26.85 ms**，粗框 P99 **31.60 → 34.79 ms** |
| NPS 常规读回 → 原生 P2 输出，745 个共同精修帧次 | 精修框平均 **45.21 → 38.63 ms**，P95 **63.75 → 44.54 ms** |

解码、排队、RGA、运动分支和 NPU 各段的计时，以及改造的源码和板测数据，见[延迟链路与改造报告](docs/LATENCY_PIPELINE.md)。

[DUT 源码](board/results/dut_g0_p345_e08) · [NPS 源码](board/results/nps_phasep2_64_20261126) · [板端复现](docs/REPRODUCE.md) · [来源与许可](docs/SOURCES.md)
