# RK3588 无人机拦截视觉前端

在迅为 iTOP-RK3588 开发板（ARM64 Linux）上部署 640×640 无人机小目标检测。DUT G0 P345 E08 输出粗框，NPS PhaseP2 64 对当帧候选追加 R0 精修。两套链路均用板端 H.264 实时回放验证。

## DUT 多线程流水线与 NPU 三核调度

```mermaid
flowchart TD
    Input["H.264 视频"] --> MPP["MPP 硬解"]
    MPP -->|"NV12 DMA-BUF"| RGA["主线程 · 取帧与 RGA 转色"]
    RGA --> Slots["双槽 A/B · 原尺寸 RGB"]
    Slots --> Pack["前图线程 · NEON 写入预绑定输入"]
    Slots --> LK["运动线程 · 顺序执行 LK 配准与帧差"]
    Pack --> Front["Core 0 · RGB 前图"]
    LK --> Motion["后图线程 · Core 1 Motion Encode"]
    Front -->|"P3/P4/P5 共享 DMA-BUF"| Ready["后图线程 · 等待同帧特征就绪"]
    Motion -->|"运动特征共享 DMA-BUF"| Ready
    Ready --> P3["后图线程 · Core 1 P3 检测头"]
    Ready --> P45["辅助线程 · Core 2 P4/P5 检测头"]
    P3 --> Post["同步输出 · 稀疏 DFL · NMS"]
    P45 --> Post
    Post --> Output["粗框就绪 · 主线程按序取结果"]
```

**多线程分工**。主线程取帧并同步调用 RGA，再提交到运动、前图和后图三个常驻工作线程。运动线程按帧序更新 LK 状态，前图线程同时准备 RGB 并提交推理。后图线程通过 `Future` 等待同帧数据。每槽独立持有 RGB 缓冲、RKNN 上下文和张量，两帧可同时在途。主线程按提交顺序取结果，等检测和运动任务都完成后再复用对应槽位。[双槽与线程交接代码](board/results/dut_g0_p345_e08/replay_dut.py#L430)

**NPU 三核调度**。Core 0 执行 RGB 前图。帧差就绪后，后图线程可在 Core 1 提前执行运动编码。两路特征汇合后，后图线程在 Core 1 执行 P3，同时由辅助线程向 Core 2 提交 P4/P5。[检测头并行代码](board/results/dut_g0_p345_e08/partition_runtime.py#L41) · [异核重叠记录](board/results/dut_g0_p345_e08/OPTIMIZATION_REPORT.md)

C++ 双核入口同样把运动、前图和后图拆为三个常驻线程，用 `std::condition_variable` 等待任务、`std::future` 同步结果。[C++ 实现](board/results/dut_g0_p345_e08/dut_native.cpp#L499)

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
| DUT 单检测线程 → 前后图分线程与双槽，30 Hz | 平均检测排队 **33.97 → 0.51 ms**，发布帧数 **284/300 → 300/300** |
| DUT 双槽两核 → 三核拆分并提前编码，30 Hz | 粗框平均 **39.33 → 32.22 ms**，P95 **46.78 → 33.95 ms** |
| DUT 开流前预热工作线程，30 Hz | 粗框 P99 **66.29 → 33.10 ms** |
| DUT RGB 前图 FP16 → INT8，同码流 | 前图推理平均 **21.11 → 10.71 ms**，粗框平均 **30.12 → 26.85 ms**，粗框 P99 **31.60 → 34.79 ms** |
| NPS 常规读回 → 原生 P2 输出，745 个共同精修帧次 | 精修框平均 **45.21 → 38.63 ms**，P95 **63.75 → 44.54 ms** |

解码、排队、RGA、运动分支和 NPU 各段的计时，以及改造的源码和板测数据，见[延迟链路与改造报告](docs/LATENCY_PIPELINE.md)。

[DUT 源码](board/results/dut_g0_p345_e08) · [NPS 源码](board/results/nps_phasep2_64_20261126) · [板端复现](docs/REPRODUCE.md) · [来源与许可](docs/SOURCES.md)
