# RK3588 无人机拦截视觉前端

在迅为 iTOP-RK3588 开发板（ARM64 Linux）上部署 DUT 和 NPS 两套 640×640 无人机小目标检测链路，使用 H.264 视频回放验证板端出框延迟。

## DMA-BUF 零拷贝链路

- **解码到预处理**。MPP 硬解输出 NV12 DMA-BUF，RGA 直接导入 fd 转色。NEON 将缩放后的 RGB 直接写入预绑定的 RKNN 输入缓冲。
- **NPU 子图间**。双槽管理在途帧，子图通过 DMA-BUF 共享中间特征，省去整块特征复制。CPU 稀疏 LK 配准与 RGB 前图并行。

## 板端延迟

| 测试 | 平均 | P95 |
| --- | ---: | ---: |
| DUT 三核 FP16 粗框，720p H.264 @ 25 Hz，输出 100/100 帧。[板测](board/results/dut_g0_p345_e08/OPTIMIZATION_REPORT.md) | **31.12 ms** | **32.68 ms** |
| NPS PhaseP2 + R0 精修框，三段 H.264 各四轮。[板测](board/results/nps_phasep2_64_20261126/REPORT.md) | **38.63 ms** | **44.54 ms** |

延迟从 MPP 收到压缩帧起算，粗框计到 NMS 出框，精修框计到本帧 R0 出框。另一次 DUT 同码流 A/B 中，INT8 前图平均推理耗时从 **21.11 ms 降到 10.71 ms**。[INT8 对照](docs/DUT_INT8_LK.md)

[DUT 源码](board/results/dut_g0_p345_e08) · [NPS 源码](board/results/nps_phasep2_64_20261126) · [板端复现](docs/REPRODUCE.md) · [来源与许可](docs/SOURCES.md)
