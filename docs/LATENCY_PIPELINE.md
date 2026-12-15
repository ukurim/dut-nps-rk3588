# DUT 与 NPS 的延迟链路分析与改造

## 计时口径

起点是压缩帧进入 MPP 解码元素，粗框终点是 DFL 解码和 NMS 完成，NPS 精修终点是本帧 R0 框在内存中就绪。按源 PTS 核对输入、发布帧和实际运动前驱帧。端到端 P95/P99 直接从逐帧起止时间计算。流程中有并行，阶段均值和分位数各自计算。本文所列各组板测的 NPU 窗口起止读数均为 1 GHz。[DUT 计时入口](../board/results/dut_g0_p345_e08/replay_dut.py#L374) · [NPS 时间戳](../board/results/nps_single_r0_20261126/nps_video.py#L52)

## DUT · G0 P345 E08

```mermaid
flowchart LR
    A[H.264 进包] --> B[MPP 硬解]
    B -->|NV12 DMA-BUF| C[最新帧与同步 RGA 转色]
    C --> D[双槽原尺寸 RGB]
    D --> E[NEON 准备 640 RGB]
    E --> F[核 0 · RGB 前图]
    D --> G[CPU · 有序 LK 与原图配准帧差]
    G --> H[核 1 · 运动 Encode]
    F --> I[同帧 RGB 与运动特征就绪]
    H --> I
    I --> J[核 1 · P3 检测头]
    I --> K[核 2 · P4/P5 检测头]
    J --> L[原生输出同步、稀疏 DFL、NMS]
    K --> L
    L --> M[粗框就绪]
```

每个槽有独立的 RKNN 上下文、张量和 RGB 缓冲。FP16 P345 前后图共享同一 DMA-BUF，INT8 前图实验将原生 C16 特征反量化并转排到 FP16 C8。运动编码可在帧差就绪后提前跑，两个后图头各自等同帧 RGB 特征和运动特征。处理中的上一帧仍持有自己的槽，槽释放后再取当时最新的解码帧。[双槽与取帧](../board/results/dut_g0_p345_e08/replay_dut.py#L430) · [原生特征共享](../board/results/dut_g0_p345_e08/replay_dut.py#L165) · [三核调度](../board/results/dut_g0_p345_e08/partition_runtime.py#L12)

### 实测拆账

左列为默认 FP16 入口在 720p、25 Hz H.264 的 **100 帧**部署检查。右列是另一段 720p、约 29 Hz H.264 的 INT8 前图实验，每组两轮，共 **720 帧次**，与其全 FP16 对照逐帧对齐。左、右列用于查看各自的量级和关键路径，同码流量化收益见下文。单位为 ms。

| 阶段 | DUT 默认 FP16 平均 / P95 | DUT INT8 前图实验平均 / P95 |
| --- | ---: | ---: |
| MPP 进包到出帧 | 1.01 / 1.24 | 1.10 / 1.20 |
| MPP 出帧到应用取帧 | 0.03 / 0.03 | 0.03 / 0.04 |
| RGA 转色区间 | 0.84 / 0.86 | 0.85 / 0.94 |
| RGB 输入准备 | 0.99 / 2.66 | 0.51 / 0.61 |
| RGB 前图 `rknn_run` | 21.83 / 22.61 | 10.71 / 11.34 |
| CPU GMC 到帧差就绪，与前图并行 | 10.59 / 18.46 | 13.70 / 15.85 |
| 帧差打包 | 0.64 / 0.69 | 0.55 / 0.60 |
| Motion Encode，可与前图并行 | 4.12 / 4.24 | 3.71 / 4.06 |
| 前图完成后到两路汇合 | 0.08 / 0.06 | 6.74 / 9.02 |
| P3 `rknn_run` | 5.55 / 5.57 | 5.65 / 6.67 |
| P4/P5 `rknn_run`，与 P3 并行 | 3.56 / 3.59 | 3.65 / 4.35 |
| 原生输出同步 | 0.06 / 0.06 | 0.05 / 0.06 |
| DFL＋NMS | 0.28 / 0.29 | 0.29 / 0.33 |
| **MPP 进包到粗框** | **31.12 / 32.68** | **26.85 / 29.36** |

FP16 入口的 P99 为 **34.79 ms**。INT8 同码流 A/B 的 FP16 → INT8 前图推理为 **21.11 → 10.71 ms**，反量化转排另计 **0.51 ms**。整链平均 **30.12 → 26.85 ms**，P99 **31.60 → 34.79 ms**。INT8 组 **718/720** 帧由运动分支决定汇合时刻。量化仍是实验路径，AP 与召回需用带标注的验证集评估。[默认入口逐帧记录](../board/results/dut_g0_p345_e08/optimization_long_warm/deployment_smoke_25hz.json) · [INT8 同码流 A/B](../board/results/dut_g0_p345_e08/front_int8_ab/summary.json) · [INT8 桥接实现](../board/results/dut_g0_p345_e08/front_int8_ab/replay_front_ab.py)

### 工程改造与实测收益

| 改造 | 同组板测与状态 | 代码与记录 |
| --- | --- | --- |
| 将输入换成无 B 帧的低延迟 H.264 | 同片源的解码平均 **43.12 → 1.06 ms**，当轮粗框平均 **84.41 → 38.87 ms**。原 MPEG-4 Part 2 的 HAL 已完成，仍要等后续码流包才交付到显示队列。H.264 转码用于延迟对照。 | [解码报告](../board/results/dut_g0_p345_e08/decode_probe/REPORT.md) · [板测数据](../board/results/dut_g0_p345_e08/decode_probe/summary.json) |
| 融合 RGB 输入、绑定原生输出和稀疏 DFL | 三项单独测试，RGB 准备 **1.73 → 0.84 ms**，输出读回 **0.717 → 0.067 ms**，DFL＋NMS **0.865 → 0.310 ms**。现役入口启用这三项。 | [NEON 与 DFL](../board/results/dut_g0_p345_e08/dut_kernels.cpp) · [运行配置](../board/results/dut_g0_p345_e08/run_low_latency.sh) |
| 单检测 worker 改为双槽跨帧 | 30 Hz、同一组合优化下，发布 **284/300 → 300/300**，检测排队均值 **33.97 → 0.51 ms**。三槽压力实验提高了排队与 DMA 内存占用，保留双槽。 | [流水线代码](../board/results/dut_g0_p345_e08/replay_dut.py#L430) · [实验报告](../board/results/dut_g0_p345_e08/OPTIMIZATION_REPORT.md) |
| 两核原后图改为三核拆分、提前 Encode | 同期 30 Hz 双槽 A/B，MPP 到粗框平均/P95 **39.33/46.78 → 32.22/33.95 ms**。三核预热版用于低延迟入口，双核 C++ 保留给内存优先的部署。 | [模型切分](../board/results/dut_g0_p345_e08/split_rear.py) · [C++ 双核入口](../board/results/dut_g0_p345_e08/run_native.sh) |
| 按实际槽和工作线程预热 | 30 Hz 四轮 A/B，P99 **66.29 → 33.10 ms**，额外开流前耗时 **151.3 ms**。这部分冷启动开销单独记录。 | [预热代码](../board/results/dut_g0_p345_e08/replay_dut.py#L448) · [异核重叠时间线](../board/results/dut_g0_p345_e08/optimization_trace_partition_timeline.json) |
| 诊断 LK 与帧差尾部 | 全 FP16 的一帧跟点从同源约 **11.2 ms** 升到 **20.75 ms**，前三层由调用线程独自执行，累计计算 CPU 时间约 21.4 ms。另一 INT8 慢帧实测 **6.93 ms** 处于可运行等 CPU。常驻帧差工作线程和 LK 小块队列保留在实验入口。 | [LK 拆解与优化 A/B](DUT_INT8_LK.md) |

固定 100 帧中，已验证改造路径的仿射矩阵、配准帧差和六头一致。C++ 稀疏 DFL 的框坐标最大差 **0.000023 px**。码流变化、模型换代和权重量化各有独立口径。[固定帧校验](../board/results/dut_g0_p345_e08/validation_optimization.json) · [各阶段汇总](../board/results/dut_g0_p345_e08/optimization_summary.json)

## NPS · PhaseP2 64＋单 R0

```mermaid
flowchart LR
    A[H.264 进包] --> B[MPP → NV12 DMA-BUF → RGA]
    B --> C[双槽原尺寸 RGB]
    C --> D[核 0 · INT8 RGB 前图]
    C --> E[CPU · LK、仿射、原图配准帧差]
    D -->|P2 INT8 转 FP16| F[核 1 · P2 运动融合后图]
    E -->|640 帧差与非零标量| F
    D -->|P3/P4 检测输出| G[六头解码与 NMS]
    F -->|P2 原生输出同步与稀疏读取| G
    G --> H[粗框就绪]
    H --> I[有候选时裁剪本帧原图]
    I --> J[核 2 · 单 R0 FP16 骨干]
    J --> K[CPU · ROIAlign 与回归头]
    K --> L[本帧精修框就绪]
```

同帧后图依赖前图 P2 与 CPU 帧差。RGB 前图和 P2 后图分核，使不同帧的前后图可以重叠。R0 只处理当帧候选，CPU 裁剪和回归，核 2 逐框跑 batch 1 骨干。[跨帧调度](../board/results/nps_single_r0_20261126/cross_pipeline.py) · [PhaseP2 图接口](../board/results/nps_phasep2_64_20261126/phase_graph.py) · [R0 实现](../board/results/nps_single_r0_20261126/nps_sample.py)

### 实测拆账

Clip_1、4、15 各前 120 帧、四轮交错 A/B，每臂输入 **1,440 帧次**。下表使用两臂都执行本帧 R0 的 **745 个同源帧次**。两臂都使用已外移的非零门控，比较 RKNN 常规输出读回与原生 P2 输出绑定。单位为 ms。

| 阶段 | 常规读取平均 / P95 | 原生输出平均 / P95 |
| --- | ---: | ---: |
| MPP 解码 | 2.16 / 2.90 | 2.13 / 2.87 |
| 出帧到应用取帧 | 0.50 / 0.34 | 0.13 / 0.06 |
| RGA 转色及应用交接 | 1.67 / 1.82 | 1.55 / 1.84 |
| RGB 前图整段 | 16.48 / 18.34 | 16.06 / 17.12 |
| 并行 CPU GMC 到帧差就绪 | 18.86 / 23.64 | 16.97 / 19.53 |
| 后图线程排队 | 0.76 / 1.57 | 0.39 / 0.31 |
| 后图线程接手后等待帧差 | 2.90 / 6.83 | 1.27 / 3.53 |
| 后图 `rknn_run` | 13.55 / 15.00 | 12.81 / 13.58 |
| 后图调用以外的输入衔接、输出和同步 | 3.87 / 4.81 | 1.17 / 1.26 |
| DFL 解码与 NMS | 0.88 / 1.02 | 0.77 / 0.98 |
| **MPP 进包到粗框** | **42.77 / 61.78** | **36.29 / 40.65** |
| 粗框到本帧 R0 框，含排队 | 2.44 / 3.95 | 2.34 / 3.87 |
| **MPP 进包到本帧 R0 框** | **45.21 / 63.75** | **38.63 / 44.54** |

同组精修 P99 从 **85.42 降到 60.62 ms**，发布覆盖从 **1,435/1,440 增到 1,439/1,440**。后图衔接与读取减少的平均 **2.70 ms** 可独立拆账，端到端差值同时包含流水线等待和并发阶段的变化。推荐配置平均的 GMC 里，灰度就绪到仿射约 **8.20 ms**，帧差运算约 **7.05 ms**。R0 平均裁剪 **0.31 ms**、骨干 **1.05 ms**、CPU 头 **0.74 ms**，排队平均 **0.11 ms**。[配对板测和慢帧](../board/results/nps_phasep2_64_20261126/rear_io/clean_summary.json) · [同一批帧的解码、转色、后处理和 R0 复算](../board/results/nps_phasep2_64_20261126/rear_io/paired_capture_postprocess_summary.json)

### 工程改造与实测收益

| 改造 | 同组板测与状态 | 代码与记录 |
| --- | --- | --- |
| 门控从后图移到 CPU 打包 | CPU 打包最终 640 帧差时生成非零标量，后图 `rknn_run` 平均 **19.04 → 13.20 ms**。构造全零、单像素、稠密和实拍帧差核对了六头，已用于推荐路径。 | [门控实现](../board/results/nps_phasep2_64_20261126/gate_ab/gate_graph.py) · [门控 A/B](../board/results/nps_phasep2_64_20261126/gate_ab/live_comparison.json) |
| 直接绑定原生 P2 输出 | 按分类门限只整理会解码的位置。单独插桩中常规 `rknn_outputs_get` **2.77 ms**，两次同步加候选整理 **0.22 ms**。固定 360 帧的六头和 216 个精修框一致，推荐启用。 | [输出绑定](../board/results/nps_phasep2_64_20261126/rear_io/native_heads.py) · [逐调用板测](../board/results/nps_phasep2_64_20261126/rear_io/bound_diag_summary.json) |
| 单核 G0 改为前后图分核 | 同一 PhaseP2，两个在途槽，R0 固定核 2。实时粗框平均/P95 **37.22/52.72 → 35.83/42.33 ms**。独立的同帧推理试验与这一实时结果分别记录。 | [核心分配](../board/results/nps_single_r0_20261126/core_masks.py) · [分核板测](../board/results/nps_phasep2_64_20261126/rear_io/core_ab/summary.json) |
| P234 三尺度融合与后图拆分 | 三尺度整图后图比单 P2 的 `rknn_run` 平均多 **9.01 ms**。实验把 Encode＋P2 放核 1、P3/P4 与 R0 共用核 2，随后尝试提前 Encode。提前组粗框平均/P95 **40.51/53.04 → 39.43/50.80 ms**，P99 **71.33 → 73.36 ms**，保留为实验。 | [分核代码](../board/results/nps_phasep2_64_20261126/p234_ab/schedule_ab.py) · [提前 Encode A/B](../board/results/nps_phasep2_64_20261126/p234_ab/early_encode_live_summary.json) |
| OpenCV/TBB 长尾定位与线程上限 | 用分块 CPU 时间、线程调度和调用栈定位缩放并行等待。P234 无探针复核中，4→2 线程使粗框 P99 **72.21 → 57.58 ms**，受测运动子阶段超过 30 ms 的帧 **9 → 0**。结果针对该实验调度与视频。 | [调用栈探针](../board/results/nps_phasep2_64_20261126/pyramid_ab/gmc_stack.hpp) · [线程复核](../board/results/nps_phasep2_64_20261126/p234_ab/gmc_cpu_confirm_live_summary.json) |

## 怎么读改造结果

- DUT 的解码和取帧先决定结果是否新鲜。进入 FP16 三核默认链路后，RGB 前图仍占最长一段。前图换 INT8 后，运动分支等待进入关键路径，单段提速与整链收益应各自统计。
- NPS 优先用单 P2 融合与原生读回压后图，与核 2 的按候选精修配合。结合固定帧数值校验和实时覆盖率判断部署改动。三尺度融合、提前 Encode 和 LK 调度属于各自有边界的实验。

完整配置和运行命令见 [板端复现说明](REPRODUCE.md)。
