# 在 RK3588 上复现

板测使用 ARM64 Linux、RKNN Runtime 和支持 `mppvideodec` 的 GStreamer Rockchip 插件，配套 MPP、RGA、DMA-BUF 与 OpenCV 4.2 原生 ABI。Python 回放使用 NumPy、OpenCV，模型切分和部分固定帧核对使用 ONNX 和 ONNX Runtime。编译 NPU 模型使用 RKNN Toolkit2。C++ 构建使用 `g++`、`pkg-config`、OpenCV、GStreamer 开发包及 OpenSSL。

## 准备本地资产

在已有实验板上，从此目录运行下列命令。脚本把 SDK runtime、板端捕获库和模型从原实验目录链接过来。链接保留在本地，`.gitignore` 会跳过它们。

```bash
python3 scripts/link_board_assets.py /path/to/original/MOT_RK3588_960
```

新板可以按下表的相对路径准备同 ABI 的库和模型。

| 用途 | 文件位置 |
| --- | --- |
| RKNN Runtime | `board/vendor_runtime/librknnrt.so` |
| MPP/RGA 捕获 | `board/results/lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so` |
| 原生 GMC 与桥接 | `board/results/nps_lateboth64_cost_20261126/{full_motion_fast.so,g0_bridge.so}` |
| 2:1 RGB 打包 | `board/results/rgb_input_fusion_640/pack.so` |
| DUT FP16 | `board/results/dut_g0_p345_e08/front.rknn`、`rear.rknn`、`partition_p3_p45/{encode,head1,head2}.rknn` |
| DUT INT8 前图 | `board/results/dut_g0_p345_e08/front_int8_ab/front_int8.rknn` |
| NPS PhaseP2 | `RK3588_NPS_PhaseP2_64_AdaptedR0_20261126/models/`，含 RGB 前图、运动后图、R0 backbone 与 ONNX 回归头 |
| NPS 原生后图 | `board/results/nps_phasep2_64_20261126/gate_ab/{external_gate.rknn,pack.so}`、`rear_io/gather.so` |

两套入口默认使用 `/usr/bin/python3`。DUT 可通过 `DUT_PY_DEPS` 指向本地 Python 依赖目录，NPS 使用 `MOT_PROFILE_DEPS`。原生捕获库的构建使用板端 SDK 的 RKNN/RGA/MPP 头文件与库。已保存捕获相关源文件和原构建脚本供核对。历史跨方案 A/B 脚本还引用了原工作区的参考数据、旧模型或板卡工具，复现这类实验需准备对应的原实验目录。

## DUT

准备一段 RK3588 支持硬解的 MP4。研究基线的低延迟 25 Hz 文件使用 H.264 无 B 帧。计时从 MPP 进包起算，固定序列核对需使用相同码流。

```bash
cd board/results/dut_g0_p345_e08
sudo ./run_low_latency.sh /path/to/video_h264.mp4 /tmp/dut_fp16.json 100
sudo ./run_native.sh /path/to/video_h264.mp4 /tmp/dut_cpp.json 100 live
sudo ./env.sh front_int8_ab/replay_front_ab.py int8 /path/to/video_h264.mp4 /tmp/dut_int8.json --frames 100
```

`split_onnx.py` 从 DUT G0 E08 FP32 ONNX 提取前后图，`split_rear.py` 提取运动编码和两组检测头，`compile_fp16.py` 调用 RKNN Toolkit2。INT8 前图由 `front_int8_ab/calibrate_rgb.py` 准备真实训练图，`compile_front_int8.py` 负责量化。`front_int8_ab/lk_tail/` 保存调度探针、构建脚本和 A/B 分析入口。

## NPS

```bash
cd board/results/nps_phasep2_64_20261126
sudo ./run_phase.sh /path/to/clip_h264.mp4 /tmp/nps_phasep2_board 120
sudo env NPS_REAR_IO=bound ./env.sh rear_io/replay_io.py \
  --input /path/to/clip_h264.mp4 --out /tmp/nps_phasep2_bound --frames 120 \
  --phases live --masks 1,2 --cross --inflight 2
```

PhaseP2 首轮运行以模型包中的双帧参考结果校验接口。历史 P234 分区、跨核调度和 GMC 实验入口在 `p234_ab/`。原始报告中部分路径指向原工作区的输入文件或更细的原始记录，发布包保留了关键归约结果。

从发布目录的临时副本链接原板端资产后，DUT 三核 FP16、双核 C++ 和 INT8 前图入口分别发布了 12/12 帧。NPS PhaseP2 基础入口发布了 12/12 帧。NPS 原生输出入口发布了 120/120 帧，并执行了 54 个候选的 R0 精修。这些是入口检查，完整性能统计见各板测报告。
