# 来源与许可记录

- DUT 模型类与原始接口说明来自 [DUT G0 P345 E08 源包](../RK3588_DUT_G0_P345_E08_source/README.md)。源包随附的 [Ultralytics AGPL-3.0 文本](../RK3588_DUT_G0_P345_E08_source/Ultralytics-AGPL-3.0.txt)一并保留。DUT 数据集与 RGB 校准样本见 [DUT-Anti-UAV 项目](https://github.com/wangdongdut/DUT-Anti-UAV)及 [检测训练划分](https://huggingface.co/datasets/aegean-ai/dut-anti-uav)。
- NPS 权重接口和模型验证记录来自 [PhaseP2 包](../RK3588_NPS_PhaseP2_64_AdaptedR0_20261126/README.md)与 [Late-Both 包](../RK3588_NPS_LateBoth64_AdaptedR0_20261126/README.md)。各模型目录旁的 `ORIGINAL_ASSET_SHA256SUMS.txt` 沿用原始资产清单，供核验本地模型与样例。
- C++ 跟踪代码附带 [原许可目录](../RK3588_640_full_BoTSORT_cpp_20261125/licenses)。两套部署复用的捕获、NEON、LK 和诊断组件沿用原路径，便于按报告定位实现。
- RKNN Runtime、Toolkit2、MPP、RGA、OpenCV 和 GStreamer 由板端环境提供。此快照保留组件原有许可说明，仓库整体发布许可由维护者确定。
