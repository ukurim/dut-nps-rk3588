# NPS 单尺度晚融合检测 · RK3588 板测包

> 源码发布版。原实验引用的部分权重、媒体和逐帧日志随本地实验资产准备。

本包用于 NPS 逐帧检测。G0 由原 Late-Both 权重提供 RGB 特征、P2 融合以及 64 通道的回归头。新的运动编码器每次读取 LK 残差的 4×4 个原始像素，学习它们在各个位置上的权重，再在 P2 尺度提取邻域特征。导出时将像素重排和第一层投影合成一个步长为 4 的卷积。R0 使用已在 Late-Both 候选上适配的 BN 权重。

## 两帧验收

板端需安装与 RK3588 驱动匹配的 RKNN-Toolkit-Lite2，以及 ONNX Runtime CPU、OpenCV、NumPy。在解压目录运行

```bash
sha256sum -c SHA256SUMS
python3 detect.py --input example --output example_board.jsonl
python3 check_board.py example_board.jsonl
```

第一帧建立 LK 历史，第二帧与固定双帧样例的主机模拟结果比较。模型配置在 `models/g0_config.json`，本包的同帧精度与编译预计周期在 `validation_metrics.json`。

## 视频检测与同板测速

```bash
python3 detect.py --input video.mp4 --output detections.jsonl
```

默认 G0 使用 INT8 RGB 前图和 FP16 运动后图，运行在核 0。R0 在核 1 和核 2 上运行 FP16 骨干，再由 CPU 执行 ROIAlign 和精修头。`--g0-precision int8` 可测试全 INT8 G0。两种配置使用同一份 R0。`--backend onnx` 可运行 FP32 对照。

输出每帧的原图 `xyxy` 坐标、分数及类别。程序在结束时打印每阶段及整帧的平均时延与 P95，同时报告含视频读入的总耗时。比较各版本时，请使用同一段视频、同一发布门限及同一 R0 实例数，并为每次运行指定新的输出文件名。
