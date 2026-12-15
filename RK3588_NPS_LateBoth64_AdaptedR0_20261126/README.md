# NPS Late-Both 检测与 R0 精修 · RK3588

> 源码发布版。原实验引用的部分权重、媒体和逐帧日志随本地实验资产准备。

G0 使用 NPS Late-Both 第 33 轮 EMA 权重和原 64 通道回归头。RGB 前图与当前帧的 LK 配准并行。后图接收三个尺度的 RGB 特征和 640×640 的运动残差，依次完成多尺度融合与检测。R0 使用在 Late-Both 训练候选上适配的单视野 BN 权重，精修坐标，沿用检测分数与类别。

## 板端验收

运行环境需要与板端驱动匹配的 RKNN-Toolkit-Lite2、ONNX Runtime CPU、OpenCV 和 NumPy。模型面向 RK3588 编译。解压后在包根目录执行

```bash
sha256sum -c SHA256SUMS
python3 detect.py --input example --output board_example.jsonl
python3 check_board.py board_example.jsonl
```

示例包含同一片段的相邻两帧。第一帧建立运动历史，第二帧的框数、类别、坐标与分数和包内同模型主机模拟结果核对。完整的模拟器精度与评估帧数见 `validation_metrics.json`。

## 运行视频

```bash
python3 detect.py --input video.mp4 --output detections.jsonl
```

输出文件须使用新文件名。每行包含帧序号、原图宽高与检测列表，使用原图像素坐标 `xyxy`，单类 UAV 编号为 0。每次运行可输入单个视频、单张图片或按帧号命名的图像目录。对于 NPS 帧名，换段或帧号中断时重建 LK 历史。单张图的运动输入为零。

默认使用核 0 运行 G0 的 INT8 RGB 前图与 FP16 运动融合后图，核 1、核 2 运行两个 FP16 R0 骨干，精修头在 CPU 上运行。128 帧主机模拟中，使用 FP16 后图后，G0 粗框 mAP50–95 从全 INT8 的 35.84% 回到 40.12%，两级精修结果为 48.23%。默认发布分数门限是 0.2326772362，单类 NMS 的 IoU 门限是 0.7，每帧最多精修 32 个有效框。常用参数如下。

| 选项 | 用途 |
|---|---|
| `--backend onnx` | 在开发机用打包的 FP32 ONNX 模型运行同一入口。 |
| `--g0-precision int8` | 使用全 INT8 G0 作同板对照，可与默认 `mixed` 比较耗时。 |
| `--g0-precision fp16` | 切换到同一组 Late-Both 权重的 FP16 G0 对照。 |
| `--score 0.001` | 输出评价 AP 时使用的低分候选。 |
| `--r0-workers 1` | 用一个 R0 实例做时延对照。 |
| `--limit 100` | 仅处理前 100 帧。 |

程序输出已解码帧到检测结果写入缓冲区的均值与 P95。实板时延应在目标设备上测量。
