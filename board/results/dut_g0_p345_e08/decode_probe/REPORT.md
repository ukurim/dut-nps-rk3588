# DUT MPEG-4 Part 2 硬解的一帧出帧等待

> 源码发布版。原实验引用的部分权重、媒体和逐帧日志随本地实验资产准备。

原视频的 100 帧包含 9 个 I 帧和 91 个 P 帧。实时回放的进帧时间戳采在 `mppvideodec` 的 sink pad，出帧时间戳采在同一元素的 src pad，按 PTS 对齐。DUT 既有四个实时窗口剔除首末帧后，392/392 帧在下一包进入之后才出帧。

## 送包节奏和硬件完成

单独运行同一 MPP 插件，输出交给不等待时钟的 fakesink。只改变 MPEG-4 原压缩包的投放节奏，画面、编码及其 PTS 相同。稳态统计剔除首帧和 EOS 排出的尾帧。[相同码流的节奏对照](summary.json)

| 投放节奏 | MPP sink→src 稳态中位数 | 当前帧在下一包进入后输出 | 当前帧比下一包进入晚，中位数 |
| --- | ---: | ---: | ---: |
| 12.5 帧/秒 | 84.25 ms | 98/98 | 4.27 ms |
| 25 帧/秒 | 44.16 ms | 98/98 | 4.17 ms |
| 50 帧/秒 | 24.14 ms | 98/98 | 4.14 ms |

25 帧/秒复测时同时记录 `decode_put_packet`、MPEG-4 HAL 的硬件等待完成、`decode_get_frame` 和 GStreamer src pad。98/98 帧在下一包提交前就完成了自己的硬解。送包返回至该帧 HAL 完成的中位数为 4.09 ms，HAL 完成至 MPP API 交付仍有 40.06 ms。MPP API 到 GStreamer src pad 的中位数为 0.09 ms。等待发生在 MPP 的 MPEG-4 显示出帧环节。公开实现的 MPEG-4 参考帧更新会在处理后续 I/P 图像时将上一参考帧入显示队列，与板上行为一致。[HAL 和 API 时间线](mpeg4_hal.csv) · [Rockchip MPEG-4 参考帧更新](https://github.com/rockchip-linux/mpp/blob/develop/mpp/codec/dec/mpg4/mpg4d_parser.c#L1395-L1443)

对原码流设置 `MPP_DEC_SET_IMMEDIATE_OUT` 的调用返回 0，稳态仍为 44.24 ms，98/98 帧依然在下一包之后交付。Rockchip 将该控制描述为 H.264 的立即输出模式。[控制返回值](mpeg4_immediate_api.csv) · [Rockchip MPP API 文档](https://github.com/rockchip-linux/mpp/blob/develop/doc/Rockchip_Developer_Guide_MPP_EN.md)

## H.264 在同一个 DUT G0 链路上的对照

使用原视频离线制作 H.264 Constrained Baseline 副本，保留尺寸、25 Hz 和 100 个 PTS。libx264 使用 ultrafast、zerolatency、CRF 16、B 帧为零。模型仍是 FP16 P345 晚融合，两帧在途，核 0 前图、核 1 后图。两次实时回放交错编码顺序，每组全部发布 200 帧，NPU 1 GHz。H.264 副本经过有损重编码，本次对照评价延迟。H.264 副本 · [逐项统计](summary.json)

| 阶段 | 原 MPEG-4 平均 / P95 | H.264 平均 / P95 |
| --- | ---: | ---: |
| MPP 进帧→解码出帧 | 43.12 / 45.06 ms | **1.06 / 1.31 ms** |
| MPP 出帧→G0 粗框 | 41.29 / 64.98 ms | **37.81 / 39.08 ms** |
| MPP 进帧→G0 粗框 | 84.41 / 103.98 ms | **38.87 / 40.07 ms** |

端到端平均减少 45.55 ms，其中解码出帧提前 42.06 ms。独立解码实验中 H.264 的 98 个稳态帧全部在下一压缩包到来前输出。
