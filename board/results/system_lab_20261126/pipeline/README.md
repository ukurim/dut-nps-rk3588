# 640 完整 MOT 的系统面板

沿用五段归档 MP4、640 G0 INT8、双 FP16 R0 主干和单线程 CPU 头、全频处理合格框、C++ BoT-SORT、条件 CPD 和身份恢复。F2 关闭。输入准备采用 RGB 融合写入 DMA、首帧分条选点、低质量拟合时原图四任务重算。每个窗口使用全新的跟踪/运动状态，模型上下文在同一组运行间复用。默认实时模式按 30 Hz 输入，由 appsink 保留最新帧。固定质量模式保留每个源帧。

## 复现

在独占板端运行。目录可从项目根目录进入。用新的输出目录可完整重跑；同一输出目录已有 done.json 的窗口会跳过。标准主入口和归档模型均由项目提供。

```bash
cd board/results/system_lab_20261126/pipeline
sudo -n bash run.sh --suite panel --out /tmp/mot-system-repro
sudo -n bash run.sh --suite screen --out /tmp/mot-system-repro
python3 analyze.py --raw /tmp/mot-system-repro --out /tmp/mot-system-analysis
```

本目录默认的 raw/ 与 analysis/ 用同一套命令产生，随后执行 `python3 tables.py` 从默认 analysis/ 生成 Markdown 表。实验环境原模型转换 venv 缺失时，run.sh 优先从板上 pip 缓存恢复与 Python 3.8 兼容的 wheel 至 /tmp，内容摘要见 deps_manifest.json。native LK 使用系统 OpenCV 4.2，Python 端少量缩放由单独的 cv2 wheel 执行。板端模型与配置摘要

## 受控修改

| 配置 | 本轮相对于 base 的变化 |
| --- | --- |
| base | 三个在途位置、native OpenCV 4 线程、G0 掩码 1、R0 掩码 2 和 4 |
| p2neon | 用分块 NEON 将 P2 的 24 个 INT8 平面交错写入预分配 NHWC 缓冲 |
| depth1、depth2 | 将最大在途帧数改为 1、2。原三槽仍按轮转复用，提前等待最老的最终结果 |
| cv1、cv2 | 将 native OpenCV 的线程参数改为 1、2。原图重算的四项独立任务、R0 CPU 头线程数和 Python cv2 配置沿用基线 |
| g0mask7 | 同时将 G0 前后图设置为掩码 7，R0 仍各占掩码 2、4；记录实际设置值 |

运行入口只在实验进程中替换已归档函数的在途上限，并在代码形态不匹配、上限超出原生槽数时终止。细粒度 P2 计时在所有臂启用。输入端保持 appsink 深度 1，改动的是应用层在途上限。参数筛选和五段面板分开运行。

## 数据口径

- raw/ 每个窗口保留原始 JSON、粗框/首发/最终 MOT、CPU/NPU 采样、P2 转排计时、LK 回退记录和源 MP4 摘要。analysis/frames.csv 为每个源帧保留一行。跳过的源帧仍有 PTS、硬解进出和 appsink 到达时间，应用段留空。空目标与丢帧由 published 字段区分。
- PTS 是视频内时间。其他时间戳取单调时钟，单位 ns。解码入口是 mppvideodec sink，出帧是同元素 src，第三个 pad 探针在 appsink sink。RGA 阶段从应用取帧到 RGB 可读，含引用管理、获取帧信息、同步和少量 Python 包装时间。
- 精修延迟从 MPP 输入到当前帧最终结果写入内存完成，只对 refined 大于零的源帧统计。首发延迟覆盖所有发布帧，包括空输出。analysis/r0_batches.csv 的时间按实际 NPU 核和静态批容量记录，批次允许重叠。
- FPS 为有效发布数除以窗口有效时长，包含冷首帧和尾端排空。CPU% 以单核满载为 100%，RSS 取采样时进程驻留页。RSS 无法代表全部设备内存。资源采样保存原始计数，统计时只用窗口内点。驱动负载为低频滑窗读数。
- 固定帧验收逐帧核对 G0 框和 LK、关联输入、最终精修框三个摘要，还逐字节比较三种 MOT 文本并对照前日归档。实时丢帧会改变 LK/跟踪历史，同源帧优先用于延迟配对，固定帧留给数值等价判断。

## 追加诊断

- `sudo -n bash diagnostics.sh --out /tmp/mot-system-repro` 依次运行三段整链参数筛选、RKNN API 时间和同一 87 号 48 帧窗口反复开关的内存诊断。API 时间只在独立诊断臂采集。内存诊断的第八次关闭窗口后才调用 GC 和 glibc malloc_trim，原入口不做这两项调用。
- `sudo -n bash queue.sh --out /tmp/mot-system-repro` 在原 GStreamer 管线创建与启动之间，设置 appsink 最大缓冲 1、2、4，仍保持 drop=true。每个窗口将实际读回值写入 queue.csv。应用在途上限固定为 3，两轮运行 39、87 号。
- `sudo -n bash run.sh --suite archive39 --out /tmp/mot-system-repro` 两次回放 11 月 21 日的 121 帧版 39 号码流的前 120 帧。它与五段面板中的 484 帧文件分别保留源摘要和统计。
- `python3 analyze.py && python3 paired.py && python3 tables.py && python3 diagnostic_summary.py` 汇总默认输出目录。tails/ 另列五段面板的慢帧来源和跨帧重叠。
- `sudo -n bash run.sh --suite depthcheck --out /tmp/mot-system-repro` 仅用三段视频对在途 3 和 2 做两轮独立复核，避免将多参数筛选中的时段波动误判为等槽收益。完整统计后执行 `python3 queue_analysis.py` 和 `python3 verify.py` 生成实际等待归因及完整性验证。
