# E3 双图、双 R0、完整跟踪实时 A/B

在此目录运行。每次选择新的输出目录。两臂同处一个进程，各有独立 G0 上下文；绑定 IO 的候选在创建时安装，两个 R0 上下文在两臂间复用。单臂共享缓冲的所有权和清理逻辑由相应候选实现维护。

```sh
sudo -n bash run.sh --candidate native_fd --out raw_native_fd
sudo -n bash run.sh --candidate nchw --out raw_nchw
```

这两个命令代表不同实验。各自启动后先顺序再交叉执行 39、87、07 三段固定源帧，每臂 445 帧；逐帧校验六个 INT8 检测头、G0/LK、关联输入和精修结果以及三份 MOT 文件。如果旧的相同权重固定基线可用，也核对跟踪侧的六项记录。固定校验均通过后执行至少两轮 30 Hz 实时 A/B，交替配置顺序。默认前后图各用核 0、全频双 R0 在核 1/2、生产 LK 回退策略、C++ MOT、F2 关闭。实时轮不采集检测头哈希。所有源 PTS 均计入，丢帧留行，精修延迟只取当帧执行 R0 的帧。raw_候选名_analysis 中提供算法不变性检查、完整粗框/首发/精修平均与 P95/P99、固定帧及 CPU/NPU 资源、相同前驱与框数的逐帧配对。独立重新汇总示例：

```sh
python3 analyze_bridge.py --raw raw_native_fd --candidate native_fd
```

## 与已有实验的关系

- 旧 Z1 的早期拆图已验证过 NC1HWC2 共享 DMA-BUF，逻辑 P2 是 614,400 字节，其旧图原生缓存是 819,200 字节。该模型两端属性与 E3 的驱动报告不同，E3 原生 API 返回的分配字节数需要在 E3 上独立验证。旧 Z1 板测 · E3 属性
- 早期 G0 密集窗口的原路径与 NumPy 预分配复用，特征复制平均 0.711 和 0.696 ms，后图输入提交均约 0.68 ms。两条都在 CPU 转排。该次使用 RGA 亮度输入，和本轮 RGB 灰度路径不同。旧 G0 对照
- 现役 E3 的 NEON 转排在五段 30 Hz 板测把 P2 搬运均值从 0.672 降至 0.278 ms，本帧精修 P95 为 38.65 和 37.74 ms，P99 为 51.63 和 52.17 ms。若要在同样的三段窗口复查这一对照，使用 `--candidate p2neon`。此次 native_fd 和 nchw 分别测试跨上下文原生缓冲共享及 RKNN 的逻辑 NCHW 输入提交。已有五段板测

## 原生 P2 共享缓冲整链实测

固定的 445 个源帧中，每段的六个 INT8 输出头及六项跟踪侧校验全部通过。两轮 30 Hz 对照各跑完 890/890 帧、精修 5,450 个框。首发 P95 从 32.43 降到 30.75 ms，本帧精修 P95 从 39.25 降到 36.79 ms。在分视频结果中，87 号的精修 P95 提前 5.00 ms，07 号的精修 P95 增加 0.76 ms；39 号的 P99 增加 1.80 ms。所有固定和实时窗口采到的 NPU 频率为 1 GHz。每轮初始和末端 P99 有波动，逐轮数据与同帧配对结果均已保存。[分视频与同帧结果](raw_native_fd_analysis/REPORT.md) · [每轮首发、精修及频率](native_fd_windows/ROUND_WINDOWS.md) · 固定帧证明

```sh
python3 round_evidence.py raw_native_fd native_fd_windows
```

独立新进程再次固定校验、重新跑两轮后，两臂均有 1,780 个实时源帧和 10,900 个本帧精修框。合并全部原始帧，精修平均/P95/P99 从 34.37/38.68/57.02 变为 32.85/37.08/55.45 ms。33.33 ms 内发布本帧精修的比例从 40.45% 升至 76.18%，50 ms 内从 98.09% 到 98.37%。两进程内各自第一轮的精修 P99 均上升，第二轮均下降。全部 36 个固定和实时窗口的 1,741 次 NPU 频率采样均为 1 GHz。[四轮逐源帧合并结果](independent_summary/REPORT.md) · [第二独立进程](raw_native_repeat_analysis/REPORT.md)

```sh
sudo -n bash run.sh --candidate native_fd --out raw_native_repeat
python3 repeat_summary.py --first raw_native_fd --repeat raw_native_repeat --out independent_summary
```
