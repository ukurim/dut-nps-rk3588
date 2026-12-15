# RK3588 进程内完整版 BoT-SORT

> 源码发布版。原实验引用的部分权重、媒体和逐帧日志随本地实验资产准备。

适用配置为 640 G0 INT8、共享一次 LK、常量单位外观 e1、全频双 R0、关闭 F2。保留 c03 阈值、低分检测更新、完整共同预测误差估计（含 jackknife）、四个试移、条件 CPD、Kalman 和 first/gallery 身份恢复。Python 调用 `libmot640.so` 时，以上步骤都在当前进程的 C++ 中执行。

## 上板自检

预编译库使用 Ubuntu 20.04 ARM64 工具链，依赖 Linux glibc（库所需最高版本符号 GLIBC_2.29）及系统 libstdc++。Python 绑定仅需 NumPy 和标准库 ctypes。

在 Linux/aarch64 板上解压，进入包目录后执行：

```sh
sh selftest.sh
```

此命令使用板上 CPU 回放随包的 12 个 dev12 检测框与 LK 缓存。成功时输出每段视频的帧数、发布条数，以及当前进程直接调用 C 接口的关联均值和 P95；身份、源检测行、粗框或 CPD 核对失败时返回非零。总数应为 **3,448 帧、17,877 条发布记录**。回放中省去了视频解码、G0 和 R0 推理。若板端动态库版本不匹配，在板上有 g++ 和 Eigen3 头文件时运行 `sh build.sh` 重编库和自检程序，再执行自检。

## 接到现役实时入口

将包目录加入现役主程序的 `PYTHONPATH`。在原来启动 Python 跟踪子进程的位置，每段视频创建一次 `Tracker()`。同一关联线程顺序调用，空检测帧也调一次。可直接在 C++ 主程序使用包内 `mot640.h` 的同一套 ABI。

```python
from mot640 import Tracker

tracker = Tracker()                         # 视频开始
# 以下在每个实际处理帧的粗框就绪后执行
rows, info = tracker.step(g0_boxes, lk_3x3)
det_index = rows["row"]                     # 本帧下标，按原发布顺序
track_ids = rows["id"]                      # 身份恢复后的 ID
r0_candidates = g0_boxes[det_index]         # 再沿用现有 R0 资格/限额及组批规则
coarse_xywh = rows["xywh"]                  # 首发沿用原异步策略
# 视频结束时调用 tracker.close()
```

输入 `g0_boxes` 为原图坐标、原顺序的 N×6 float32（x1,y1,x2,y2,score,class）；空数组形状为 0×6。LK 输入是上一张实际处理帧到本帧的 3×3 仿射矩阵，2×3 矩阵需要补末行 `[0,0,1]`。C++ 内部执行 CPD。需要修正后矩阵时可取 `np.asarray(info.matrix).reshape(3,3)`。R0 输入使用源检测行提取裁图；对外发布和历史记录沿用 `rows["id"]`，调试原生轨迹可读 `rows["raw_id"]`。每个视频拥有独立上下文。

随包提供 Python 和 C 接口。板端私有 `improved_mot/main.py` 的两个后端分支应在同一个“G0 粗框就绪→关联结果返回”位置汇合，C++ 分支以这一次 `tracker.step` 取代原进程发送／接收。G0、首发策略和 R0 调度使用现役入口。包内没有改写板上的 main.py。

## 比较首发 P95

使用相同视频、源帧策略、NPU 核分配、频率和埋点配置。Python 原完整版和 C++ 完整版各跑两轮，第二轮交换顺序。可先按现有设置测 39、07、87 号。关联墙钟取调用方在提交前至可用的有序 ID、源检测行和发布框返回后的时间，Python 分支包括原有进程往返，C++ 分支包括输入准备和结果读取。MPP 与首发点沿用同一个单调时钟；首发取本帧带 ID 结果第一次交付的时间。异步精修晚到时沿用这个首次时间。

`board_compare.py` 可读现有 CSV 或 JSONL。每条已交付帧需包含视频、轮次、源帧号、MPP 进入时间、首发时间和整段关联耗时。包内 `fields.json` 是一份可直接采用的列名映射，可按实际表头分别修改。下面示例假设两组时间戳以纳秒保存、关联以毫秒保存，日志各含两轮。

```sh
python3 board_compare.py \
    --python-log python_full.csv --cpp-log cpp_full.csv \
    --python-fields fields.json --cpp-fields fields.json \
    --timestamp-unit ns --association-unit ms \
    --clock-description CLOCK_MONOTONIC --out board_result.json
```

结果同时列出两组交付帧数、两组都交付的配对数、关联均值／P95 和 MPP→首发均值／P95。查看 `paired.cpp_minus_python.first_p95_ms`，负值表示 C++ 的首发 P95 较低。自检程序的关联计时只适合单测，实时首发数据由上面的板端视频链路产生。

## Docker 对齐依据

`verification.json` 来自 x86-64 Docker 中实际调用 C++ 库得到的结果。对照的是 640 现役完整版 `isotropic` 冻结的 Python 逐帧输出，比较恢复前 ID、恢复后 ID、源检测行、粗框和最终精修文本。两边按相同源检测行读取已有拆分 BN FP16 R0 输出。ARM64 二进制另外用同一套关联样例复核，随包 `arm64_verification.json` 记录其结果。构建源码位于包根目录；许可证与组件出处在 `licenses/`。
