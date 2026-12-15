"""Render the fixed-frame and 30 Hz results from compare.py after the full replay."""
from pathlib import Path
import json

here=Path(__file__).resolve().parent
result=json.loads((here/'comparison.json').read_bytes())
variants=result['comparisons']
fast=variants['mixed_fast']
ref=variants['mixed_reference']
low=variants['fast_int8']
def fmt(x): return f'{x:.2f}'
def segment(key):
    m=fast['fixed'][key]
    return f"{fmt(m['mean_current'])} / {fmt(m['p95_current'])} | {fmt(m['mean_new'])} / {fmt(m['p95_new'])} | {m['delta_mean']:+.2f}"
lines=['# 现役 640 部署上的 NPS Late-Both 帧差与融合耗时','',
       'RK3588，39、87 号各取片头 90 帧。G0 使用核 0，两个现役 R0 实例使用核 1、2，CPU 保留现役稀疏 LK、条件原图重算与 C++ MOT，F2 关闭。窗口起止 NPU 频率均为 1 GHz。','',
       '固定帧对照保留全部 180 帧。在同一块板上先跑现役，再跑新模型，每组都执行自己的 G0。跟踪与 R0 统一使用现役 G0 的粗框，39、87 号分别实际精修 532、353 框，防止下游候选数量影响 CPU 负载。两路输出的 180 个 LK 矩阵逐值一致。实时对照以 30 Hz 输入，使用最新帧策略，各模型产生的实际粗框直接进入 MOT。','',
       '## 同一批源帧的分段','',
       '新模型使用默认 INT8 前图、FP16 后图，帧差用现役融合仿射内核在原图上计算，再缩放、补边到 640。两段首帧用零帧差，其余 178 帧全部命中该内核。旧模型用现役半图帧差，输出 160。单位 ms。','',
       '| 阶段 | 现役 平均 / P95 | Late-Both 平均 / P95 | 平均差 |','|---|---:|---:|---:|']
for key,label in [('gray','取灰和缩放'),('lk_after_gray','灰图就绪 → LK 矩阵就绪'),('residual','配准帧差生成'),
                  ('registration_diff_mask','其中，对齐＋有效区＋绝对差'),('residual_blur','其中，5×5 高斯平滑'),
                  ('front','RGB 前图'),('front_wait','前图完成后等待帧差'),('bridge_total','后图输入准备及同步'),
                  ('back_rknn_run','后图 rknn_run'),('bridge_and_back','后图含输入交接与输出读取'),
                  ('decode_nms','检测头解码和 NMS'),('pull_to_coarse','取帧 → G0 粗框')]:
    lines.append(f'| {label} | {segment(key)} |')
lines.extend(['','运动线程与 RGB 前图并行。后图等待同帧两路数据。取帧到粗框合计中只包含实际等待，表内父项与子项有重叠。固定帧回放会保留所有帧，实时端到端结果见下表。','',
              '## 哪部分属于运动融合','',
              '使用 RKNN 2.5.0 单独采集三个后图的逐算子记录。每种后图在普通执行和开启计数时各统计 10 次正式推理，预热帧另行剔除，使用固定形状的合成输入，绑定核 0。现役统计运动分支两层卷积和特征相加，新图统计名称含 /fusion/ 的算子。新图还有一个未命名的残差尺寸卷积，未计入具名融合合计。','',
              '| 后图 | 具名运动融合算子均值之和 | 关闭逐层计数的整图执行均值 |','|---|---:|---:|'])
for key,label in [('current','现役 P2 INT8'),('mixed','新三尺度 FP16'),('all_int8','新三尺度 INT8')]:
    v=result['layer_probe'][key]
    lines.append(f"| {label} | {v['profiled_group_ms']['fusion']:.2f} ms | {v['ordinary_run_ms']:.2f} ms |")
lines.extend(['','新图还将 P3、P4 检测头移到后图，回归塔由现役 P2 的 48 通道变为 64 通道。FP16 新图具名融合中的 ReduceMax 标记为 CPU，平均 3.20 ms。不同计时方式分别回答单个模块和实际后图的成本。','',
              '## 帧差实现对照与实时交付','',
              '| G0 后图与原图帧差计算方式 | 固定帧帧差均值 | 固定帧取帧至粗框均值 | 实时发布 / 输入 | 实时 MPP → 粗框 平均 / P95 |','|---|---:|---:|---:|---:|'])
for key,label,arm in [('mixed_fast','现役 P2，半图帧差','current'),('mixed_fast','新 FP16，现役融合仿射内核','lateboth'),('mixed_reference','新 FP16，原包双 warp 实现','lateboth'),('fast_int8','新 INT8，现役融合仿射内核','lateboth_int8'),('extra_int8','新 INT8，原包双 warp 实现','lateboth_int8')]:
    v=variants[key];leg='mean_current' if arm=='current' else 'mean_new'
    live=v['live']['all'][arm];m=live['mpp_to_coarse_ms']
    lines.append(f"| {label} | {v['fixed']['residual'][leg]:.2f} | {v['fixed']['pull_to_coarse'][leg]:.2f} | {live['published']} / {live['source_samples']} | {m['mean']:.2f} / {m['p95']:.2f} |")
lines.extend(['','下表逐段列出默认混合精度、现役融合仿射内核的实时结果。两轮交错运行，每段每轮输入相同的 90 个源帧。时延统计覆盖实际发布的帧。','',
              '| 视频 | 现役已发布 / 输入 | 新模型已发布 / 输入 | 现役 MPP → 粗框 平均 / P95 | 新模型 MPP → 粗框 平均 / P95 |','|---|---:|---:|---:|---:|'])
for clip in ('39','87'):
    a=fast['live'][clip]['current'];b=fast['live'][clip]['lateboth'];ma=a['mpp_to_coarse_ms'];mb=b['mpp_to_coarse_ms']
    lines.append(f"| {clip} | {a['published']} / {a['source_samples']} | {b['published']} / {b['source_samples']} | {ma['mean']:.2f} / {ma['p95']:.2f} | {mb['mean']:.2f} / {mb['p95']:.2f} |")
lines+=['','两个样例上，原生缓冲交接与常规 RKNN 提交的六个检测头逐值一致。对 39、87 各 20 对原图，复用融合仿射内核相对双 warp 的输出分别有 0.0322%、0.0185% 的 640 帧差像素发生变化。混合精度固定回放中，两种原图帧差实现使 87 号窗口的粗框总数从 612 变为 610，39 号均为 343。本轮未评估 AP 或 IDF1。','',
        '原始记录与复现入口见[固定帧及实时汇总](comparison.json)、[逐算子记录](layers/operators.csv)、[完整实板回放](mixed_fast)、[双 warp 对照](mixed_reference)、[RKNN 输出校验](g0_validation.json)、[帧差像素校验](fast_clips_verification.json)、[运行入口](run_mixed.sh)。']
(here/'REPORT.md').write_text('\n'.join(lines)+'\n')
