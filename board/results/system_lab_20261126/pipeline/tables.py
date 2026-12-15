"""Emit report tables from raw per-window analysis; all times are in ms."""
import csv
import json
from pathlib import Path
from statistics import mean
p=Path(__file__).resolve().parent
q=json.loads((p/'analysis/summary.json').read_text())
data=q['groups']
def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def fmt(v,ns=2):
    return '缺测' if v is None else f'{v:.{ns}f}'
def dist(s,ks=('mean','p50','p95','p99')):
    return ' / '.join(fmt(s[k]) for k in ks) if s else '缺测'
def col(d,key):return d['stages'][key]
def counts(x):return f"{x['published']}/{x['source']}"
out=['# 五段板测统计表','', '时间单位为 ms。FPS 用发布帧数除以各窗口从首次 MPP 输入到最后结果可用的总时长。各段分位数由该组逐帧样本直接计算。','']
rows=[]
for c in ['all','39','87','07','55','47']:
    v=data['five_live/base/'+c]
    rows.append([c,counts(v),v['refined_frames'],v['boxes'],v['publish_fps'],dist(col(v,'coarse_age')),dist(col(v,'first_age')),dist(v['refined_age'])])
out+=['## 基线按视频','',table(['窗口','发布/源帧','有本帧精修的帧','精修框','发布 FPS','粗框 平均/P50/P95/P99','首发 平均/P50/P95/P99','精修 平均/P50/P95/P99'],rows),'']
rows=[]
base=data['five_live/base/all']
names={'mpp_decode':'MPP 输入到解码出帧','pull_queue':'解码出帧到应用取帧','full_rgb':'取帧到 RGA 原图 RGB 可读','rgb_pack':'RGB 缩放和 INT8 输入准备','front':'G0 前图 API（含同步与取输出）','lk_elapsed':'CPU LK 和帧差（并行分支）','join_wait':'前图返回后等待帧差','pack_p2':'P2 特征转排（后图子段）','residual_lut':'帧差输入查表（后图子段）','back_api':'后图 RKNN API（后图子段）','suffix':'后图阶段合计','post':'检测头解码及 NMS','track_queue':'粗框到跟踪入口','first_after_coarse':'粗框到首发','postfirst':'首发到最终发布（所有已发布帧）','slot_wait':'取下一帧前等在途槽位'}
for k,n in names.items():
    v=col(base,k)
    rows.append([n,*[fmt(v[x]) for x in ('mean','p50','p95','p99')]])
out+=['## 基线分段','',table(['阶段','平均','P50','P95','P99'],rows),'', '分段时间含嵌套和并行。后图的三个子段已包含在后图合计中。槽位等待与解码到取帧可能重叠。各段 P95 不能相加。','']
rows=[]
for c in ['all','39','87','07','55','47']:
    v=data['five_live/base/'+c]['resources']
    rows.append([c,v['samples'],fmt(v['process_cpu_pct'],1),' / '.join(fmt(v[k]['mean'],1) if v[k] else '缺测' for k in ['core0_pct','core1_pct','core2_pct']),fmt(v['rss_mib']['mean'],1),fmt(v['rss_mib']['max'],1),
        (fmt(v['npu_hz']['min']/1e6,0)+'–'+fmt(v['npu_hz']['max']/1e6,0)) if v['npu_hz'] else '缺测',
        (fmt(v['npu_temp_c']['min'],1)+'–'+fmt(v['npu_temp_c']['max'],1)) if v['npu_temp_c'] else '缺测'])
out+=['## 基线资源','',table(['窗口','采样点','进程 CPU %','NPU 各核采样均值 %','平均 RSS MiB','最高采样 RSS MiB','NPU MHz','NPU 温度 °C'],rows),'',
'每 100 ms 从 procfs、devfreq、debugfs、thermal 读取。CPU 按单核满载为 100%，使用窗口内首尾 tick。RSS 包含模型和运行时，不覆盖全部 DMA/CMA 内存。NPU 利用率是驱动刷新过的设备忙碌读数，多次读取可能命中同一刷新值。','']
rows=[]
for grp,arm in [('five_live','base'),('five_live','p2neon')]+[('three_screen',a) for a in ('base','depth1','depth2','cv1','cv2','g0mask7')]+[('two_queue',a) for a in ('base','queue2','queue4')]+[('depth_ab',a) for a in ('base','depth2')]:
    key=grp+'/'+arm+'/all'
    if key not in data: continue
    v=data[key]
    rows.append([grp,arm,counts(v),v['boxes'],v['publish_fps'],dist(col(v,'pack_p2'),('mean','p95')),dist(col(v,'first_age'),('p95','p99')),dist(v['refined_age'])])
out+=['## 控制变量对照','',table(['样本组','配置','发布/源帧','精修框','FPS','P2 转排 平均/P95','首发 P95/P99','本帧精修 平均/P50/P95/P99'],rows),'',
'五段用 39、87、07、55、47，三段参数筛选用 39、87、07。解码队列另取 39、87 两段。三组均跨两轮，只能在同一组内比较。','']
rows=[]
for k in ('live1','live2','screen1','screen2','queue1','queue2','depthcheck1','depthcheck2'):
    for a in ('base','p2neon','depth1','depth2','cv1','cv2','g0mask7','queue2','queue4'):
        if k+'/'+a+'/all' not in data: continue
        v=data[k+'/'+a+'/all']
        rows.append([k,a,counts(v),dist(v['refined_age'],('mean','p95','p99'))])
out+=['## 每轮结果','',table(['轮次','配置','发布/源帧','本帧精修 平均/P95/P99'],rows),'']
(p/'analysis/TABLES.md').write_text('\n'.join(out))
