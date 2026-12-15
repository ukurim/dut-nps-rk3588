"""Render the measured native-bridge results without touching a device."""
import csv
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent

def stats(path):
    with path.open() as f:rows=list(csv.DictReader(f))
    res={}
    for arm in ('base','native_fd'):
        selected=[r for r in rows if r['arm']==arm and r['warm']=='False']
        res[arm]={k:(float(np.mean([float(r[k]) for r in selected])),float(np.percentile([float(r[k]) for r in selected],95))) for k in ('front','back','total')}
        res[arm]['n']=len(selected)
    return res

def fmt(x):return f'{x[0]:.3f} / {x[1]:.3f}'

def main():
    raw=json.loads((BASE/'raw_9-1-1.json').read_text())['fixtures']
    equality=json.loads((BASE/'probe/equality.json').read_text())
    assert len(raw)==len(equality)==4 and all(v['block_x16']==0 for f in raw for v in f.values())
    assert not any(sum(f['front'].values())+sum(sum(t.values()) for t in f['back'].values()) for f in equality)
    txt=['# G0 前后图共用 P2 DMA-BUF','',
         '在现役 640 INT8 G0 前后图之间，将 P2 输出的 DMA-BUF 导入后图。前图其余四个检测头在同一次推理中写到预绑定缓冲，CPU 同步后按原有 NCHW 逻辑布局解码。后图两路输出仍通过原有接口获取。帧差准备、权重及六个分类/回归头的数值口径沿用生产链路。','',
         '| G0 单核隔离台架（ms，均值 / P95） | 每臂有效样本 | 基线前图 | 候选前图 | 基线后图 | 候选后图 | 基线两图合计 | 候选两图合计 |',
         '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    experiments=[('系统默认 CPU 调度','probe')]
    if (BASE/'big/timings.csv').is_file():experiments.append(('主线程允许在 CPU 4–7 上运行','big'))
    for label,sub in experiments:
        s=stats(BASE/sub/'timings.csv');a=s['base'];b=s['native_fd']
        txt.append('| '+label+' | '+str(a['n'])+' | '+' | '.join(fmt(v[k]) for k in ('front','back','total') for v in (a,b))+' |')
    if (BASE/'big/summary.json').is_file():
        big=json.loads((BASE/'big/summary.json').read_text());a=big['base'];b=big['native_fd']
        txt+=['',f"与生产检测线程相同的 CPU 4–7 亲和性下，两图平均节省 {a['total']['mean']-b['total']['mean']:.3f} ms，P95 节省 {a['total']['p95']-b['total']['p95']:.3f} ms。前图 rknn_run 均值 {a['front_run_ms']['mean']:.3f} → {b['front_run_ms']['mean']:.3f} ms，后图 rknn_run 均值 {a['back_run_ms']['mean']:.3f} → {b['back_run_ms']['mean']:.3f} ms。节省的时间出现在张量交接和其他 API 工作中。两路各 96 次帧后 NPU 频率均为 1 GHz。CPU 默认调度的首轮作为敏感性对照，该轮没有采样每次运行所在核心。[逐帧运行与频率](big/timings.csv)"]
    txt+=['','两图都用 NPU 核 0。在当前 INT8 图对上，每个配置先预热 4 帧，再计时 24 帧，按 AB、BA、AB、BA 顺序交错。输入 RGB 已经在前图 DMA 内，残差已在 CPU 内存。前图耗时包含输入同步、run 和四个检测头可读，基线同时把 P2 读回。后图耗时包含帧差查表、P2 的交接、run 和两个检测头的逻辑读回。检测解码、视频回放、LK、R0、MOT 在上一级整链回放单独计时。','',
          '## 真实缓冲布局与生命周期','',
          '1. 前图属性查询 9 和后图输入查询 8 都报告 INT8 `1×2×160×160×16`。前图要求 3,276,800 字节，后图要求 819,200 字节。按前图要求足额分配，对四组真实输入分别同步、读取核对全部 614,400 个有效 P2 值。对应地址为 `((c//16)*160*160+y*160+x)*16+c%16`。这覆盖了两个通道块、所有坐标，以及第二块的 8 条有效通道。两图 scale 分别为 0.053172573447 和 0.053172580898，零点均为 −123。逐个换算全部 256 种 INT8 码值后均保持相同。',
          '2. 后图使用 `rknn_create_mem_from_fd` 在自己的上下文导入前图分配产生的 fd，大小使用 819,200 字节。前图每帧同步返回后，后图以同一块内存开始推理。部署调用没有对 P2 执行应用侧 CPU 同步、转排或回拷。运行时内部操作需结合系统调用跟踪解释。',
          '3. 四个 P3/P4 输出分别按逻辑 NCHW 绑定。一次前图 run 后，CPU 对四个缓冲分别执行 FROM_DEVICE 同步。仅把输出描述符 1–4 交给 `rknn_outputs_get(4)` 在本板得到 −9。原生输入和输出的有效大小及实际申请大小保留在脚本中。',
          '4. 每个 G0 图对持有自己的缓冲。前图 P2 占 3,276,800 字节，四个 CPU 头缓冲合计 768,000 字节，后图残差缓冲占 25,600 字节，合计申请 4,070,400 字节，另有同一 P2 的后图导入句柄。该值是 API 申请字节数，RSS 需考虑编译器内存、原有预分配数组及驱动映射。关闭时先释放后图导入句柄，再释放前图 P2 所有者。既有回放在同一检测线程完成前图、等待同帧残差、后图与检测解码，下帧随后复用缓冲。','',
          '## 正确性与复现','',
          '四组输入来自 39/80、87/16、07/100、55/40。一次采样为解释内存布局，专门从 CPU 同步并读取 P2。五个前图逻辑张量和每图三种不同残差下的六个最终检测头均与原 API 对应值相同。']
    if (BASE/'unread/six_heads_before_p2_read.json').is_file():
        entries=json.loads((BASE/'unread/six_heads_before_p2_read.json').read_text());assert len(entries)==8 and all(sum(f['mismatches'].values())==0 for f in entries)
        txt.append('在另一对全新上下文中，8 次连续切换图像或残差，应用始终不读取 P2，所得六路 INT8 检测头逐值一致。[逐次比较与哈希](unread/six_heads_before_p2_read.json)')
    if (BASE/'big/fd_lifetime.json').is_file():
        life=json.loads((BASE/'big/fd_lifetime.json').read_text());
        txt.append('交替创建、运行、销毁基线和候选，各 4 次。逐次释放后仍然打开的 fd 数量依次为 '+ '、'.join(str(len(r['after'])) for r in life)+'。记录同时包含 fd 目标、两侧 P2 句柄的 fd 和 inode。[fd 生命周期](big/fd_lifetime.json) · [运行线程位置与逐帧频率](big/timings.csv)')
    txt+=['','复现时在本目录运行，结果指定新的子目录。','',
          '```bash','sudo -n bash env.sh verify.py --rounds 4 --out repeat','sudo -n bash env.sh verify.py --unread-only --out unread_repeat','sudo -n bash env.sh audit.py --out big_repeat','```','',
          '[实验接口](bridge.py) · [前后图全部属性](attrs.json) · [物理布局校验](raw_9-1-1.json) · [逐张量比较](probe/equality.json) · [原始计时](probe/timings.csv) · [完整 MOT 对照](../replay)']
    (BASE/'REPORT.md').write_text('\n'.join(txt)+'\n')
if __name__=='__main__':main()
