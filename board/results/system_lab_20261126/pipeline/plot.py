"""Render the latency distribution and the 87/16 inter-frame wait from the measured CSV."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager, ticker
import numpy as np

out=Path(__file__).resolve().parent/'analysis'
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
with (out/'frames.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['arm']=='base' and r['phase'] in ('live1','live2') and r['published']=='1']
assert len(rows)==1206
fig,(ax,bx)=plt.subplots(1,2,figsize=(11.4,3.9),constrained_layout=True)
for key,title,color in [('first_age','首发轨迹','#277866'),('final_age','本帧精修','#994724')]:
    x=sorted(float(r[key]) for r in rows)
    ax.step(x,np.arange(1,len(x)+1)/len(x),label=title,color=color,where='post',lw=2)
ax.axvline(1000/30,ls='--',lw=1.2,color='#4e5361',label='30 Hz 帧周期')
ax.set(xlabel='MPP 入帧到结果就绪（ms）',ylabel='已就绪帧占比',xlim=(15,75),ylim=(0,1.04))
ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
ax.set_title('五段基线，两轮共 1,206 帧',loc='left')
ax.legend(loc='lower right',frameon=False)
z=[r for r in rows if r['phase']=='live1' and r['clip']=='87' and 13<=int(r['source_frame'])<=20]
xx=np.array([int(r['source_frame']) for r in z])
for dx,key,label,color in [(-.19,'join_wait','前图完成后等帧差','#994724'),(.19,'pull_queue','解码出帧后等取帧','#376e9b')]:
    bx.bar(xx+dx,[float(r[key]) for r in z],width=.36,color=color,label=label)
bx.set(xlabel='源帧号',ylabel='等待时间（ms）',xticks=xx)
bx.set_title('87 号第一轮，第 16 帧回退及后一帧',loc='left')
bx.legend(frameon=False)
for a in (ax,bx):a.grid(axis='y',alpha=.17);a.set_axisbelow(True)
fig.savefig(out/'latency.png',dpi=160,facecolor='white')
