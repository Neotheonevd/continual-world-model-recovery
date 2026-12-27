"""Render trajectory-based GIF and contact sheets from the saved R4 physical executions."""
import argparse
import json
from pathlib import Path
import math

from PIL import Image,ImageDraw,ImageFont
import numpy as np

W,H=1200,720
BG="#F4F7FB"; INK="#142B44"; SUB="#61768D"; LINE="#D9E3ED"
BLUE="#315F9F"; TEAL="#087E73"; RED="#B44E42"; WHITE="#FFFFFF"; PALE="#ECF3F8"
METHODS=("replay","balanced_shrink","balanced_signed")
LABELS=("均匀回放","回放 + 普通缩步","双向临界校正")
POINT_NAMES=("向东","向北","向西","向南","东北")

def font(size,bold=False):
    base=Path("C:/Windows/Fonts")
    file=base/("msyhbd.ttc" if bold else "msyh.ttc")
    if file.exists():return ImageFont.truetype(str(file),size)
    return ImageFont.truetype("DejaVuSans.ttf",size)

F={k:font(k,k in (20,24,29,34,45))for k in (13,14,15,16,17,18,19,20,22,24,26,29,34,45)}

def label(draw,xy,text,size=16,fill=INK,anchor=None):
    draw.text(xy,str(text),font=F[size],fill=fill,anchor=anchor)

def box(draw,xy,r=12,fill=WHITE,outline=LINE,width=1):
    draw.rounded_rectangle(xy,r,fill=fill,outline=outline,width=width)

def circle(draw,x,y,r,fill,outline=None,width=1):
    draw.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=width)

def pole(draw,xy,state,terminal=None):
    x0,y0,x1,y1=xy
    w=x1-x0;h=y1-y0
    box(draw,xy,7,PALE,LINE)
    cx=(x0+x1)/2
    scale=w/5.6
    ground=y0+h*.80
    draw.line((cx-2.4*scale,ground,cx+2.4*scale,ground),fill="#6D829B",width=3)
    for edge in (cx-2.4*scale,cx+2.4*scale):
        draw.line((edge,ground-10,edge,ground+10),fill=RED,width=2)
    x=cx+float(state[0])*scale
    py=ground-max(16,h*.1)
    length=h*.57
    for theta in (-.20944,.20944):
        draw.line((x,py,x+length*math.sin(theta),py-length*math.cos(theta)),fill="#C8AA91",width=1)
    theta=float(state[1])
    color=RED if terminal is False else TEAL
    end=(x+length*math.sin(theta),py-length*math.cos(theta))
    draw.line((x,py,*end),fill=color,width=max(3,int(h*.025)))
    circle(draw,*end,max(4,h*.027),color)
    half=max(14,w*.07)
    cart_h=max(13,h*.10)
    draw.rounded_rectangle((x-half,py,x+half,py+cart_h),4,fill=BLUE)
    for hx in (x-half*.56,x+half*.56):
        circle(draw,hx,ground-3,max(3,h*.024),INK)
    circle(draw,x,py,max(3,h*.02),INK)

def point_path(draw,xy,states,goal,terminal):
    x0,y0,x1,y1=xy
    box(draw,xy,7,PALE,LINE)
    w=x1-x0;h=y1-y0
    c=((x0+x1)/2,(y0+y1)/2)
    extent=max(1.,max(abs(x)for state in states for x in state[:2]) *1.08)
    size=min(w,h)*.43/extent
    X=lambda x:c[0]+x*size
    Y=lambda y:c[1]-y*size
    for x in (-.5,0,.5):
        draw.line((X(x),Y(-extent),X(x),Y(extent)),fill=LINE,width=1)
        draw.line((X(-extent),Y(x),X(extent),Y(x)),fill=LINE,width=1)
    gx,gy=map(float,goal)
    circle(draw,X(gx),Y(gy),.15*size,"#D5EBE4",TEAL,2)
    coords=[(X(s[0]),Y(s[1]))for s in states]
    if len(coords)>1:draw.line(coords,fill=BLUE,width=3)
    circle(draw,*coords[0],4,"#9BB0C8")
    circle(draw,*coords[-1],5,TEAL if terminal else RED)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def run(root,family,seed):
    return read(root/f"{family}-{seed}"/"metrics.json")

def final(row,method,task):
    return row["phases"][-1]["methods"][method]["tasks"][str(task)]

def rate(r):
    return sum(r["success"])/len(r["success"])*100

def groups(summary,family,method):
    return summary["r4"][family]["methods"][method]

def base_image(title,subtitle):
    im=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(im)
    label(d,(32,23),title,29)
    label(d,(34,70),subtitle,16,SUB)
    return im,d

def cart_frame(row,summary,task,t,prior):
    im,d=base_image("同一个世界模型，依次完成五个旧任务",
                    f"CartPole · R4 种子 {row['seed']} · 最终共享模型 · 固定测试回合 0（展示样例）")
    x=36
    for j in range(5):
        fill=TEAL if j==task else "#DBE7F3" if j<task else "#E9EDF3"
        box(d,(x,105,x+222,141),7,fill,fill)
        label(d,(x+111,123),f"任务 {j+1}   工况 {row['tasks'][j]['cue']:+.2f}",16,
              WHITE if j==task else INK,"mm")
        x+=234
    for i,(method,name) in enumerate(zip(METHODS,LABELS)):
        x0=34+i*380
        x1=x0+372
        box(d,(x0,156,x1,594))
        label(d,(x0+16,174),name,24,TEAL if i==2 else INK)
        r=final(row,method,task)
        ex=r["example"]
        k=min(t,len(ex["states"])-1)
        ended=t>=len(ex["states"])-1
        result=bool(ex["success"]) if ended else None
        color=TEAL if result else RED if result is False else BLUE
        badge="成功" if result else "失败" if result is False else "执行中"
        box(d,(x1-108,171,x1-15,202),6,color,color)
        label(d,(x1-61,186),badge,17,WHITE,"mm")
        pole(d,(x0+15,216,x1-15,447),ex["states"][k],result)
        label(d,(x0+16,464),f"步数 {k:02d} / 32    杆角 {math.degrees(ex['states'][k][1]):+.1f}°",16,SUB)
        label(d,(x0+16,501),"该任务全部测试起点",15,SUB)
        label(d,(x0+16,528),f"{sum(r['success'])}/{len(r['success'])} · {rate(r):.1f}%",24,color)
        bar_x0,bar_x1=x0+16,x1-16
        d.rounded_rectangle((bar_x0,564,bar_x1,575),5,fill="#E1E8EF")
        d.rounded_rectangle((bar_x0,564,bar_x0+(bar_x1-bar_x0)*rate(r)/100,575),5,fill=TEAL if i==2 else BLUE)
    box(d,(34,610,1166,684),9,WHITE,LINE)
    label(d,(50,624),"六个训练种子 · 最终五任务平均成功率",17,SUB)
    for i,(m,name) in enumerate(zip(METHODS,LABELS)):
        a=groups(summary,"cartpole",m)
        label(d,(440+i*240,646),f"{a['final'][0]:.2f}%",29,TEAL if i==2 else INK,"mm")
        label(d,(440+i*240,672),name,14,SUB,"mm")
    return im

def final_screen(row,summary):
    im,d=base_image("五项任务回访完成","同一最终模型，逐项使用真实动力学执行。完整测试成功率来自各任务 64 个独立起点。")
    box(d,(30,108,1170,572))
    cols=(285,575,865)
    for i,(x,m,n) in enumerate(zip(cols,METHODS,LABELS)):
        label(d,(x+130,137),n,22,TEAL if i==2 else INK,"mm")
    for j in range(5):
        y=178+j*74
        label(d,(48,y+17),f"任务 {j+1} · {row['tasks'][j]['cue']:+.2f}",20,INK)
        for i,(x,m) in enumerate(zip(cols,METHODS)):
            r=final(row,m,j)
            ok=r["example"]["success"]
            color=TEAL if ok else RED
            box(d,(x,y,x+260,y+60),7,"#E3F2ED"if ok else "#F7E7E4",None)
            label(d,(x+15,y+7),"回合成功"if ok else "回合失败",16,color)
            label(d,(x+245,y+31),f"{rate(r):.1f}%",24,color,"rm")
    for i,(m,n) in enumerate(zip(METHODS,LABELS)):
        x=30+i*383
        a=groups(summary,"cartpole",m)
        box(d,(x,590,x+370,693),11)
        label(d,(x+16,603),n,16,SUB)
        label(d,(x+16,627),f"{a['final'][0]:.2f}%",34,TEAL if i==2 else INK)
        label(d,(x+180,637),f"五项均 ≥80%：{a['all_five_mastered']}/6 种子",15,SUB)
    return im

def contact_sheet(row,summary):
    family=row["family"]
    title="五任务最终回访 · CartPole" if family=="cartpole" else "五方向导航最终回访 · Point"
    im,d=base_image(title,f"R4 种子 {row['seed']} · 展示固定测试回合 0，全部 64 起点成功率另列")
    x0=44; left=154; col=333
    for i,n in enumerate(LABELS):
        label(d,(left+col*i+col/2,108),n,22,TEAL if i==2 else INK,"mm")
    for j in range(5):
        y=136+j*105
        desc=row["tasks"][j]
        label(d,(x0,y+10),f"任务 {j+1}",20)
        label(d,(x0,y+42),POINT_NAMES[j]if family=="point"else f"工况 {desc['cue']:+.2f}",15,SUB)
        for i,m in enumerate(METHODS):
            x=left+i*col
            r=final(row,m,j)
            ex=r["example"]
            ok=ex["success"]
            color=TEAL if ok else RED
            box(d,(x,y,x+col-10,y+96),8,WHITE,LINE)
            inner=(x+7,y+7,x+160,y+89)
            if family=="cartpole":pole(d,inner,ex["states"][-1],ok)
            else:point_path(d,inner,ex["states"],desc["goal"],ok)
            label(d,(x+172,y+13),"回合成功"if ok else "回合失败",16,color)
            label(d,(x+172,y+43),f"{rate(r):.1f}%",24,color)
            label(d,(x+172,y+73),f"全测试 {sum(r['success'])}/64",13,SUB)
    label(d,(34,678),"注：演示种子为可视化选择；所有种子的原始结果及可交互回放均在完整实验记录中。",14,SUB)
    return im

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=Path("runs/C12-R4-signed"))
    ap.add_argument("--summary",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    summary=read(args.summary)
    cart=run(args.runs,"cartpole",769)
    point=run(args.runs,"point",757)
    # Explicitly selected for visible difference. The first fixed test
    # trajectory is shared across methods and every task is shown.
    for row in (cart,point):
        for task in range(5):
            starts=[final(row,m,task)["example"]["states"][0]for m in METHODS]
            assert all(s==starts[0]for s in starts[1:])
    args.out.mkdir(parents=True,exist_ok=True)
    frames=[]
    for task in range(5):
        for t in range(0,33,2):
            frames.append(cart_frame(cart,summary,task,t,[]))
        frames.extend([frames[-1]]*5)
    end=final_screen(cart,summary)
    frames.extend([end]*18)
    # Small indexed-color animation: approximately 15 seconds, no fabricated frames.
    paletted=[im.quantize(colors=128,method=Image.Quantize.MEDIANCUT)for im in frames]
    paletted[0].save(args.out/"critical-five-task-demo.gif",save_all=True,append_images=paletted[1:],
                     duration=125,loop=0,optimize=True,disposal=2)
    contact_sheet(cart,summary).save(args.out/"critical-cartpole-demo.png")
    contact_sheet(point,summary).save(args.out/"critical-point-demo.png")
    end.save(args.out/"critical-demo-summary.png")
    print("Rendered",len(frames),"frames and contact sheets")


if __name__=="__main__":
    main()
