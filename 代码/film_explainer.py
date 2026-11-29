"""Caption-led Task 04 explanation, optionally extended with the new-chair blind test."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil, cos, floor, sin, radians
import re
import runpy

from PIL import Image, ImageDraw
import numpy as np

from film_scene import (ROOT, Painter, blend, box_faces, font, lerp, load_scene, polygons,
                        ramp, read)

PAPER, FIELD, WHITE = "#f7f4eb", "#e7ede7", "#ffffff"
INK, TEXT, FAINT = "#183642", "#50676a", "#a3b4ae"
RULE, GRID = "#bfcbc3", "#d4ded6"
TEAL, GREEN, MINT = "#006d63", "#008979", "#bfdfc8"
RED, RUST, PEACH = "#a13324", "#c8753f", "#edcd9b"
DARK, PALE, BLUE = "#17343d", "#e2f4e9", "#47738b"
W, H = 1280, 720
ORIGINAL_SECONDS = 108
PLOT = (40, 139, 772, 617)
RX = 818


@dataclass(frozen=True)
class Shot:
    end: int
    question: str
    caption: str
    scope: str


def load_explainer(new_chairs=False):
    d = load_scene()
    d["obj"] = read("ai_review.json")
    d["validation"] = read("validation.json")
    d["seat_audit"] = read("策略实验/seat_audit.json")
    split_folder = "真实模型审查/拆分复核"
    ref, answer, result = (read(f"{split_folder}/{name}.json") for name in ("reference","answer","result"))
    if not result["faceMultisetIdentical"] or result["inputSha256"]!=answer["inputSha256"] or ref["inputSha256"]!=answer["inputSha256"]:
        raise ValueError("Blind regrouping does not refer to the same unchanged geometry")
    partition = runpy.run_path(str(ROOT/split_folder/"split_check.py"))["partition"]
    labels = partition(np.array([tri for tri,light in d["official_faces"]]))
    if np.bincount(labels).tolist()!=ref["fragmentFaceCounts"]:
        raise ValueError("Re-exported chair colours do not match the source partition")
    d["split"] = (ref,answer,result)
    d["split_labels"] = labels
    if any(d["seat_audit"][key] != d["score"][key] for key in ("inputSha256", "truthSha256")):
        raise ValueError("Seat-based rule used a different case set")
    rule = read("策略实验/protocol.json")["contactRule"]
    d["contact_mm"] = float(re.search(r"(\d+(?:\.\d+)?)\s*mm", rule).group(1))
    d["chair"] = d["official"]["furniture"][0]
    d["hit"] = d["chair"]["doorChecks"][0]
    d["threshold"] = d["official"]["checks"]["doorClearance"]["thresholdM"]
    d["floor"] = d["official"]["room"]["floor"]
    d["opening"] = d["official"]["room"]["doorways"][0]["segment"]
    if new_chairs:
        from film_chair_test import load_chair_test

        d["blind_start"] = shots(d)[-1].end
        d["blind"] = load_chair_test()
    return d


def shots(d):
    official = "官方第 04 题   /   模型 C · 原位检查"
    test = "额外构造   /   S12 双椅实验"
    summary = "实验结果   /   人工构造的诊断案例"
    near_count = len(d["near"])
    gap = d["gap"] * 1000
    original = (
        Shot(7, "原位摆放的家具，要过哪四关？", "模型 C 保持原位。按图上编号，检查数量、占地、穿墙和门距。", official),
        Shot(13, "① 房间里有家具吗？", "门、窗和画框属于房间构件。计入家具的是这一把椅子。", official),
        Shot(19, "② 整把椅子都在地板内吗？", "从正上方看，把整把椅子投影到地面，再检查有没有越过边界。", official),
        Shot(26, "③ 椅子有没有穿进墙体？", "把椅子的实体分别和三面墙求交，检查相交部分的体积。", official),
        Shot(35, "④ 椅子离门洞够远吗？", "蓝绿色直线是门洞底边。横向红线连接它与椅子占地上最近的两个点。", official),
        Shot(41, "模型 C 最终通过了吗？", "四项必须全部通过。门口少了半米多，所以原摆放不合格。", official),
        Shot(48, "怎样复核这条尺寸线？", "两份模型文件算得相同。实验只改门槛时，实测距离也保持不变。", official),
        Shot(56, "同一把椅子拆成节点，还认得出来吗？", "新 AI 会话根据匿名几何认出这把椅子。已知门距违规，足以判整间不通过。", "派生实验   /   模型 C 重新导出"),
        Shot(63, "多一把椅子，为什么会漏查？", f"另建一个房间。远椅是完整的一件，近椅在文件里拆成了 {near_count} 个零件。", test),
        Shot(70, "为什么靠接触拼不出近椅？", f"近椅的腿顶与板底相隔 {gap:g} 毫米，超过接触规则允许的 {d['contact_mm']:g} 毫米。", test),
        Shot(78, "接触规则最后量的是哪把椅子？", "近椅没有拼成，程序只量到远椅，误把这个房间判成通过。", test),
        Shot(86, "AI 拿到什么，又交出什么？", "AI 看匿名零件的几何关系，把座板、四条腿和靠背归成一把椅子。", test),
        Shot(94, "同一个房间，为什么会有两个答案？", "分组先封存，再交给同一几何程序。近椅进入检查后，最短距离就变了。", test),
        Shot(102, "换一批构造案例，各判对了多少？", "每种方法都检查这同一批房间。图里数的是房间总体判断答对了几例。", summary),
        Shot(ORIGINAL_SECONDS, "AI 是否胜过了专门设计的几何规则？", "在这些案例上，AI 与座板规则同分。换到陌生房间，还需要新的验证。", summary),
    )
    if "blind" in d:
        from film_chair_test import chair_shots

        return original + chair_shots(d["blind"], original[-1].end)
    return original


class Canvas(Painter):
    def __init__(self):
        super().__init__(False)
        self.draw.rectangle((0, 0, W * self.scale, H * self.scale), fill=PAPER)
        self.labels = []
        self.label_bounds = []

    def txt(self, x, y, text, size=22, col=INK, kind="normal", anchor="left"):
        text = str(text)
        span = font(round(size*self.scale), kind).getlength(text)/self.scale
        left = x - (span if anchor == "right" else span/2 if anchor == "middle" else 0)
        if left < 0 or left+span > W or y < 0 or y+size > H:
            raise ValueError(f"Off-screen text at {x},{y}: {text}")
        self.labels.append(text)
        self.label_bounds.append((text,(max(0,floor(left)-2),max(0,floor(y)-2),
                                        min(W,ceil(left+span)+2),min(H,ceil(y+size*1.3)+2))))
        super().txt(x, y, text, size, col, kind, anchor)

    @contextmanager
    def clip(self, box):
        x, y, right, bottom = box
        image, draw, offset = self.image, self.draw, self.offset
        self.image = Image.new("RGB", ((right-x)*self.scale, (bottom-y)*self.scale), FIELD)
        self.draw = ImageDraw.Draw(self.image)
        self.offset = (x, y)
        try:
            yield
        finally:
            layer = self.image
            self.image, self.draw, self.offset = image, draw, offset
            self.image.paste(layer, self.xy((x, y)))

    def result(self):
        return self.image.resize((W, H), Image.Resampling.LANCZOS)


def cam(origin, target, k, angle=0, tilt=90):
    """Orthographic drawing, centred at a real-world point in metres."""
    a, e = radians(angle), radians(tilt)
    ca, sa, ce, se = cos(a), sin(a), cos(e), sin(e)
    def project(v):
        x = v[0]-target[0]
        y = v[1]-target[1]
        z = (v[2] if len(v)>2 else 0)-target[2]
        return origin[0]+k*(x*ca+y*sa), origin[1]+k*(x*sa*se-y*ca*se-z*ce)
    def depth(v):
        return v[0]*sa*ce-v[1]*ca*ce+v[2]*se
    return project, depth


def patch(p, points, proj, outline, color=None, width=1.5):
    xy = [proj(v) for v in points]
    if len(xy)==3:
        # The official mesh has outward winding. Cull rear triangles before
        # painter sorting so the underside never peeks through the seat.
        a,b,c=xy
        if (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])>=0:
            return
    p.path(xy,outline,width,color,True)


def geom(p, shape, proj, outline, color=None, width=1.5):
    for polygon in polygons(shape):
        for i, ring in enumerate(polygon):
            patch(p, ring, proj, outline, color if i==0 else FIELD, width)


def floor_grid(p, proj, width, depth):
    for n in range(1, int(width*2)+1):
        p.line(proj((n/2,0)),proj((n/2,depth)),GRID,.8)
    for n in range(1, int(depth*2)+1):
        p.line(proj((0,n/2)),proj((width,n/2)),GRID,.8)


def architecture(p, d, proj, focus=""):
    room = d["official"]["room"]
    geom(p, d["floor"], proj, TEAL if focus=="floor" else FAINT, "#f1f4e9", 2.2)
    floor = polygons(d["floor"])[0][0]
    floor_grid(p, proj, max(v[0] for v in floor), max(v[1] for v in floor))
    for wall in room["walls"]:
        c = TEAL if wall["id"]==focus else "#78918c"
        geom(p, wall["footprint"], proj, c, c, 1)
    geom(p, room["leafPlan"], proj, "#92a7a0", "#c9d2bc")
    p.line(*map(proj,d["opening"]), TEAL, 4)
    for pt in d["opening"]:
        p.circle(*proj(pt),3.5,WHITE,TEAL,1.5)


def mesh(p, d, proj, depth):
    for triangle, light in sorted(d["official_faces"],key=lambda face:sum(depth(v) for v in face[0])):
        c = blend("#4c261d", "#ecaa62", light)
        patch(p, triangle, proj, c, c, .6)


def tag(p,x,y,text,color=INK,background=PAPER,size=20,anchor="left"):
    width = font(size*p.scale,"bold").getlength(text)/p.scale
    if anchor=="right": x-=width+16
    if anchor=="middle": x-=(width+16)/2
    p.rect(x,y,width+16,size+12,background)
    p.txt(x+8,y+4,text,size,color,"bold")


def dot(p, pt, text, fill=TEAL):
    p.circle(*pt,15,fill,PAPER,1.5)
    p.txt(pt[0],pt[1]-9,text,18,WHITE,"bold","middle")


def measure(p, a, b, u, color=RED):
    v = (lerp(a[0],b[0],u), lerp(a[1],b[1],u))
    p.line(a,v,PAPER,7)
    p.line(a,v,color,3.1)
    for q in (a,v):
        p.circle(*q,5.5,WHITE,color,2.7)


def leader(p, start, end, color=TEXT):
    p.line(start, end, color, 1.5)
    p.circle(*start,3.5,color)


def section(p, title, y=182):
    p.txt(RX,y,title,23,TEXT,"bold")


def big(p, text, y=241, color=TEAL, size=54):
    p.txt(RX,y,text,size,color,"bold")


def note(p, text, y, color=INK):
    p.txt(RX,y,text,25,color)


def rows(p, values, x=RX, y=236, step=65, value_x=1223):
    for i, (label, val, color) in enumerate(values):
        top = y + step*i
        p.txt(x,top,label,24,INK)
        p.txt(value_x,top-2,val,27,color,"bold","right")
        p.line((x,top+39),(value_x,top+39),RULE,1)


def official_overview(p, d, age, mode):
    zoom = ramp(age,0,2.5)
    chair = d["chair"]
    cam_args = ((398,424), (2.22,1.91,0), 109+4*zoom, 18, 43)
    if mode=="count":
        cam_args = ((392,421), (1.25,1.74,.18), 179+27*zoom, 16-4*zoom, 39)
    if mode in ("floor","wall"):
        cam_args = ((393,401), (2.35,2,0), 90+4*zoom, 0, 90)
    proj,dep = cam(*cam_args)
    change_wall = ("left","back","right")[min(2,int(age/.85))] if mode=="wall" else ""
    with p.clip(PLOT):
        architecture(p,d,proj,"floor" if mode=="floor" else change_wall)
        geom(p,chair["footprint"],proj,RUST,PEACH,2.5)
        if mode not in ("floor","wall"):
            mesh(p,d,proj,dep)
    center = chair["footprintCenter"]
    if mode=="intro":
        markers = [( (*center,.74),"1"), ((2.92,1.10,0),"2"),
                   ((3.75,4.08,0),"3"), ((*d["opening"][0],0),"4")]
        for pos,num in markers: dot(p,proj(pos),num,RED if num=="4" else TEAL)
        section(p,"题目要求")
        requirements=[("1","至少有一件家具"),("2","整件家具占地在地板内"),
                      ("3","家具不得穿入墙体"),("4",f"距每个门洞底边至少 {d['threshold']:g} m")]
        for i,(n,txt) in enumerate(requirements):
            y=242+i*64
            dot(p,(RX+16,y+15),n,RED if n=="4" else TEAL)
            p.txt(RX+49,y,txt,25,INK,"bold")
    elif mode=="count":
        pt=proj((*center,.50))
        leader(p,pt,(pt[0]+86,pt[1]-87),RUST)
        tag(p,pt[0]+71,pt[1]-119,"椅子",RED)
        section(p,"计入家具")
        count=d["official"]["checks"]["count"]
        big(p,f"{count['count']} 件")
        note(p,"四条腿、座面和靠背",351)
        note(p,"组成一件家具。",395)
        tag(p,RX,511,f"数量检查   {count['status']}",TEAL,MINT)
    elif mode=="floor":
        pt=proj(center)
        leader(p,pt,(pt[0]+87,pt[1]-67),RUST)
        tag(p,pt[0]+74,pt[1]-98,"整椅占地",RED)
        tag(p,523,500,"地板范围",TEAL)
        section(p,"椅子的竖直投影")
        big(p,f"{chair['footprintAreaM2']:.3f} m²",size=49)
        section(p,"越过地板的部分",361)
        big(p,f"{chair['outsideAreaM2']:g} m²",410,size=49)
        tag(p,RX,512,f"占地检查   {d['official']['checks']['footprint']['status']}",TEAL,MINT)
    elif mode=="wall":
        for wall in d["official"]["room"]["walls"]:
            coords = [q for fragment in polygons(wall["footprint"]) for q in fragment[0]]
            x=(min(q[0] for q in coords)+max(q[0] for q in coords))/2
            y=(min(q[1] for q in coords)+max(q[1] for q in coords))/2
            sx,sy=proj((x,y)); tag(p,sx,sy-14,wall["label"],TEAL,FIELD,18,"middle")
        section(p,"椅子与各墙相交的体积")
        rows(p,[(w["wallLabel"],f"{w['intersectionVolumeM3']:g} m³",TEAL) for w in chair["wallChecks"]])
        tag(p,RX,507,f"穿墙检查   {d['official']['checks']['wallPenetration']['status']}",TEAL,MINT)
    elif mode=="overall":
        section(p,"四项验收结果")
        chk=d["official"]["checks"]
        labels=[("家具有几件","count"),("占地越界","footprint"),("穿入墙体","wallPenetration"),("门洞净距","doorClearance")]
        for i,(lab,key) in enumerate(labels):
            y=230+i*54
            p.txt(RX,y,lab,23,TEXT); p.txt(1223,y,chk[key]["status"],25,RED if key=="doorClearance" else TEAL,"bold","right")
        p.line((RX,460),(1223,460),RULE,1.5)
        p.txt(RX,496,"总体",28,INK,"bold")
        p.txt(1223,483,d["official"]["overall"],48,RED,"bold","right")
        a,b=[proj(d["hit"][k]) for k in ("doorPoint","furniturePoint")]
        measure(p,a,b,1)
        tag(p,(a[0]+b[0])/2,a[1]+20,f"门距  {d['hit']['distanceM']:.3f} m",RED,PAPER,19,"middle")


def door_diagram(p,d,age):
    u=ramp(age,0,2.6)
    proj,_=cam((407,428),(.66,1.24,0),236+28*u)
    with p.clip(PLOT):
        architecture(p,d,proj)
        geom(p,d["chair"]["footprint"],proj,RUST,PEACH,2.5)
    hit=d["hit"]
    a,b=map(proj,(hit["doorPoint"],hit["furniturePoint"]))
    measure(p,a,b,ramp(age,.05,2.9))
    tag(p,(a[0]+b[0])/2,a[1]+16,f"{hit['distanceM']:.3f} m",RED,PAPER,23,"middle")
    leader(p,a,(a[0]-35,a[1]-61),TEAL)
    tag(p,a[0]-42,a[1]-90,"门洞底边",TEAL,PAPER,20,"right")
    pt=proj(d["chair"]["footprintCenter"])
    tag(p,pt[0],pt[1]-12,"椅子占地",RED,PEACH,16,"middle")
    section(p,"边缘到门段的最短距离")
    big(p,f"{hit['distanceM']:.3f} m",231,RED)
    rows(p,[("要求至少",f"{d['threshold']:g} m",INK),("还差",f"{hit['shortfallM']:.3f} m",RED)],y=353,step=66)
    tag(p,RX,513,f"门距检查   {hit['status']}",RED,"#f1cec2")


def verification(p,d,age):
    measure_m = d["hit"]["distanceM"]
    p.rect(*PLOT[:2],PLOT[2]-PLOT[0],PLOT[3]-PLOT[1],FIELD)
    p.txt(75,178,"同一房间，两份源文件",27,INK,"bold")
    for i,(lbl,val) in enumerate((("GLB  几何程序",measure_m),("OBJ  独立复算",d["obj"]["door"]["distanceM"]))):
        y=276+i*116
        p.txt(78,y,lbl,26,TEXT)
        p.txt(657,y-9,f"{val:.3f} m",43,TEAL,"bold","right")
        prog=ramp(age,i*.7,i*.7+1.8)
        p.rect(80,y+60,580,3,GRID)
        if prog>0:p.rect(80,y+60,580*prog,3,TEAL)
    section(p,"改门槛后，结论怎样变化？")
    p.txt(RX,249,"实验门槛",19,TEXT);p.txt(1223,249,"门距判定",19,TEXT,"normal","right")
    rows(p,[(f"{r['thresholdM']:.2f} m",r["status"],TEAL if r["status"]=="通过" else RED) for r in d["validation"]["thresholdTrials"]],y=296,step=65)
    tag(p,RX,535,f"原题仍按 {d['threshold']:g} m 判定",INK,FIELD)


def split_replay(p,d,age):
    ref,answer,result = d["split"]
    reviewed = result["splitReviewed"]
    auto = result["splitAuto"]
    if len(set(auto["statuses"].values())) != 1:
        raise ValueError("The baseline's four checks now differ")
    auto_status = next(iter(auto["statuses"].values()))
    pieces = len(answer["groups"][0])
    palette = ["#6c9083","#809ec6","#ac8897","#9b884e","#e4a65d","#538e9c"]
    origin = d["chair"]["footprintCenter"]
    proj,depth = cam((397,421),(*origin,.36),345,22,20)
    with p.clip(PLOT):
        faces = list(zip(d["official_faces"],d["split_labels"],strict=True))
        for (tri,light),part in sorted(faces,key=lambda f:sum(depth(v) for v in f[0][0])):
            col = blend(RUST,palette[part],ramp(age,0,2.7))
            fill = blend("#30403b",col,light)
            patch(p,tri,proj,fill,fill,.7)
    tag(p,61,160,f"原椅 {ref['chairTriangleCount']} 个三角面保持原位",INK,PAPER)
    tag(p,61,554,f"仅改为 {pieces} 个节点   /   颜色区分分片",TEAL,PAPER)
    section(p,"原来的自动筛选")
    p.txt(RX,227,f"四项均为{auto_status}",31,TEXT,"bold")
    section(p,f"AI 归组后，确认至少 {reviewed['count']} 件家具",306)
    p.txt(RX,355,f"{reviewed['minimumM']:.3f} m  <  {d['threshold']:g} m",39,RED,"bold")
    p.txt(RX,422,f"房间{reviewed['overall']}",28,RED,"bold")
    p.line((RX,475),(1223,475),RULE,1)
    p.txt(RX,499,f"{len(answer['uncertain'])} 个挂墙节点仍待定",22,TEXT)
    p.txt(RX,540,f"全屋占地、穿墙仍为{reviewed['statuses']['footprint']}。",22,TEXT)


def synth_plan(p,d,proj):
    room=d["case"]["room"]
    w,h=room["width"],room["depth"]
    corners=[(0,0),(w,0),(w,h),(0,h)]
    patch(p,corners,proj,"#849a92","#f1f4e9",2)
    floor_grid(p,proj,w,h)
    l,r=room["leftOpenings"][0]
    p.line(proj((0,l)),proj((0,r)),TEAL,5)
    for y in (l,r):p.circle(*proj((0,y)),3.5,WHITE,TEAL,1.5)


def group_boxes(d,group):
    return [(node,b) for node in group for b in d["nodes"][node]]


def synthetic_objects(p,d,proj,depth,colors,flat=False):
    faces=[]
    for group,color in zip((d["near"],d["far"]),colors):
        for node,b in group_boxes(d,group):
            c=color[node] if isinstance(color,dict) else color
            for vert,shade in box_faces(b):
                if flat and shade!=.98:continue
                faces.append((sum(depth(v) for v in vert),vert,c,shade))
    for _,vert,col,light in sorted(faces,key=lambda q:q[0]):
        fill = blend("#253a38",col,light)
        patch(p,vert,proj,blend(fill,INK,.14),fill,.75)


def synthetic_chairs(p,d,age):
    proj,dep=cam((370,448),(1.77,1.64,.25),148+7*ramp(age,0,2.8),15,44)
    with p.clip(PLOT):
        synth_plan(p,d,proj)
        synthetic_objects(p,d,proj,dep,(RUST,GREEN))
    for group,txt,clr,dx,dy in ((d["near"],"近椅",RED,-40,-91),(d["far"],"远椅",TEAL,58,-65)):
        pieces=group_boxes(d,group)
        top=max((b[1] for _,b in pieces),key=lambda q:q[2])
        x,y=proj(top)
        leader(p,(x,y),(x+dx,y+dy+25),clr)
        tag(p,x+dx,y+dy,txt,clr,PAPER,21,"middle")
    section(p,"靠门的椅子")
    big(p,f"{len(d['near'])} 个零件",size=47,color=RED)
    section(p,"远处的椅子",365)
    big(p,f"{len(d['far'])} 个完整节点",416,size=41)
    tag(p,RX,522,"同一实验房间，椅子原位",INK,FIELD)


def joint(p,d,age):
    p.rect(40,139,732,478,FIELD)
    p.txt(68,163,"近椅接头剖面 · 同比例局部放大",21,TEXT,"bold")
    zmid=(d["seat_z"]+d["foot_z"])/2
    # This magnified section intersects the seat and the front left support.
    k=8200+3000*ramp(age,0,2.5)
    proj,_=cam((403,410),(d["joint"][0],d["joint"][1],zmid),k,0,0)
    leg_y=proj((0,0,d["foot_z"]))[1];seat_y=proj((0,0,d["seat_z"]))[1]
    foot=next(b for _,b in group_boxes(d,d["near"]) if b[0][1]==d["joint"][1] and b[0][0]<d["joint"][0]<b[1][0] and b[0][2]==0)
    fl=proj(foot[0])[0];fr=proj(foot[1])[0]
    seat=next(b for _,b in group_boxes(d,d["near"]) if b[0][2]==d["seat_z"] and b[0][0]<=d["joint"][0]<=b[1][0])
    left=max(65,proj(seat[0])[0]);right=min(738,proj(seat[1])[0])
    p.rect(left,225,right-left,seat_y-225,PEACH)
    p.line((left,seat_y),(right,seat_y),RED,2.5)
    p.rect(fl,leg_y,fr-fl,576-leg_y,RUST)
    p.line((fl,leg_y),(fr,leg_y),RED,2.5)
    p.txt(352,278,"座板",31,INK,"bold")
    p.txt(352,504,"椅腿",31,WHITE,"bold")
    x=103
    for y in (leg_y,seat_y):p.line((x-8,y),(left+20,y),RED,1.6)
    measure(p,(x,seat_y),(x,leg_y),ramp(age,.05,1.5))
    tag(p,460,(seat_y+leg_y)/2-15,f"接头间隙   {d['gap']*1000:g} mm",RED,PAPER,19)
    section(p,"腿顶与板底相隔")
    big(p,f"{d['gap']*1000:g} mm",238,RED)
    section(p,"固定规则只连接间隙不超过",357)
    big(p,f"{d['contact_mm']:g} mm",408,INK)
    tag(p,RX,527,"近椅未能拼成",RED,"#f1cec2")


def far_only(p,d,age):
    proj,dep=cam((382,419),(1.46,1.48,0),149,0,90)
    with p.clip(PLOT):
        synth_plan(p,d,proj)
        synthetic_objects(p,d,proj,dep,("#c5cbc2",GREEN),flat=True)
        a,b=map(proj,d["pair"][1])
        measure(p,a,b,ramp(age,0,3.2),TEAL)
    a,b=map(proj,d["pair"][1])
    tag(p,(a[0]+b[0])/2,(a[1]+b[1])/2-28,f"{d['case']['runs']['connected']['minimumM']:.3f} m",TEAL,PAPER,21,"middle")
    near=proj(d["pair"][0][1])
    tag(p,near[0]+29,near[1]+40,"近椅漏查",TEXT)
    tag(p,b[0]+2,b[1]-57,"远椅",TEAL)
    tag(p,a[0]-14,a[1]+15,"门洞",TEAL,PAPER,18,"right")
    run=d["case"]["runs"]["connected"]
    section(p,f"接触规则只认出 {run['count']} 把椅子")
    big(p,f"{run['minimumM']:.3f} m",238,TEAL)
    note(p,"远椅超过门距要求。",353)
    note(p,"近椅没有进入测量。",398)
    tag(p,RX,517,f"房间被误判为「{run['overall']}」",RED,"#f1cec2")


def grouping(p,d,age):
    proj,dep=cam((370,442),(.98,.94,.32),355,22,23)
    palette=["#b66e4a","#949771","#54828b","#aca292","#828ba0","#b09b67","#72968b","#a9838c"]
    t=ramp(age,.3,3.3)
    colors={node:blend(palette[i%len(palette)],RUST,t) for i,node in enumerate(d["near"])}
    with p.clip(PLOT):
        synthetic_objects(p,d,proj,dep,(colors,"#ccd2c7"))
    tag(p,65,163,"匿名几何 · 近椅局部",INK,PAPER)
    seat=next(n for n in d["near"] if any(b[0][2]==d["seat_z"] for b in d["nodes"][n]))
    loc=proj(d["nodes"][seat][0][1])
    leader(p,loc,(544,277),RED)
    tag(p,525,249,f"{seat}  座板",RED)
    section(p,"输入  /  匿名节点的坐标和尺寸")
    p.txt(RX,253,"AI 观察四条腿",32,INK,"bold")
    p.txt(RX,302,"是否正对座板四角。",32,INK,"bold")
    section(p,"输出  /  封存零件分组",400)
    p.txt(RX,465,f"近椅 {len(d['near'])} 个零件归为一组",29,RED,"bold")
    p.txt(RX,528,"几何程序读取分组，再测距。",22,TEXT)


def compare(p,d,age):
    cases=d["case"]["runs"]; threshold=d["case"]["doorThresholdM"]
    for i,(method,lab) in enumerate((("connected","接触规则"),("ai","AI 分组"))):
        x=40+i*608
        rect=(x,205,x+592,524)
        p.rect(x,144,592,60,FIELD)
        p.txt(x+20,161,lab,26,INK,"bold")
        p.txt(x+570,163,"只认出远椅" if i==0 else "近椅、远椅均认出",21,TEXT,"normal","right")
        proj,dep=cam((x+294,382),(1.48,1.53,0),99)
        with p.clip(rect):
            synth_plan(p,d,proj)
            synthetic_objects(p,d,proj,dep,(RUST if i else "#c4cbc3",GREEN),True)
            pair=d["pair"][1-i]
            a,b=map(proj,pair)
            measure(p,a,b,ramp(age,0,2.3),TEAL if i==0 else RED)
        middle=((a[0]+b[0])/2,(a[1]+b[1])/2)
        tag(p,middle[0],middle[1]-35,"远椅" if i==0 else "近椅",TEAL if i==0 else RED,PAPER,17,"middle")
        color=TEAL if i==0 else RED
        run=cases[method]
        p.txt(x+5,546,f"{run['minimumM']:.3f} m",39,color,"bold")
        p.txt(x+579,552,"误判通过" if i==0 else run["overall"],31,RED,"bold","right")
    p.txt(640,607,f"两图使用同一门洞、同一把尺、同一 {threshold:g} m 门槛。",20,TEXT,"normal","middle")


def scores(p,d,age):
    s=d["score"];cases=s["cases"];n=len(cases)
    extra=s["semanticControl"]; ran=extra["runs"]
    p.txt(52,159,"每格代表一个房间",23,TEXT)
    p.rect(815,165,16,16,TEAL);p.txt(841,158,"判对",22,TEXT)
    p.rect(949,165,16,16,"#e1b4a5");p.txt(975,158,"判错",22,TEXT)
    p.txt(1228,157,"总体判对",23,INK,"bold","right")
    fixed=[c["runs"]["connected"]["overall"]==c["truth"]["overall"] for c in cases]
    ai=[c["runs"]["ai"]["overall"]==c["truth"]["overall"] for c in cases]
    strong=[ran[c["id"]]["overall"]==c["truth"]["overall"] for c in cases]
    by_id={c["id"]:c for c in d["seat_audit"]["cases"]}
    seat=[by_id[c["id"]]["overall"]==c["truth"]["overall"] for c in cases]
    methods=[(f"固定接触规则 · {d['contact_mm']:g} mm",fixed,s["metrics"]["connected"]),
             ("AI 封存分组",ai,s["metrics"]["ai"]),
             (f"事后：{extra['gapMm']:g} mm 接触＋允许待定",strong,extra["metrics"]),
             ("事后：按座板投影归组",seat,d["seat_audit"]["metrics"])]
    for row,(name,correct,metric) in enumerate(methods):
        if sum(correct)!=metric["overallCorrect"]:raise ValueError("Case matrix and scored overall total disagree")
        y=221+84*row
        p.txt(53,y,name,26,INK,"bold")
        for j,ok in enumerate(correct):
            x=518+j*42
            c=TEAL if ok else "#e1b4a5"
            p.rect(x,y+2,33,33,blend("#d7dfd7",c,ramp(age,j*.055,j*.055+1.35)))
            if not ok:
                p.line((x+9,y+10),(x+24,y+25),RED,2)
                p.line((x+24,y+10),(x+9,y+25),RED,2)
        p.txt(1228,y-6,f"{sum(correct)} / {n}",37,INK,"bold","right")
        p.line((52,y+58),(1228,y+58),RULE,1)
    p.txt(54,575,"事后规则在看过这组题型后设计。",23,TEXT)


def limits(p,d,age):
    score=d["score"];n=len(score["cases"])
    p.rect(40,139,733,478,FIELD)
    p.txt(72,174,"同一测量程序",23,TEXT,"bold")
    p.txt(73,252,"AI",53,TEAL,"bold")
    p.txt(210,257,"辨认哪些零件属于家具",34,INK,"bold")
    progress=ramp(age,0,2)
    p.line((78,340),(lerp(78,703,progress),340),TEAL,3)
    p.txt(73,408,"几何",44,TEAL,"bold")
    p.txt(210,414,"计算投影、交叠和净距",34,INK,"bold")
    section(p,f"{n} 个构造案例 · 房间判断")
    rows(p,[("AI 分组",f"{score['metrics']['ai']['overallCorrect']} / {n}",TEAL),
            ("专门的座板规则",f"{d['seat_audit']['metrics']['overallCorrect']} / {n}",TEAL)],y=255,step=72)
    p.txt(RX,428,"两种方法同分。",32,INK,"bold")
    p.txt(RX,505,"陌生房间的表现仍待验证。",24,TEXT)


DRAW = (lambda p,d,a:official_overview(p,d,a,"intro"),
        lambda p,d,a:official_overview(p,d,a,"count"),
        lambda p,d,a:official_overview(p,d,a,"floor"),
        lambda p,d,a:official_overview(p,d,a,"wall"),
        door_diagram,lambda p,d,a:official_overview(p,d,a,"overall"),verification,split_replay,
        synthetic_chairs,joint,far_only,grouping,compare,scores,limits)


def frame_at(t,d,edit):
    start=0
    for idx,shot in enumerate(edit):
        if t<shot.end:
            age = t-start
            break
        start=shot.end
    else:raise ValueError(f"Time outside this edit: {t}")
    p=Canvas()
    p.txt(40,28,"家具摆放检查",22,TEAL,"bold")
    p.txt(1238,28,shot.scope,21,TEXT,"normal","right")
    p.line((40,65),(1240,65),RULE,1)
    p.txt(40,81,shot.question,39,INK,"bold")
    if idx < len(DRAW):
        DRAW[idx](p,d,age)
    else:
        from film_chair_test import draw_shot

        draw_shot(idx-len(DRAW), p, d["blind"], age)
    p.rect(0,634,W,H-634,DARK)
    p.txt(W/2,657,shot.caption,27,PALE,"bold","middle")
    return p


def frames(d,edit,fps,start_at=0):
    # The drawings animate at 15 fps, then hold still to leave time to read.
    start=0
    for shot in edit:
        if shot.end <= start_at:
            start=shot.end
            continue
        previous_key=None
        previous_image=None
        for n in range((shot.end-start)*fps):
            key=min(4*15,n*15//fps)
            if key!=previous_key:
                previous_image=frame_at(start+key/15,d,edit).result()
                previous_key=key
            yield previous_image
        start=shot.end

