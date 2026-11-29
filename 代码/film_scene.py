"""Deterministic vector film for Task 04. All dimensions and groupings come from the exhibit.

render_frame(t, load_scene()) returns a 1280x720 PIL image; render_svg(t, data)
represents the identical shot as portable SVG. t is the 0..62 second editorial
timeline. Rendering never advances hidden state. The bottom 95 px are left for captions.
"""
from contextlib import contextmanager
from functools import lru_cache
from html import escape
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, DURATION = 1280, 720, 62.0
BG, PANEL = "#101932", "#142443"
WHITE, MUTED, BLUE = "#f0f5fa", "#afc4d9", "#6986ad"
CYAN, AMBER = "#71e8e1", "#ffbd69"
LEFT, TOP, RIGHT, BOTTOM = 40, 82, 1240, 600


def rgb(c):
    return tuple(int(c[i:i+2],16) for i in (1,3,5))


def blend(a,b,u):
    u=max(0.,min(1.,u))
    return "#" + "".join(f"{round(x+(y-x)*u):02x}" for x,y in zip(rgb(a),rgb(b)))


def ramp(t,a,b):
    u=max(0.,min(1.,(t-a)/(b-a)))
    return u*u*(3-2*u)


def lerp(a,b,u):
    return a+(b-a)*u


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def nearest_segment(box, opening):
    (x,y0,_),(_,y1,_)=box
    a,b=opening
    if y0>b: y,door=y0,b
    elif y1<a: y,door=y1,a
    else: y=door=(max(a,y0)+min(b,y1))*.5
    return (0.,door,0.),(x,y,0.)


def load_scene():
    score=read("策略实验/scorecard.json")
    official=read("results.json")
    case=next(c for c in score["cases"] if c["id"]=="S12")
    groups=case["runs"]["ai"]["groups"]
    nodes={n["id"]:n["boxes"] for n in case["nodes"]}
    by_nearness=sorted(groups,key=lambda g:min(b[0][0] for n in g for b in nodes[n]))
    opening=case["room"]["leftOpenings"][0]
    witnesses=[]
    for group,method in zip(by_nearness,("ai","connected")):
        # When several actual edges attain the same minimum, choose the
        # longest overlapping edge. Its midpoint is stable as labels reorder.
        candidates=[(nearest_segment(box,opening),max(0,min(opening[1],box[1][1])-max(opening[0],box[0][1])))
                    for n in group for box in nodes[n]]
        pair=min(candidates,key=lambda item:(round(math.dist(*item[0]),12),-item[1]))[0]
        if abs(math.dist(*pair)-case["runs"][method]["minimumM"])>1e-5:
            raise ValueError("Plan witness does not match the scored S12 result")
        witnesses.append(pair)
    near,far=by_nearness
    near_boxes=[b for n in near for b in nodes[n]]
    seat=max(near_boxes,key=lambda b:(b[1][0]-b[0][0])*(b[1][1]-b[0][1]))
    foot=min((b for b in near_boxes if b[0][2]==0),key=lambda b:sum(b[0][:2]))
    joint=((foot[0][0]+foot[1][0])/2,foot[0][1])
    original=read("真实模型审查/glb_candidates.json")
    selected=read("真实模型审查/real_ai_plan.json")
    assert original["sourceSha256"]==selected["sourceSha256"]==official["source"]["glbSha256"]
    ids,=selected["groups"]
    official_faces=[]
    for item in original["nodes"]:
        if item["id"] not in ids:continue
        pts=item["vertices"]
        for tri in item["triangles"]:
            a,b,c=[pts[i] for i in tri]
            ab,ac=[v-w for v,w in zip(b,a)],[v-w for v,w in zip(c,a)]
            normal=[ab[1]*ac[2]-ab[2]*ac[1],ab[2]*ac[0]-ab[0]*ac[2],ab[0]*ac[1]-ab[1]*ac[0]]
            n=math.hypot(*normal)
            if n==0:continue
            illumination=sum(v*w for v,w in zip(normal,(-.4,-.55,.72)))/n
            official_faces.append(((a,b,c),max(.40,min(1.,.72+.27*illumination))))
    if not official_faces:raise ValueError("Official chair geometry missing")
    return dict(score=score,official=official,official_faces=official_faces,case=case,nodes=nodes,near=near,far=far,
                pair=witnesses,joint=joint,seat_z=seat[0][2],foot_z=foot[1][2],
                gap=seat[0][2]-foot[1][2])


@lru_cache(maxsize=96)
def font(size,kind):
    folder=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    filename={"normal":"msyh.ttc","bold":"msyhbd.ttc","mono":"consola.ttf","number":"bahnschrift.ttf"}[kind]
    return ImageFont.truetype(str(folder/filename),size)


class Painter:
    """A tiny shared SVG/Pillow vector surface, with a single 2x rasterization."""
    def __init__(self,svg):
        self.svg=svg;self.items=[];self.scale=2;self.offset=(0,0)
        if svg:
            self.items.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="家具装配与门洞净距的几何证据"><rect width="100%" height="100%" fill="{BG}"/>')
        else:
            self.image=Image.new("RGB",(WIDTH*self.scale,HEIGHT*self.scale),BG)
            self.draw=ImageDraw.Draw(self.image)

    def xy(self,p):
        return tuple(round((v-o)*self.scale) for v,o in zip(p,self.offset))

    def path(self,pts,color,width=1,fill=None,closed=False):
        if len(pts)<2:return
        if self.svg:
            tag="polygon" if closed else "polyline"
            coords=" ".join(f"{x:.2f},{y:.2f}" for x,y in pts)
            self.items.append(f'<{tag} points="{coords}" fill="{fill or "none"}" stroke="{color or "none"}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')
        else:
            p=[self.xy(q) for q in pts]
            if fill:self.draw.polygon(p,fill=fill)
            if color and width:self.draw.line(p+([p[0]] if closed else []),fill=color,width=max(1,round(width*self.scale)),joint="curve")

    def line(self,a,b,col,width=1):self.path([a,b],col,width)

    def rect(self,x,y,w,h,fill,stroke=None):
        if self.svg:
            self.items.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill or "none"}" stroke="{stroke or "none"}"/>')
        else:self.draw.rectangle([self.xy((x,y)),self.xy((x+w,y+h))],fill=fill,outline=stroke,width=self.scale)

    def circle(self,x,y,r,fill,outline=None,width=1):
        if self.svg:
            self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill or "none"}" stroke="{outline or "none"}" stroke-width="{width}"/>')
        else:self.draw.ellipse([self.xy((x-r,y-r)),self.xy((x+r,y+r))],fill=fill,outline=outline,width=max(1,int(width*self.scale)))

    def txt(self,x,y,text,size=18,col=WHITE,kind="normal",anchor="left"):
        if self.svg:
            families={"normal":"Microsoft YaHei,sans-serif","bold":"Microsoft YaHei,sans-serif","mono":"Consolas,monospace","number":"Bahnschrift,sans-serif"}
            self.items.append(f'<text x="{x:.2f}" y="{y:.2f}" dominant-baseline="text-before-edge" text-anchor="{dict(left="start",middle="middle",right="end")[anchor]}" fill="{col}" font-size="{size}" font-family="{families[kind]}" font-weight="{700 if kind=="bold" else 400}">{escape(str(text))}</text>')
        else:
            self.draw.text(self.xy((x,y)),str(text),font=font(round(size*self.scale),kind),fill=col,
                           anchor={"left":"lt","middle":"mt","right":"rt"}[anchor])

    @contextmanager
    def stage(self):
        if self.svg:
            self.items.append(f'<defs><clipPath id="stage"><rect x="{LEFT}" y="{TOP}" width="{RIGHT-LEFT}" height="{BOTTOM-TOP}"/></clipPath></defs><g clip-path="url(#stage)">')
            yield
            self.items.append("</g>")
        else:
            image,draw,offset=self.image,self.draw,self.offset
            self.image=Image.new("RGB",((RIGHT-LEFT)*self.scale,(BOTTOM-TOP)*self.scale),PANEL)
            self.draw=ImageDraw.Draw(self.image);self.offset=(LEFT,TOP)
            yield
            layer=self.image;self.image,self.draw,self.offset=image,draw,offset
            self.image.paste(layer,self.xy((LEFT,TOP)))


# Focus (room X/Y/Z), pixel scale per metre, azimuth, tilt. The camera
# interpolates scale logarithmically, so the joint is a real geometric zoom.
CAM=[(0,(1.62,1.64,.31,234,22,38)),(5.8,(1.60,1.64,.50,339,25,30)),
     (8.8,(.827,.745,.399,2520,4,1.4)),(12.3,(.827,.745,.399,3040,1,1)),
     (15.5,(1.41,1.61,.53,306,24,37)),(20.7,(1.45,1.62,.54,318,16,43)),
     (23.4,(1.46,1.60,.58,303,15,44)),(27.3,(1.36,1.54,0,291,0,90)),
     (30.9,(.64,1.08,0,514,0,90))]


def camera(t):
    for (s,a),(e,b) in zip(CAM,CAM[1:]):
        if t<=e:
            u=ramp(t,s,e); vals=[lerp(x,y,u) for x,y in zip(a,b)]
            vals[3]=math.exp(lerp(math.log(a[3]),math.log(b[3]),u))
            return vals
    return CAM[-1][1]


def projector(cam):
    x0,y0,z0,k,angle,tilt=cam
    a=math.radians(angle);e=math.radians(tilt);ca,sa=math.cos(a),math.sin(a);ce,se=math.cos(e),math.sin(e)
    def project(p):
        x,y,z=p[0]-x0,p[1]-y0,p[2]-z0
        return (640+k*(x*ca+y*sa),345+k*(x*sa*se-y*ca*se-z*ce))
    def depth(p):return p[0]*sa*ce-p[1]*ca*ce+p[2]*se
    return project,depth


def grid(p,proj,cam):
    k=cam[3]; step=.5 if k<350 else .1 if k<950 else .02
    # Only the area visible to the moving floor camera needs grid lines.
    x,y=cam[:2];reach=min(9.,1500/k)
    for axis in (0,1):
        val=x if axis==0 else y
        lo=math.floor((val-reach)/step);hi=math.ceil((val+reach)/step)
        for idx in range(lo,hi+1):
            at=idx*step
            ends=((at,y-reach,0),(at,y+reach,0)) if axis==0 else ((x-reach,at,0),(x+reach,at,0))
            p.line(proj(ends[0]),proj(ends[1]),"#273b58" if idx%5 else "#324965",.65)


def trace(p,a,b,u,col,width=2):
    if u<=0:return
    p.line(a,(lerp(a[0],b[0],u),lerp(a[1],b[1],u)),col,width)


def dimension(p,proj,pair,u,value):
    a,b=map(proj,pair)
    if u<=0:return
    q=(lerp(a[0],b[0],u),lerp(a[1],b[1],u))
    p.line(a,q,BG,6);p.line(a,q,CYAN,2.5)
    for x,y in (a,q):p.circle(x,y,4,PANEL,CYAN,2)
    if u>.87:
        x=(a[0]+b[0])/2;y=(a[1]+b[1])/2-22
        p.rect(x-77,y-8,154,30,PANEL)
        p.txt(x,y-5,f"{value:.3f} m",25,CYAN,"mono","middle")


def plangrid(p,cam,room,openings):
    proj,depth=projector(cam)
    grid(p,proj,cam)
    w,h=room
    outline=[(0,0,0),(w,0,0),(w,h,0),(0,h,0)]
    p.path([proj(q) for q in outline],"#5b7493",1,closed=True)
    # Static architecture is cut at floor level to keep all evidence visible.
    for a,b in openings:
        p.line(proj((0,a,0)),proj((0,b,0)),CYAN,3)
        for y in (a,b):
            u=proj((0,y,0));p.circle(*u,3.2,PANEL,CYAN,1.5)
    return proj,depth


def box_faces(box):
    (l,f,z),(r,b,h)=box
    return [
        ([(l,f,z),(r,f,z),(r,f,h),(l,f,h)],.66),
        ([(r,b,z),(l,b,z),(l,b,h),(r,b,h)],.62),
        ([(l,b,z),(l,f,z),(l,f,h),(l,b,h)],.76),
        ([(r,f,z),(r,b,z),(r,b,h),(r,f,h)],.82),
        ([(l,f,h),(r,f,h),(r,b,h),(l,b,h)],.98),
    ]


@lru_cache(maxsize=256)
def shade(col,tone):
    return blend(PANEL,col,tone),blend(PANEL,col,min(1,tone+.14))


def rect_label(p,xy,txt,col):
    w=max(58,math.ceil(font(15,"bold").getlength(txt)))
    x=max(LEFT+8,min(RIGHT-w-12,xy[0]+12)); y=max(TOP+12,min(BOTTOM-28,xy[1]-10))
    p.rect(x-5,y-4,w+12,24,PANEL);p.txt(x,y,txt,15,col,"bold")


def opening_label(p,xy):
    x,y=xy
    # The door is on the left side. Keep the label outside the measured line.
    x=max(LEFT+87,min(RIGHT-22,x-12)); y=max(TOP+22,min(BOTTOM-33,y+7))
    p.rect(x-80,y-4,84,23,PANEL)
    p.txt(x,y,"门洞底边",16,CYAN,"normal","right")


def scene12(p,t,d):
    cam=camera(t);proj,depth=plangrid(p,cam,(d["case"]["room"]["width"],d["case"]["room"]["depth"]),d["case"]["room"]["leftOpenings"])
    faces=[]
    near_boxes=[box for node in d["near"] for box in d["nodes"][node]]
    base=ramp(t,13,15)
    for i,(node,boxes) in enumerate(d["nodes"].items()):
        near=node in d["near"]
        onset=ramp(t,.09*i,.09*i+1.15)
        color=blend(PANEL,"#9baec5",.48+.52*onset)
        if near:
            color=blend(color,AMBER,ramp(t,4.7,6.0)*(1-base))
            color=blend(color,"#3e5572",base)
            rank=d["near"].index(node)
            color=blend(color,AMBER,ramp(t,21.15+.20*rank,22.18+.20*rank))
        else:
            color=blend(color,CYAN,base)
        for b in boxes:
            for vertices,lit in box_faces(b):
                polygon=[proj(v) for v in vertices]
                if max(x for x,y in polygon)<LEFT or min(x for x,y in polygon)>RIGHT or max(y for x,y in polygon)<TOP or min(y for x,y in polygon)>BOTTOM:continue
                # Correct occlusion for the axis-aligned component prisms.
                key=sum(depth(v) for v in vertices)/4
                faces.append((key,polygon,color,lit))
    for _, polygon, c,lit in sorted(faces,key=lambda e:e[0]):
        fill,edge=shade(c,lit);p.path(polygon,edge,1,fill,True)
    if 1.3<t<5.6:
        for group in (d["near"],d["far"]):
            boxes=[v for n in group for v in d["nodes"][n]]
            end=proj((max(v[1][0] for v in boxes),max(v[1][1] for v in boxes),max(v[1][2] for v in boxes)))
            label="近椅 · 分为 "+str(len(group))+" 个部件" if group==d["near"] else "远椅 · 整件导出"
            rect_label(p,end,label,WHITE)
    if 8.3<t<13.1:
        x,y=d["joint"];a=proj((x,y,d["foot_z"]));b=proj((x,y,d["seat_z"]))
        labx=max(LEFT+50,a[0]-135)
        p.line((labx,a[1]),a,CYAN,1.4);p.line((labx,b[1]),b,CYAN,1.4)
        p.line((labx,a[1]),(labx,b[1]),CYAN,2)
        for pt in (a,b):p.circle(*pt,3.5,CYAN)
        p.txt(labx-8,b[1]-42,f"{d['gap']*1000:.0f} mm",34,CYAN,"mono")
        p.txt(LEFT+17,TOP+17,"近椅接头 · 局部放大",18,MUTED)
        if t>9.0:
            fade=ramp(t,9.,9.7)
            # Height tags on either side of the opening use absolute floor datums.
            col=blend(PANEL,WHITE,fade)
            p.rect(RIGHT-265,TOP+22,247,92,PANEL)
            p.txt(RIGHT-34,TOP+34,f"板底  Z {d['seat_z']:.3f} m",19,col,"normal","right")
            p.txt(RIGHT-34,TOP+72,f"腿顶  Z {d['foot_z']:.3f} m",19,col,"normal","right")
    if 15.55<t<24.0:
        a,b=d["pair"][1];u=ramp(t,15.55,18)
        if t>21.9:u*=1-ramp(t,21.9,23.9)
        dimension(p,proj,(a,b),u,math.dist(a,b))
        if 16.6<t<21:
            opening_label(p,proj(a))
            far_boxes=[box for node in d["far"] for box in d["nodes"][node]]
            upper=(max(b[1][0] for b in far_boxes),max(b[1][1] for b in far_boxes),max(b[1][2] for b in far_boxes))
            rect_label(p,proj(upper),"只认出了远椅",CYAN)
    if 22.4<t<26.8:
        upper=(max(b[1][0] for b in near_boxes),max(b[1][1] for b in near_boxes),max(b[1][2] for b in near_boxes))
        rect_label(p,proj(upper),"恢复近门椅",AMBER)
    if t>=24.6:
        a,b=d["pair"][0]
        dimension(p,proj,(a,b),ramp(t,24.6,27.5),math.dist(a,b))
        if t>27.1:
            opening_label(p,proj(a))
            # The label sits beside the chair, above the clearance witness.
            upper=(max(v[1][0] for v in near_boxes),max(v[1][1] for v in near_boxes),0)
            rect_label(p,proj(upper),"近椅占地",AMBER)
    if 20.8<t<24.3:
        boxes=[b for n in d["near"] for b in d["nodes"][n]]
        lo=min(b[0][0] for b in boxes);hi=max(b[1][0] for b in boxes)
        f=min(b[0][1] for b in boxes);b=max(b[1][1] for b in boxes)
        ring=[(lo,f,0),(hi,f,0),(hi,b,0),(lo,b,0),(lo,f,0)]
        phase=ramp(t,20.8,23.5)*4
        for i in range(4):trace(p,proj(ring[i]),proj(ring[i+1]),min(1,max(0,phase-i)),AMBER,2.5)


def polygons(geo):
    if geo["type"]=="Polygon":return [geo["coordinates"]]
    return geo["coordinates"]


def formal(p,t,d):
    r=d["official"];door=r["room"]["doorways"][0];chair=r["furniture"][0];hit=chair["doorChecks"][0]
    advance=ramp(t,3.4,9.5); creep=ramp(t,9.5,16.9)
    cam=(lerp(2.26,.98,advance)-.10*creep,lerp(1.92,1.29,advance),
         lerp(.06,0,advance),math.exp(lerp(math.log(117),math.log(340),advance)+.06*creep),
         lerp(18,0,advance),lerp(48,90,advance))
    proj,depth=projector(cam);grid(p,proj,cam)
    def plot(g,edge,fill):
        for poly in polygons(g):
            for ring in poly:p.path([proj((*q,0)) for q in ring],edge,1.4,fill,True)
    plot(r["room"]["floor"],"#839ab2",None)
    for wall in r["room"]["walls"]:plot(wall["footprint"],"#7789a0","#43516c")
    plot(r["room"]["leafPlan"],"#557c92","#294454")
    open_end=[(*q,0) for q in door["segment"]]
    trace(p,*map(proj,open_end),ramp(t,0,2.0),CYAN,3)
    for q in open_end:
        a=proj(q);p.circle(*a,3.8,PANEL,CYAN,2)
    footprint_fill=blend("#38404c",AMBER,.55)
    plot(chair["footprint"],AMBER,footprint_fill)
    # The original, non-synthetic chair is shown at actual scale first.
    # Once the camera is directly above it, the solid and its projection
    # coincide on screen and the separate surface details can fade out.
    flatten=ramp(t,8.5,10.1)
    if flatten<1:
        sorted_faces=sorted(d["official_faces"],key=lambda f:sum(depth(v) for v in f[0]))
        for face,lighting in sorted_faces:
            color=blend(blend(PANEL,AMBER,lighting),footprint_fill,flatten)
            p.path([proj(v) for v in face],color,.7,color,True)
    cx,cy=chair["footprintCenter"]
    if t<8.5:
        rect_label(p,proj((cx+.19,cy+.1,.65)),"椅子",AMBER)
    else:
        rect_label(p,proj((cx+.20,cy+.18,0)),"椅子占地",AMBER)
    pair=[(*hit[k],0) for k in ("doorPoint","furniturePoint")]
    threshold=r["checks"]["doorClearance"]["thresholdM"]
    if t>.35:opening_label(p,proj(pair[0]))
    if t<8:
        p.txt(RIGHT-38,TOP+32,"比赛要求",18,MUTED,"normal","right")
        p.txt(RIGHT-38,TOP+66,f"距门口至少 {threshold:g} 米",32,CYAN,"bold","right")
    if t>=7:
        dimension(p,proj,pair,ramp(t,7,9.8),hit["distanceM"])
    if t>=9:
        base=pair[0];dv=[(b-a)/hit["distanceM"] for a,b in zip(*pair)]
        # Parallel comparison at the same scale makes the missing clearance visible.
        start=(base[0],base[1]-.24,0);end=tuple(a+threshold*v for a,v in zip(start,dv))
        a,b=proj(start),proj(end);u=ramp(t,9,10.8)
        trace(p,a,b,u,MUTED,2.2)
        for point in [a,(lerp(a[0],b[0],u),lerp(a[1],b[1],u))]:
            p.line((point[0],point[1]-6),(point[0],point[1]+6),MUTED,1.6)
        if u>.88:p.txt((a[0]+b[0])/2,a[1]+10,f"要求 {threshold:.3f} m",20,MUTED,"normal","middle")
        shortfall=hit["shortfallM"]
        if t>=10.8 and shortfall>0:
            partial=tuple(x+hit["distanceM"]*v for x,v in zip(start,dv))
            pt=proj(partial);jump=ramp(t,10.8,12.8)
            trace(p,pt,b,jump,AMBER,3.2)
            p.line((pt[0],pt[1]-7),(pt[0],pt[1]+7),AMBER,2)
            if jump>.9:p.txt((pt[0]+b[0])/2-12,pt[1]-31,f"还差 {shortfall:.3f} m",20,AMBER,"bold","middle")
    if t>13.2:
        q=ramp(t,13.2,13.9); x=RIGHT-38
        p.txt(x,TOP+30,"正式结果",17,blend(PANEL,MUTED,q),"normal","right")
        p.txt(x,TOP+60,"门口距离不足",30,blend(PANEL,AMBER,q),"bold","right")
        p.txt(x,TOP+111,"有家具  ·  在地板内  ·  未穿墙",16,blend(PANEL,MUTED,q),"normal","right")


def score_chart(p,t,d):
    s=d["score"];rows=s["cases"];n=len(rows)
    data=[("逐个零件找家具","node"),("先合并相连零件","connected"),("AI 判断哪些零件是一件","ai")]
    x0=383;step=51;size=32
    p.txt(85,116,"判断对了几个房间？",27,WHITE,"bold")
    p.circle(980,132,5,CYAN);p.txt(992,123,"判对",17,MUTED)
    p.circle(1083,132,5,AMBER);p.txt(1095,123,"判错",17,MUTED)
    for j,c in enumerate(rows):p.txt(x0+j*step+size/2,177,c["id"],15,MUTED,"mono","middle")
    def row(label,correct,y,on):
        p.txt(85,y+4,label,23,WHITE if on>0 else BLUE,"bold")
        for j,val in enumerate(correct):
            x=x0+j*step;show=min(1,max(0,on*n-j))
            p.rect(x,y,size,size,"#243756")
            if show:
                target=CYAN if val else AMBER
                p.rect(x,y+size*(1-show),size,size*show,blend("#263b56",target,show))
                if show>.99 and not val:
                    p.line((x+6,y+6),(x+size-6,y+size-6),PANEL,1.6)
                    p.line((x+size-6,y+6),(x+6,y+size-6),PANEL,1.6)
        if on>.96:p.txt(1034,y-7,f"{sum(correct)} / {n}",36,WHITE,"number")
    for i,(label,key) in enumerate(data):
        correct=[c["runs"][key]["overall"]==c["truth"]["overall"] for c in rows]
        row(label,correct,216+62*i,ramp(t,42.35+i*.7,44.55+i*.7))
    if t>46.9:
        p.line((85,406),(1185,406),"#405471",1);p.txt(85,420,"看过答案后，再补传统规则",17,MUTED)
        alt=next(r for r in s["sensitivity"]["runs"] if r["gapMm"]==5)
        values=[alt["changedRuns"].get(c["id"],c["runs"]["connected"])["overall"]==c["truth"]["overall"] for c in rows]
        row("把接头容差放宽到 5 毫米",values,460,ramp(t,47.1,48.9))
        guard=s["semanticControl"]["runs"]
        row("再加「拿不准就标待定」",[guard[c["id"]]["overall"]==c["truth"]["overall"] for c in rows],512,ramp(t,48.6,50.5))


# Scene headings only identify the current check. All substantive numeric
# results are attached to the visible room or to the scored case matrix.
SECTIONS=[
    (0, "椅子离门口够远吗？"),
    (5, "从椅子占地边缘量到门洞"),
    (10, "实测与一米要求"),
    (17, "如果软件漏掉了一把椅子呢？"),
    (23, "看近椅的接头"),
    (30, "按零件相连来找椅子"),
    (38, "按 AI 的分组来找椅子"),
    (48, "同样的十二个房间"),
    (55, "固定规则也能改进"),
]


def draw_stage(p,t,d):
    p.rect(LEFT,TOP,RIGHT-LEFT,BOTTOM-TOP,PANEL)
    with p.stage():
        p.rect(LEFT,TOP,RIGHT-LEFT,BOTTOM-TOP,PANEL)
        if t<17:formal(p,t,d)
        elif t<48:scene12(p,t-17,d)
        else:score_chart(p,42+(t-48)*5/7 if t<55 else 47+(t-55)*5/7,d)
    # Four survey-frame corners keep the edge quiet but visible.
    for x,dx in ((LEFT,1),(RIGHT,-1)):
        for y,dy in ((TOP,1),(BOTTOM,-1)):
            p.path([(x+dx*14,y),(x,y),(x,y+dy*14)],BLUE,1.5)


def render_caption_scene(t, data, text, accent, accent_color, cue_age):
    """Render one frame of the music edit. Cue age is in presentation seconds."""
    p = Painter(False)
    source = "比赛原始房间" if t < 17 else "双椅测试房间 S12" if t < 48 else "12 个构造测试房间"
    p.rect(42,29,5,29,CYAN)
    p.txt(62,25,"家具摆放检查",31,WHITE,"bold")
    p.txt(RIGHT,31,source,22,MUTED,"normal","right")
    draw_stage(p,t,data)

    # The entire line appears together, below the scale drawing. A brief
    # four-pixel rise marks the change without delaying a number or a unit.
    size = 32
    face = font(size * p.scale,"bold")
    width = face.getlength(text) / p.scale
    if width > RIGHT - LEFT:
        raise ValueError(f"字幕超出可读区域：{text}")
    x = (WIDTH - width) / 2
    baseline = 675 + 4 * (1 - ramp(cue_age, 0, .16))
    before, match, after = text.partition(accent) if accent else (text, "", "")
    for part, color in ((before,WHITE), (match,accent_color), (after,WHITE)):
        if part:
            p.draw.text(p.xy((x,baseline)),part,font=face,fill=color,anchor="ls")
            x += face.getlength(part) / p.scale
    return p.image.resize((WIDTH,HEIGHT),Image.Resampling.LANCZOS)


def compose(t,d,as_svg):
    t=max(0,min(DURATION,float(t)));p=Painter(as_svg)
    idx=max(i for i,r in enumerate(SECTIONS) if r[0]<=t)
    start,action=SECTIONS[idx]
    source="比赛原始房间" if t<17 else "S12 / 另造的测试房间" if t<48 else "12 个诊断案例"
    p.rect(42,29,5,29,CYAN)
    p.txt(62,25,"家具摆放检查",31,WHITE,"bold")
    p.txt(275,34,source,18,MUTED)
    p.txt(1237,30,action,22,WHITE,"normal","right")
    draw_stage(p,t,d)
    label=("原始三角网格 · 墙体在地板处剖切" if t<17 else
           "两把测试椅 · 家具不动，只改变被检查的零件分组" if t<48 else
           "12 个构造案例 · 各种方法共用同一套测量程序")
    p.txt(LEFT,606,label,15,MUTED)
    p.txt(RIGHT,606,"建筑几何 ｜ 任务 04",15,BLUE,"normal","right")
    if as_svg:
        p.items.append("</svg>");return "".join(p.items)
    return p.image.resize((WIDTH,HEIGHT),Image.Resampling.LANCZOS)


def render_frame(t,data):
    return compose(t,data,False)


def render_svg(t,data):
    return compose(t,data,True)
