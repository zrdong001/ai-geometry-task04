"""Pre-register a synthetic diagnostic suite. No solver or AI outputs are read."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import math
import random

HERE=Path(__file__).resolve().parent
P,F,U="通过","不通过","信息不足"
KEYS=("count","footprint","doorClearance","wallPenetration")


def box(x0,y0,z0,x1,y1,z1):
    return [[round(v,6) for v in vs] for vs in ((x0,y0,z0),(x1,y1,z1))]


def chair(x,y,style="whole",width=.44,depth=.48,seat=.40,back=True,join_gap=0.):
    """Each design is one manufactured chair. Only its anonymous exported nodes go to cases.json."""
    l,r=x-width/2,x+width/2
    f,b=y-depth/2,y+depth/2
    parts=[box(l,f,seat,r,b,seat+.055)]
    parts.extend(box(a,c,0,a+.045,c+.045,seat-join_gap) for a,c in product((l,r-.045),(f,b-.045)))
    if back:
        parts.extend([box(l,b-.045,seat+.055,l+.045,b,seat+.37),
                      box(r-.045,b-.045,seat+.055,r,b,seat+.37),
                      box(l+.045,b-.045,seat+.26,r-.045,b,seat+.37)])
    if style=="whole":return [parts]
    if style=="split":return [[v] for v in parts]
    if style=="modules":return [[parts[0]],parts[1:5],parts[5:]] if back else [[parts[0]],parts[1:5]]
    raise ValueError(style)


def room(width=4.8,depth=4.,height=3.,openings=((.45,1.45),)):
    return {"width":width,"depth":depth,"height":height,"leftOpenings":[list(o) for o in openings]}


def wallboxes(r):
    w,d,h=r["width"],r["depth"],r["height"]
    panels=[]; prev=0.
    for lo,hi in r["leftOpenings"]:
        if lo>prev:panels.append(box(-.2,prev,0,0,lo,h))
        panels.append(box(-.2,lo,2.1,0,hi,h));prev=hi
    if prev<d:panels.append(box(-.2,prev,0,0,d,h))
    return panels+[box(-.2,d,0,w+.2,d+.2,h),box(w,0,0,w+.2,d,h)]


def truth_geometry(nodes,groups,unknown,r,threshold,complete):
    """Independent design oracle: rectangular seat outlines and axis-aligned material intervals."""
    by_id={n["id"]:n["boxes"] for n in nodes}
    minimum=None; inside=True; penetration=False
    for group in groups:
        bodies=[b for key in group for b in by_id[key]]
        xmin,ymin=[min(b[0][i] for b in bodies) for i in (0,1)]
        xmax,ymax=[max(b[1][i] for b in bodies) for i in (0,1)]
        # All designed seats have a physical full, rectangular seat at these extrema.
        assert any(b[0][:2]==[xmin,ymin] and b[1][:2]==[xmax,ymax] for b in bodies)
        inside &= xmin>=0 and ymin>=0 and xmax<=r["width"] and ymax<=r["depth"]
        penetration |= any(all(min(a[1][i],b[1][i])-max(a[0][i],b[0][i])>1e-9 for i in range(3))
                           for a in bodies for b in wallboxes(r))
        for low,high in r["leftOpenings"]:
            # Distance between each actual boundary edge and the vertical doorway segment.
            dy=max(0.,low-ymax,ymin-high)
            dx=max(0.,xmin,-xmax)
            distance=min(math.hypot(abs(x),dy) for x in (xmin,xmax))
            distance=min(distance,*(math.hypot(dx,max(0.,low-y,y-high)) for y in (ymin,ymax)))
            minimum=distance if minimum is None else min(minimum,distance)
    unresolved=bool(unknown) or not complete
    def state(valid):return F if not valid else U if unresolved or not groups else P
    statuses=dict(zip(KEYS,[P if groups else U if unresolved else F,state(inside),
                            state(minimum is None or minimum+1e-8>=threshold),state(not penetration)]))
    return {"groups":groups,"uncertain":unknown,"count":len(groups),"statuses":statuses,
            "overall":F if F in statuses.values() else U if U in statuses.values() else P,
            "minimumM":minimum}


def design():
    return [
        ("单节点座椅，恰好达到要求", room(),1.,[chair(1.22,.95)],[],[],True),
        ("单件近门，小房间",room(4.2,3.6,2.8),1.,[chair(.69,1.42)],[],[],True),
        ("分件座椅，中心法会放行",room(),1.,[chair(1.1,.95,"split",width=.48)],[],[],True),
        ("两家具、两门洞、较宽房间",room(6.2,4.6,3.,((.4,1.3),(2.8,3.7))),.8,
         [chair(1.55,.9,"modules"),chair(.87,3.12,"split")],[],[],True),
        ("侧边相贴的两张独立座椅",room(),1.,[chair(1.65,1.20,"split"),chair(2.09,1.20,"split")],[],[],True),
        ("近门椅漏导出小连接件，另有完整远椅",room(),1.,
         [chair(.98,.95,"split",join_gap=.004),chair(2.52,2.7)],[],[],True),
        ("完整椅背碰到固定墙饰",room(),1.,[chair(1.9,3.74,depth=.50)],
         [[box(1.70,3.99,.68,2.10,4.04,.75)]],[],True),
        ("整椅嵌入右墙",room(),1.,[chair(4.62,2.0,"modules")],[],[],True),
        ("确认的空房间",room(),1.,[],[],[],True),
        ("导出清单不全，没有可确认座具",room(),1.,[],[],[],False),
        ("无功能证据的落地实心块",room(),1.,[],[],[[box(1.42,.9,0,1.90,1.36,.43)]],True),
        ("高座面，有限门段与自定义净距",room(5.3,4.3,3.3,((.35,1.25),)),1.30,
         [chair(1.22,2.55,"modules",seat=.65)],[],[],True),
    ]


def serialize(data):
    return (json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf-8")


def frozen(name,data):
    raw=serialize(data);path=HERE/name
    if path.exists() and path.read_bytes()!=raw:raise ValueError("Frozen file differs: "+name)
    if not path.exists():path.write_bytes(raw)
    return sha256(raw).hexdigest()


def main():
    rng=random.Random(470126)
    specs=design();rng.shuffle(specs)
    cases=[]; truths=[]
    for ii,(title,r,th,products,fixed,unresolved,complete) in enumerate(specs,1):
        nodes=[];groups=[];uncertain=[]
        codes=iter(rng.sample(range(100,999),100))
        def add(bs):
            key=f"p{next(codes)}";nodes.append({"id":key,"boxes":bs});return key
        groups.extend([add(bs) for bs in product_nodes] for product_nodes in products)
        for bs in fixed:add(bs)
        for bs in unresolved:uncertain.append(add(bs))
        rng.shuffle(nodes)
        key=f"S{ii:02d}"
        cases.append({"id":key,"room":r,"doorThresholdM":th,"inventory":{"candidateListComplete":complete},"nodes":nodes})
        truths.append({"id":key,"title":title,**truth_geometry(nodes,groups,uncertain,r,th,complete)})
    brief=("米制房间坐标：X自左墙向右，Y自前边向后，Z自地板向上。匿名节点中可能有完整或拆分的单人椅/凳，"
           "以及与家具偶然相接的固定墙饰；每张有独立座面与支撑的单人座具单列。装配导出会漏掉毫米级接头。"
           "若完整用途无法从证据区分（例如无细部实心块既可能是坐凳也可能是设施底座），将该节点列为uncertain。"
           "candidateListComplete=false表示可能有未导出物品。仅识别归组，不用预测检查结果。")
    h=frozen("cases.json",{"schema":1,"brief":brief,"cases":cases})
    t=frozen("truth.json",{"inputSha256":h,"reference":"设计者在构造场景时登记的归属，独立矩形边距与箱体交叠公式","cases":truths})
    p=frozen("protocol.json",{"inputSha256":h,"truthSha256":t,"seed":470126,"caseCount":len(cases),"design":"人工构造的诊断集，无总体抽样推断。",
        "roleRule":"逐节点使用正式主程序的落地高度、长宽高比例先验。已绑定的房间轴和范围三种方法共用；无候选且有节点时保留未知。",
        "contactRule":"仅添加一步：先以 1 mm 的各轴间隙容差合并接触连通节点，再施加相同先验。固定阈值，未用答案调参。",
        "commonKernel":"各计划给出归组，组内置为盒体实体几何并集，四项均由相同 inspect_room 计算。候选清单不全或未决节点按相同方式传递。",
        "reference":"独立生成器的装配分组、矩形座面四边和有限门段距离、箱体与墙实心材料相交、完整性标记。判分前冻结。",
        "metrics":["每例整组与未决集合完全一致","逐项四状态判定正确数","综合正确数","真值不通过却报通过","真值通过却报不通过","综合信息不足","真值信息不足却报通过"],
        "planValidation":"每个输入案例恰有一个答卷；每个ID只能出现在一个组或未决集合内；未入组也未标未决表示排除。失配或错误输入直接报错，不默默修正。",
        "limitations":"共享房间结构和水平箱体几何。接触连通是一个常见固定归组基线，并非所有非AI方法。未评估任意曲面家具、实时模型延迟或总体准确率。"})
    print("cases",h,"truth",t,"protocol",p)


if __name__=="__main__":main()
