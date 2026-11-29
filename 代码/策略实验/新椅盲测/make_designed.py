"""Build anonymous input and a separate construction oracle, using integer millimetres."""

import hashlib
import json
import math
import random
from pathlib import Path


OUT = Path(__file__).resolve().parent
PASS, FAIL, UNKNOWN = "通过", "不通过", "信息不足"
BRIEF = (
    "坐标、门洞区间与阈值的单位是米，z 轴向上。房间地面为 [0,width]×[0,depth]，"
    "左墙位于 x=0，后墙位于 y=depth，右墙位于 x=width，y=0 一侧无墙。"
    "墙厚 0.20 米且向室外延伸，门洞净高 2.10 米。节点由实心轴对齐长方体组成。"
    "判断是否至少有一把椅子、各把椅子的实际投影是否在地面内、其投影边界至最近左墙门洞线段"
    "的平面距离是否达到阈值、椅子实体是否与墙体正体积相交。接触边界允许。"
    "报告已确认椅子的节点分组、未能判定的候选节点、已确认件数与已确认椅子的最小门距。"
)


def chair_parts():
    seat = [(-220, -215, 424, 220, 215, 458)]
    frame = []
    for x in (-176, 176):
        for y in (-170, 170):
            frame.append((x-17, y-17, 0, x+17, y+17, 430))
        frame.append((x-17, 153, 425, x+17, 187, 848))
    frame.append((-193, 157, 674, 193, 191, 804))
    return seat, frame


def place(boxes, x, y, quarter_turn=0):
    def turn(u, v):
        return ((u, v), (-v, u), (-u, -v), (v, -u))[quarter_turn]

    out = []
    for x0, y0, z0, x1, y1, z1 in boxes:
        u, v = turn(x0, y0)
        p, q = turn(x1, y1)
        out.append((x+min(u,p), y+min(v,q), z0, x+max(u,p), y+max(v,q), z1))
    return out


def scene(title, rationale, objects, groups, uncertain=(), complete=True,
          openings=((450, 1450),), threshold=800):
    return dict(title=title, rationale=rationale, objects=objects, groups=groups,
                uncertain=uncertain, complete=complete, openings=openings, threshold=threshold)


def constructs():
    seat, frame = chair_parts()
    plain = seat + frame
    control = scene(
        "两把朝向不同的四腿靠背椅",
        "一把合并导出，另一把的座面与腿背架拆成两件导出。每把各有一块座面、四条腿和独立靠背。",
        {"oak": place(plain, 1990, 1135), "white_pan": place(seat, 3470, 2730, 1),
         "white_frame": place(frame, 3470, 2730, 1)},
        [["oak"], ["white_pan", "white_frame"]])

    arms = [(-276, y, 390, 276, y+35, 425) for y in (-127, 116)]
    for x0, x1 in ((-332, -223), (223, 332)):
        arms.append((x0, -172, 603, x1, 194, 638))
        for y in (-126, 117):
            arms.append((x0+38, y, 400, x1-38, y+29, 609))
    cabinet = [(-150,-310,0,150,310,130), (-150,-310,128,-122,310,1540),
               (122,-310,128,150,310,1540), (-150,285,128,150,310,1540)]
    cabinet.extend([(-149,-310,z,149,310,z+24) for z in (385, 830, 1518)])
    armchair = scene(
        "伸出座板的扶手与旁侧开架柜",
        "横撑把左右扶手接到椅座下，扶手最外侧比座面更靠门。旁侧高柜连续侧板及多层搁板可辨，"
        "与椅子间有空气间隙。",
        {"lounge": place(plain, 1005, 1010), "armset": place(arms, 1005, 1010),
         "shelf": place(cabinet, 1560, 1030)}, [["lounge", "armset"]])

    base = [(-440, -36, 15, 440, 36, 62), (-38, -370, 15, 38, 370, 62),
            (-48, -48, 39, 48, 48, 435)]
    base.extend([(x-26, -28, 0, x+26, 28, 24) for x in (-411, 411)])
    base.extend([(-28, y-24, 0, 28, y+24, 24) for y in (-344, 344)])
    bucket = [(-220,-215,429,220,215,468), (-178,165,457,-143,208,805),
              (143,165,457,178,208,805), (-215,172,650,215,208,804)]
    pedestal = scene(
        "十字底脚旋转椅靠近左侧实墙",
        "靠背和座面安装在同一中央支柱上。座板完整位于房间内，十字脚朝左的一端伸进门洞以外的实墙。",
        {"hub": place(base, 390, 2755), "shell": place(bucket, 390, 2755)}, [["hub","shell"]])

    sleds = []
    for xa, xb in ((-240,-200), (200,240)):
        sleds.append([(xa,-244,0,xb,237,34), (xa,-201,22,xb,-165,438),
                      (xa,170,23,xb,206,804)])
    boards = [(-216,-215,424,216,215,454), (-217,174,655,217,204,805)]
    sled = scene(
        "双门洞旁的雪橇底椅",
        "两侧的连续地面滑杆、立管、座板和背板形成同一椅。较近的是第二个门洞，"
        "其到滑杆外侧的距离恰好等于阈值。",
        {"left": place(sleds[0],1040,2420), "right": place(sleds[1],1040,2420),
         "boards": place(boards,1040,2420)}, [["left","right","boards"]],
        openings=((300,860),(2350,3100)))

    slat_frame = []
    for x in (-162, 162):
        slat_frame.append((x-16,-211,394,x+16,211,425))
        for y in (-170,170):
            slat_frame.append((x-15,y-15,0,x+15,y+15,402))
        slat_frame.append((x-15,155,400,x+15,185,825))
    slat_frame.append((-181,157,665,181,186,794))
    slatted = {"rack": place(slat_frame,2730,160)}
    for idx, y in enumerate((-202,-117,-32,53,138)):
        slatted[f"slat_{idx}"] = place([(-205,y,422,205,y+68,450)],2730,160)
    deck = scene(
        "开敞边缘的一把五条板椅",
        "五条座面板分别建模，依次固定在两条共同支撑轨上，另有靠背和四腿。"
        "前部越出地面矩形的 y=0 边，这一侧为敞口。",
        slatted, [list(slatted)])

    halves = [[(-214,-210,425,-9,210,460)], [(9,-210,425,214,210,460)]]
    shared = [(-205,sy,388,205,sy+35,427) for sy in (-179,145)]
    for x in (-165,165):
        shared.append((x-16,-176,0,x+16,-145,397))
        shared.append((x-16,147,0,x+16,178,815))
    shared.append((-184,150,667,184,180,804))
    row, row_groups = {}, []
    for label, x in (("first", 2080), ("second", 2550)):
        group = []
        for suffix, part in zip(("a", "b", "frame"), [*halves,shared]):
            key = label + suffix
            row[key] = place(part, x, 1650)
            group.append(key)
        row_groups.append(group)
    twins = scene(
        "并排的两把分半座面椅",
        "每把的两瓣座面留有 18 毫米中缝，并各自固定到同一组两根横梁和靠背架。"
        "相邻两把座面相隔 42 毫米，两个底架完全独立。",
        row, row_groups)

    table_or_stool = [(-205,-205,420,205,205,453), (-48,-48,36,48,48,425),
                      (-154,-154,0,154,154,44)]
    ambiguity = scene(
        "一把靠背椅及一件低矮方台",
        "靠背椅可确证。门边方台有台面、支柱及底盘，高宽同时符合边几和无靠背凳，"
        "构造不给用途标签。真值门距仅统计已确认椅子。",
        {"seat": place(plain,1850,1700,3), "low": place(table_or_stool,605,1250)},
        [["seat"]], uncertain=["low"])

    platform = [(-610,-430,0,610,430,90)]
    incomplete = scene(
        "仅见低踏台的局部候选清单",
        "仅列出一块 1.22×0.86 米、高 0.09 米的实心踏台，没有可确证的椅子。"
        "导出记录明示候选清单不完整，无法由清单断定全场无椅。",
        {"step": place(platform,2830,2315)}, [], complete=False)
    return [control, armchair, pedestal, sled, deck, twins, ambiguity, incomplete]


def outline(boxes):
    """Enumerate the exterior AND hole edges of the exact union of XY projections."""
    xs = sorted({b[i] for b in boxes for i in (0,3)})
    ys = sorted({b[i] for b in boxes for i in (1,4)})
    filled = set()
    for i, (x, xx) in enumerate(zip(xs,xs[1:])):
        for j, (y, yy) in enumerate(zip(ys,ys[1:])):
            if any(b[0] <= x < xx <= b[3] and b[1] <= y < yy <= b[4] for b in boxes):
                filled.add((i,j))
    for i, j in filled:
        x, xx, y, yy = xs[i], xs[i+1], ys[j], ys[j+1]
        for neighbour, edge in (((i-1,j), (x,y,x,yy)), ((i+1,j),(xx,y,xx,yy)),
                                ((i,j-1),(x,y,xx,y)), ((i,j+1),(x,yy,xx,yy))):
            if neighbour not in filled:
                yield edge


def wall_panels(width, depth, height, openings):
    yield (width,0,0,width+200,depth,height)
    yield (-200,depth,0,width+200,depth+200,height)
    start = 0
    for lo, hi in openings:
        if start < lo:
            yield (-200,start,0,0,lo,height)
        yield (-200,lo,2100,0,hi,height)
        start = hi
    if start < depth:
        yield (-200,start,0,0,depth,height)


def is_joined(boxes):
    """A constructed chair must be connected by volumetric joints or shared faces."""
    visited, pending = {0}, [0]
    while pending:
        a = boxes[pending.pop()]
        for i, b in enumerate(boxes):
            if i in visited:
                continue
            overlap = [min(a[k+3],b[k+3])-max(a[k],b[k]) for k in range(3)]
            if min(overlap) >= 0 and sum(length > 0 for length in overlap) >= 2:
                visited.add(i)
                pending.append(i)
    return len(visited) == len(boxes)


def oracle(s, ids, width, depth, height):
    walls = list(wall_panels(width, depth, height, s["openings"]))
    fit, clear_wall, nearest_squared = True, True, None
    for members in s["groups"]:
        bodies = [b for key in members for b in s["objects"][key]]
        assert is_joined(bodies), s["title"]
        fit &= all(0 <= b[0] and b[3] <= width and 0 <= b[1] and b[4] <= depth for b in bodies)
        for b in bodies:
            if any(all(max(b[k],w[k]) < min(b[k+3],w[k+3]) for k in range(3)) for w in walls):
                clear_wall = False
        for x0,y0,x1,y1 in outline(bodies):
            dx = max(0, x0, -x1)
            for lo,hi in s["openings"]:
                dy = max(0,lo-y1,y0-hi)
                dsq = dx*dx + dy*dy
                nearest_squared = dsq if nearest_squared is None else min(dsq, nearest_squared)
    unresolved = bool(s["uncertain"]) or not s["complete"]
    def geometry_status(holds):
        if not holds:
            return FAIL
        return UNKNOWN if unresolved or not s["groups"] else PASS
    statuses = {
        "count": PASS if s["groups"] else UNKNOWN if unresolved else FAIL,
        "footprint": geometry_status(fit),
        "doorClearance": geometry_status(nearest_squared is None or nearest_squared >= s["threshold"]**2),
        "wallPenetration": geometry_status(clear_wall),
    }
    return dict(title=s["title"], rationale=s["rationale"],
                groups=[[ids[key] for key in g] for g in s["groups"]],
                uncertain=[ids[key] for key in s["uncertain"]],
                count=len(s["groups"]), minimumM=None if nearest_squared is None else math.sqrt(nearest_squared)/1000,
                statuses=statuses, overall=next((v for v in (FAIL,UNKNOWN) if v in statuses.values()),PASS))


def build():
    rng = random.Random(923621719)
    width, depth, height = 4600, 3800, 2900
    allocated = set()
    def allocate(prefix):
        while True:
            value = prefix + hashlib.sha256(rng.randbytes(16)).hexdigest()[:13]
            if value not in allocated:
                allocated.add(value)
                return value
    def metres(corner):
        return [v/1000 for v in corner]
    inputs, truths = [], []
    scenes = constructs()
    rng.shuffle(scenes)
    for s in scenes:
        cid = allocate("c")
        ids = {key:allocate("n") for key in s["objects"]}
        nodes = []
        for key, boxes in s["objects"].items():
            assert all(all(b[k] < b[k+3] for k in range(3)) for b in boxes)
            material = [[metres(b[:3]),metres(b[3:])] for b in boxes]
            rng.shuffle(material)
            nodes.append({"id":ids[key], "boxes":material})
        rng.shuffle(nodes)
        room = dict(depth=depth/1000,height=height/1000,width=width/1000,
                    leftOpenings=[metres(o) for o in s["openings"]])
        inputs.append(dict(id=cid,nodes=nodes,room=room,doorThresholdM=s["threshold"]/1000,
                           inventory={"candidateListComplete":s["complete"]}))
        truths.append(dict(id=cid, **oracle(s,ids,width,depth,height)))
    return {"schema":1,"brief":BRIEF,"cases":inputs}, {"schema":1,"cases":truths}


if __name__ == "__main__":
    for filename, bundle in zip(("designed_inputs.json", "designed_truth.json"), build()):
        data = (json.dumps(bundle, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        path = OUT / filename
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"既有文件内容与本次不同：{path}")
        if not path.exists():
            path.write_bytes(data)
