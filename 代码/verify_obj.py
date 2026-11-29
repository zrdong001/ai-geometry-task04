"""复算第 04 题原始房间。仅用 Python 标准库，默认从随包 ZIP 读取，只向 stdout 输出。"""

import argparse
import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile


OBJ_MEMBER = "AI-Geometry-Models/OBJ/AI_Geometry_Input.obj"
DEFAULT_ZIP = Path(__file__).resolve().parents[1] / "模型资料" / "AI-Geometry-Models.zip"


def read_faces(raw):
    """OBJ 的正顶点索引在各对象间连续；每面保留实际引用的坐标。"""
    points = []
    objects = defaultdict(list)
    current = None
    for line in raw.decode("utf-8-sig").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        tag = fields[0]
        if tag == "o":
            current = fields[1]
        elif tag == "v":
            points.append(tuple(Decimal(n) for n in fields[1:4]))
        elif tag == "f" and current and current.startswith("C"):
            ids = [int(item.partition("/")[0]) for item in fields[1:]]
            if 0 in ids:
                raise ValueError("OBJ 的顶点索引不应为零")
            objects[current].append(tuple(points[i - 1 if i > 0 else i] for i in ids))
    return objects


def vertices(faces):
    return {p for face in faces for p in face}


def bounds(points):
    return [(min(axis), max(axis)) for axis in zip(*points)]


def component_count(faces):
    neighbors = defaultdict(set)
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            neighbors[a].add(b)
            neighbors[b].add(a)
    unseen = set(neighbors)
    count = 0
    while unseen:
        count += 1
        stack = [unseen.pop()]
        while stack:
            added = neighbors[stack.pop()] & unseen
            stack.extend(added)
            unseen -= added
    return count


def check_floor(faces, width, depth):
    """两块真实顶面三角形以矩形对角线为共同边，合成完整矩形。"""
    tops = [set(face) for face in faces if all(p[2] == 0 for p in face)]
    corners = {(x, y, 0) for x in (0, width) for y in (0, depth)}
    if len(tops) != 2 or any(len(face) != 3 for face in tops) or set.union(*tops) != corners:
        raise ValueError("地板顶面不能按两三角形矩形验证")
    shared = tops[0] & tops[1]
    if len(shared) != 2 or any(len({p[k] for p in shared}) != 2 for k in (0, 1)):
        raise ValueError("顶面两三角形没有共用对角线")


def opening_segments(faces, depth):
    """在内墙面与地板顶面的交线上，求实体墙边线的补集。"""
    solid = set()
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            if a[0] == b[0] == a[2] == b[2] == 0 and a[1] != b[1]:
                solid.add(tuple(sorted((a[1], b[1]))))
    merged = []
    for lo, hi in sorted(solid):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    if not merged or merged[0][0] != 0 or merged[-1][1] != depth:
        raise ValueError("无法从完整的左墙底边提取开口")
    return [(left[1], right[0]) for left, right in zip(merged, merged[1:])]


def review(archive):
    with ZipFile(archive) as model:
        raw = model.read(OBJ_MEMBER)
    source = read_faces(raw)
    floor_x, floor_y, floor_z = bounds(vertices(source["C001"]))
    width, depth = floor_x[1] - floor_x[0], floor_y[1] - floor_y[0]

    def room(point):
        return floor_x[1] - point[0], floor_y[1] - point[1], point[2] - floor_z[1]

    objects = {name: [tuple(map(room, face)) for face in faces] for name, faces in source.items()}
    check_floor(objects["C001"], width, depth)
    chair = objects["C040"]
    points = vertices(chair)
    count = component_count(chair)
    contacts = [face for face in chair if all(p[2] == 0 for p in face)]
    if component_count(contacts) != 4 or count != 1:
        raise ValueError("当前网格与经形状辨识的单椅（四个接地支脚）不一致")

    (xmin, xmax), (ymin, ymax), zrange = chair_bounds = bounds(points)
    contained = 0 <= xmin <= xmax <= width and 0 <= ymin <= ymax <= depth
    wall_gaps = []
    for name in ("C002", "C003", "C004"):
        wall_bounds = bounds(vertices(objects[name]))
        # 一条坐标轴有正间隙即可证明两实体不相交。重叠的包围盒无法反证穿墙。
        gap = max(max(wlo - chi, clo - whi) for (clo, chi), (wlo, whi) in zip(chair_bounds, wall_bounds))
        if gap <= 0:
            raise ValueError(f"{name} 缺少严格分离轴，当前证法不能判断是否穿墙")
        wall_gaps.append(gap)

    openings = opening_segments(objects["C002"], depth)
    if len(openings) != 1:
        raise ValueError("源场景与单个门洞的审查约定不一致")
    front, back = openings[0]
    # 所有面投影均位于 X >= xmin。找到其上且 Y 位于门段的真实顶点，即达到下界。
    witnesses = sorted({p[:2] for p in points if p[0] == xmin and front <= p[1] <= back})
    if xmin < 0 or not witnesses:
        raise ValueError("在门洞线段上没有找到可达到全局距离下界的见证点")
    near = witnesses[0]
    distance = near[0]
    center_x, center_y = (xmin + xmax) / 2, (ymin + ymax) / 2
    naive = (center_x**2 + (center_y - (front + back) / 2) ** 2).sqrt()

    def status(passed):
        return "PASS" if passed else "FAIL"

    def m(value):
        return f"{value:.6f}".rstrip("0").rstrip(".") if value else "0"

    return {
        "sourceFormat": "OBJ",
        "sourceSha256": hashlib.sha256(raw).hexdigest(),
        "method": "读取原始 OBJ 的真实网格面和顶点，用矩形凸性核查落界、用分离轴核查墙体、用可达到的距离下界核查门洞净距。",
        "reasoning": [
            f"README 给出米制和 C 房间清单。C001 上表面两三角形拼成 {m(width)} × {m(depth)} m 的矩形；坐标取 X={m(floor_x[1])}−OBJ.x，Y={m(floor_y[1])}−OBJ.y，Z=OBJ.z−{m(floor_z[1])}。C002 含落地开口，C003 含高窗开口，C004 邻接画框。",
            f"C040 为一个连通的椅子网格，四组接地面，上方有椅面及抬高的椅背。全部实体面的顶点给出 X=[{m(xmin)},{m(xmax)}]、Y=[{m(ymin)},{m(ymax)}]、Z=[{m(zrange[0])},{m(zrange[1])}] m。所有顶点都在凸的地板轮廓内，所以整个椅子投影均在界内。",
            f"沿 C002 的内墙面与地板顶面的交线合并实墙底边，补集仅有 X=0、Y=[{m(front)},{m(back)}] m 的一个门洞底边。",
            f"全椅的 X 坐标下界是 {m(xmin)} m，到 X=0 的门段至少这么远。真实椅面顶点投影 ({m(near[0])},{m(near[1])}) 与门段点 (0,{m(near[1])}) 达到该下界。",
            f"分别以坐标轴分离椅子与 C002（左）、C003（后）、C004（右）三堵墙，严格正间隙依次为 {', '.join(m(x) for x in wall_gaps)} m，故穿墙体积为零。",
        ],
        "checks": {
            "count": {"status": status(count >= 1), "value": count},
            "footprint": {"status": status(contained), "value": contained},
            "door": {"status": status(distance >= 1), "value": float(distance)},
            "wall": {"status": "PASS", "value": False},
        },
        "naive": {
            "label": "椅子水平包围盒中心到门洞底边中点的平面距离",
            "valueM": round(float(naive), 9),
            "verdict": status(naive >= 1),
        },
        "door": {
            "distanceM": float(distance),
            "chairPoint": [float(n) for n in near],
            "doorPoint": [0.0, float(near[1])],
        },
        "limitations": "家具身份由 README 与网格形状联合确认。此证法针对这份静态模型。净距取门洞内墙面底边，未扣门框。中心间距只作对照。wall.value 表示是否发生正体积穿墙。",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=DEFAULT_ZIP)
    args = parser.parse_args()
    print(json.dumps(review(args.archive), ensure_ascii=False, indent=2))
