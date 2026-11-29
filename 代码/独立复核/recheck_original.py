"""从随包 ZIP 独立复核第 04 题的原始 OBJ 和 GLB。运行说明见同目录 README.md。"""

import argparse
import hashlib
import json
import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from shapely import union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points


DEFAULT_ZIP = Path(__file__).resolve().parents[2] / "模型资料" / "AI-Geometry-Models.zip"
EPS = 1e-6  # 米，仅用于识别同一底面及忽略浮点导出产生的微小线段。
ORIGINAL_WALLS = {"C002": "左墙", "C003": "后墙", "C004": "右墙"}
ORIGINAL_ROOM_NODES = {
    "C001", "C002", "C003", "C004", "C005", "C006", "C007",
    "C011", "C012", "C020", "C021", "C030", "C031", "C040",
}


def read_obj(raw):
    vertices = []
    groups = {}
    for row in raw.decode("utf-8-sig").splitlines():
        fields = row.partition("#")[0].split()
        if not fields:
            continue
        if fields[0] == "o":
            current = groups.setdefault(fields[1], [])
        elif fields[0] == "v":
            vertices.append([float(x) for x in fields[1:4]])
        elif fields[0] == "f":
            indices = [int(item.split("/")[0]) for item in fields[1:]]
            if 0 in indices:
                raise ValueError("OBJ 顶点索引超出约定")
            corners = [vertices[i - 1 if i > 0 else i] for i in indices]
            current.extend([corners[0], corners[i], corners[i + 1]]
                           for i in range(1, len(corners) - 1))
    return {name: np.array(faces) * [-1, -1, 1] for name, faces in groups.items()}


def read_glb(raw):
    if struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
        raise ValueError("需要原始 glTF 2.0 二进制文件")
    json_length, json_type = struct.unpack_from("<I4s", raw, 12)
    bin_start = 20 + json_length
    bin_length, bin_type = struct.unpack_from("<I4s", raw, bin_start)
    if json_type != b"JSON" or bin_type != b"BIN\0":
        raise ValueError("GLB 缺少 JSON 或 BIN 数据块")
    doc = json.loads(raw[20:bin_start])
    blob = memoryview(raw)[bin_start + 8:bin_start + 8 + bin_length]

    def accessor(index):
        spec = doc["accessors"][index]
        view = doc["bufferViews"][spec["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[spec["componentType"]])
        width = {"SCALAR": 1, "VEC3": 3}[spec["type"]]
        offset = spec.get("byteOffset", 0) + view.get("byteOffset", 0)
        stride = view.get("byteStride", dtype.itemsize * width)
        return np.ndarray((spec["count"], width), dtype, blob, offset, (stride, dtype.itemsize))

    groups = {}
    for node in doc["nodes"]:
        if set(node) != {"name", "mesh"}:
            raise ValueError("原题复核只处理这份已烘焙、无节点变换的 GLB")
        triangles = []
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            if primitive.get("mode", 4) != 4:
                raise ValueError("原始 GLB 预期为三角网格")
            points = accessor(primitive["attributes"]["POSITION"]).astype("float64")
            triangles.extend(points[accessor(primitive["indices"]).reshape(-1, 3)])
        groups[node["name"]] = np.array(triangles)[:, :, [0, 2, 1]] * [1, -1, 1]
    return groups


def bounds(triangles):
    vertices = triangles.reshape(-1, 3)
    return vertices.min(axis=0), vertices.max(axis=0)


def footprint(triangles):
    polygons = [Polygon(triangle[:, :2]) for triangle in triangles]
    return union_all([polygon for polygon in polygons if polygon.area > 1e-15])


def at_floor(triangles):
    return triangles[np.max(abs(triangles[:, :, 2]), axis=1) < EPS]


def room_meshes(scene):
    room = {name: mesh for name, mesh in scene.items() if name.startswith("C")}
    if set(room) != ORIGINAL_ROOM_NODES:
        raise ValueError("C 组节点与原始模型的 14 项清单不符，请复核模型版本")
    floors, walls = [], []
    for name, mesh in room.items():
        low, high = bounds(mesh)
        width, depth, height = high - low
        if width > 3 and depth > 3 and height < .2:
            floors.append(name)
        if min(width, depth) < .21 and max(width, depth) > 3 and height > 2.99:
            walls.append(name)
    if floors != ["C001"] or set(walls) != set(ORIGINAL_WALLS):
        raise ValueError("地板或三堵墙的形状与原题对象对应关系不符")
    low, high = bounds(room[floors[0]])
    origin = np.array([low[0], low[1], high[2]])
    return {name: triangles - origin for name, triangles in room.items()}


def floor_openings(mesh, wall, floor_bounds):
    # 取墙体底面投影，从室内墙面与地板的交线上扣除所有实墙段。
    low, high = bounds(mesh)
    x0, y0, x1, y1 = floor_bounds
    if wall == "左墙":
        points = [(high[0], y0), (high[0], y1)]
    elif wall == "右墙":
        points = [(low[0], y0), (low[0], y1)]
    else:
        points = [(x0, low[1]), (x1, low[1])]
    gaps = LineString(points).difference(footprint(at_floor(mesh)))
    return [line for line in getattr(gaps, "geoms", [gaps]) if line.length > EPS]


def values(seq):
    return [round(float(x), 12) for x in seq]


def measure(scene):
    room = room_meshes(scene)
    floor = footprint(at_floor(room["C001"]))
    chairs = []
    for name, mesh in room.items():
        if name == "C001" or name in ORIGINAL_WALLS:
            continue
        feet = footprint(at_floor(mesh))
        parts = list(getattr(feet, "geoms", [feet]))
        if sum(p.area > 0 for p in parts) == 4:
            chairs.append(name)
    if chairs != ["C040"]:
        raise ValueError("原题唯一四足落地的座椅与 C040 不符")
    chair = room[chairs[0]]
    chair_plan = footprint(chair)
    chair_low, chair_high = bounds(chair)
    walls, doors = [], []
    for name, wall in ORIGINAL_WALLS.items():
        low, high = bounds(room[name])
        gap = float(np.maximum(low - chair_high, chair_low - high).max())
        if gap <= EPS:
            raise ValueError(f"{name} 缺少可证明无交集的分离轴")
        walls.append({"id": name, "wall": wall, "separatingGapM": round(gap, 12),
                      "intersectionVolumeM3": 0})
        doors.extend((name, opening) for opening in floor_openings(room[name], wall, floor.bounds))
    if len(doors) != 1:
        raise ValueError("三堵墙的底边未检出原题的一处门洞")
    door_wall, door_segment = doors[0]
    distance = chair_plan.boundary.distance(door_segment)
    seat_point, door_point = nearest_points(chair_plan.boundary, door_segment)
    x0, y0, x1, y1 = chair_plan.bounds
    plan_center = Point((x0 + x1) / 2, (y0 + y1) / 2)
    outside = chair_plan.difference(floor).area
    return {
        "roomNodeCount": len(room), "furniture": chairs, "separateFeet": 4,
        "floorAreaM2": round(floor.area, 12), "chairBoundsXYXYM": values(chair_plan.bounds),
        "chairFootprintM2": round(chair_plan.area, 12), "outsideFloorM2": round(outside, 12),
        "walls": walls, "doorWall": door_wall, "doorSegmentM": [values(p) for p in door_segment.coords],
        "nearestPairM": [values(seat_point.coords[0]), values(door_point.coords[0])],
        "clearanceM": round(distance, 12), "shortfallM": round(max(0., 1 - distance), 12),
        "centerToDoorMidpointM": round(plan_center.distance(door_segment.centroid), 12),
        "checks": {"家具至少一件": "通过" if chairs else "不通过",
                   "占地位于地板内": "通过" if floor.covers(chair_plan) else "不通过",
                   "距门至少1米": "通过" if distance >= 1 else "不通过",
                   "穿墙检查": "通过"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--output", type=Path, help="另存 UTF-8 JSON。默认只打印结果。")
    args = parser.parse_args()
    result = {"archiveSha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
              "archiveBytes": args.archive.stat().st_size, "formats": {}}
    with ZipFile(args.archive) as archive:
        for fmt, reader in (("OBJ", read_obj), ("GLB", read_glb)):
            files = [name for name in archive.namelist() if name.lower().endswith("." + fmt.lower())]
            if len(files) != 1:
                raise ValueError(f"原始模型包预期只含一个 {fmt}")
            raw = archive.read(files[0])
            result["formats"][fmt] = {"member": files[0], "memberSha256": hashlib.sha256(raw).hexdigest(),
                                      **measure(reader(raw))}
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_bytes(report.encode("utf-8"))
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
