"""GLB 2.0 scene traversal and geometry-only room bindings adapted from Task 08."""
from dataclasses import dataclass
from collections import Counter
import hashlib, json, struct, zipfile
import numpy as np
from scipy.spatial import ConvexHull

def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_glb(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".glb")]
            require(len(names) == 1, "Expected one GLB in the model archive")
            data = archive.read(names[0])
    else:
        data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data)
    require((magic, version, length) == (b"glTF", 2, len(data)), "Expected GLB 2.0")
    chunks = {}
    offset = 12
    while offset < len(data):
        size, kind = struct.unpack_from("<I4s", data, offset)
        chunks[kind] = data[offset+8:offset+8+size]
        offset += size + 8
    doc = json.loads(chunks[b"JSON"])
    return doc, chunks[b"BIN\0"], hashlib.sha256(data).hexdigest()


def accessor(doc, binary, index):
    a = doc["accessors"][index]
    require("sparse" not in a, "Sparse GLB accessor is unsupported")
    view = doc["bufferViews"][a["bufferView"]]
    dtype = np.dtype({5121:"u1", 5123:"<u2", 5125:"<u4", 5126:"<f4"}[a["componentType"]])
    width = {"SCALAR":1, "VEC3":3}[a["type"]]
    return np.ndarray((a["count"], width), dtype=dtype, buffer=binary,
                      offset=view.get("byteOffset", 0)+a.get("byteOffset", 0),
                      strides=(view.get("byteStride", width*dtype.itemsize), dtype.itemsize))


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"]).reshape(4, 4).T
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    rot = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    out = np.eye(4)
    out[:3,:3] = rot @ np.diag(n.get("scale", [1,1,1]))
    out[:3,3] = n.get("translation", [0,0,0])
    return out


def load_triangles(doc, binary):
    meshes = {}
    names = Counter(n.get("name") for n in doc["nodes"] if "mesh" in n)
    def visit(idx, parent):
        n = doc["nodes"][idx]
        world = parent @ node_matrix(n)
        if "mesh" in n:
            # glTF names are optional and need not be unique. Use external
            # names as display IDs when possible; role inference reads geometry.
            label = n.get("name")
            if not label or names[label] != 1:
                label = f"node@{idx}"
                while label in names or label in meshes:
                    label = "@" + label
            parts = []
            for p in doc["meshes"][n["mesh"]]["primitives"]:
                require(p.get("mode",4)==4, "Only triangle geometry is supported")
                verts = accessor(doc,binary,p["attributes"]["POSITION"])
                idxs = (accessor(doc,binary,p["indices"]).ravel()
                        if "indices" in p else np.arange(len(verts)))
                parts.append((verts @ world[:3,:3].T + world[:3,3])[idxs].reshape(-1,3,3))
            meshes[label] = np.concatenate(parts)
        for child in n.get("children", []):
            visit(child, world)
    for root in doc["scenes"][doc.get("scene",0)]["nodes"]:
        visit(root, np.eye(4))
    return meshes



@dataclass
class Shape:
    name: str
    xy: np.ndarray        # Horizontal glTF coordinates (X, Z)
    bottom: float
    top: float
    axes: np.ndarray     # Columns of a minimum-area horizontal rectangle
    low: np.ndarray
    high: np.ndarray

    @property
    def height(self):
        return self.top - self.bottom

    @property
    def sides(self):
        return np.sort(self.high - self.low)


def _shape(name, vertices):
    points = np.asarray(vertices, dtype=float)
    xy = np.unique(points[:, (0, 2)], axis=0)
    if len(xy) < 3 or np.linalg.matrix_rank(xy - xy[0]) < 2:
        return None
    rim = xy[ConvexHull(xy).vertices]
    edges = np.roll(rim, -1, axis=0) - rim
    best = None
    for edge in edges:
        dx, dz = edge / np.linalg.norm(edge)
        axes = np.array([[dx, -dz], [dz, dx]])
        projected = rim @ axes
        low, high = projected.min(axis=0), projected.max(axis=0)
        area = np.prod(high - low)
        if best is None or area < best[0]:
            best = area, axes, low, high
    return Shape(name, xy, points[:, 1].min(), points[:, 1].max(), *best[1:])


def _room_sides(floor, shapes):
    """Find wall axes/sides that span floor edges and start at the floor top."""
    sides = {}
    size = floor.sides[0]
    for solid in shapes:
        if solid is floor or abs(solid.bottom - floor.top) > 0.025 * size:
            continue
        if solid.height < 0.30 * size:
            continue
        coords = solid.xy @ floor.axes
        low, high = coords.min(axis=0), coords.max(axis=0)
        for axis in (0, 1):
            along = 1 - axis
            overlap = min(high[along], floor.high[along]) - max(low[along], floor.low[along])
            if overlap < 0.80 * (floor.high[along] - floor.low[along]):
                continue
            if high[axis] - low[axis] > 0.12 * size:
                continue
            for sign, edge in [(-1, floor.low[axis]), (1, floor.high[axis])]:
                inner_face = high[axis] if sign < 0 else low[axis]
                if abs(inner_face - edge) <= 0.015 * size:
                    sides.setdefault((axis, sign), []).append(solid)
    if len(sides) != 3 or any(len(walls) != 1 for walls in sides.values()):
        return None
    missing = next(k for k in [(a, s) for a in (0, 1) for s in (-1, 1)] if k not in sides)
    back_axis, back_sign = missing[0], -missing[1]
    inward = floor.axes[:, back_axis] * back_sign
    # In +Y-up glTF, looking toward -Z places +X on the observer's right.
    leftward = np.array([inward[1], -inward[0]])
    left_axis = 1 - back_axis
    left_sign = 1 if floor.axes[:, left_axis] @ leftward > 0 else -1
    return sides[left_axis, left_sign][0], sides[back_axis, back_sign][0], sides[left_axis, -left_sign][0]


