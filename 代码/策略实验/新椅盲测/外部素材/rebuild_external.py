"""Build three room fixtures from archived CC0 OBJ surface geometry. Python 3.10+."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
from math import ceil, dist, prod
from pathlib import Path
import json


HERE = Path(__file__).resolve().parent
OUT = HERE.parent
SCALE = 0.2  # metres per original OBJ unit
GRID_PITCH = 0.12  # native OBJ units; desk only
MIN_FILL = 0.70
LIMIT = 42  # maximum covering boxes across the five desk islands
SEED = "cc0independentroom3-v1"

SCENES = [
    ("E01", "木椅单体", (4.7, 4.3, 3), [[0.45, 1.45]], [("chair", 90, 1.72, 2.08)]),
    ("E02", "办公椅单体", (4.6, 4.0, 3), [[0.50, 1.30]], [("chairDesk", 180, 0.64, 1.52)]),
    ("E03", "两把相邻的木椅", (4.9, 3.8, 3), [[1.04, 1.86]], [("chairCushion", 90, 1.05, 1.0), ("chair", 270, 1.11, 1.67)]),
]


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def read_obj(name):
    vertices, triangles = [], []
    group = material = ""
    for line in (HERE / f"{name}.obj").read_text(encoding="ascii").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "v":
            vertices.append(tuple(round(float(v), 6) for v in words[1:4]))
        elif words[0] == "g":
            group = " ".join(words[1:])
        elif words[0] == "usemtl":
            material = words[1]
        elif words[0] == "f":
            indices = tuple(int(x.split("/")[0]) - 1 for x in words[1:])
            assert len(indices) == 3
            triangles.append((indices, (group, material)))
    return vertices, triangles


def bounds(points):
    points = list(zip(*points))
    return tuple(map(min, points)), tuple(map(max, points))


def volume(lo, hi):
    return prod(b-a for a, b in zip(lo, hi))


def mesh_volume(vertices, faces):
    total = 0.0
    for indices, _ in faces:
        a, b, c = (vertices[i] for i in indices)
        total += sum(a[k] * (b[(k+1)%3]*c[(k+2)%3]-b[(k+2)%3]*c[(k+1)%3]) for k in range(3)) / 6
    return abs(total)


def components(faces):
    """Island = source group, material, plus connectivity by source vertex index."""
    by_key = {}
    parents = list(range(len(faces)))
    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, (indices, kind) in enumerate(faces):
        for vertex in indices:
            key = (kind, vertex)
            if key in by_key:
                parents[root(i)] = root(by_key[key])
            by_key[key] = i
    names = {}
    return [names.setdefault(root(i), len(names)) for i in range(len(faces))]


def vertical_hits(x, z, verts, faces, labels):
    """Y-ray/triangles via oriented barycentric coordinates in the XZ plane."""
    events = defaultdict(list)
    for (ids, _), label in zip(faces, labels):
        a, b, c = [verts[i] for i in ids]
        ex, ez = b[0]-a[0], b[2]-a[2]
        fx, fz = c[0]-a[0], c[2]-a[2]
        det = ex*fz-fx*ez
        if abs(det) < 1e-10:
            continue
        s = ((x-a[0])*fz-fx*(z-a[2]))/det
        t = (ex*(z-a[2])-(x-a[0])*ez)/det
        if s >= 0 and t >= 0 and s+t <= 1:
            y = round(a[1]+s*(b[1]-a[1])+t*(c[1]-a[1]), 6)
            events[y].append((1 if det>0 else -1, label))
    return sorted((y, sum(v[0] for v in values), min(v[1] for v in values)) for y, values in events.items() if sum(v[0] for v in values))


def cell_owners(axes, verts, faces, labels):
    """Occupancy from signed crossings. Cross-island interiors use nearest end along this ray."""
    xs, ys, zs = axes
    result = {}
    for i, (xl, xh) in enumerate(zip(xs, xs[1:])):
        for k, (zl, zh) in enumerate(zip(zs, zs[1:])):
            # Offset ray by less than 0.003% of the cell to avoid symmetric triangle edges.
            x = xl + 0.500029*(xh-xl)
            z = zl + 0.499987*(zh-zl)
            events = vertical_hits(x, z, verts, faces, labels)
            assert sum(s for _, s, _ in events) == 0
            winding = 0
            for (ya, step, ca), (yb, _, cb) in zip(events, events[1:]):
                winding += step
                if winding:
                    for j, (yl, yh) in enumerate(zip(ys, ys[1:])):
                        mid = (yl+yh)*0.5
                        if ya <= mid < yb:
                            result[i,j,k] = ca if mid-ya < yb-mid else cb
    return result


def all_box_cells(lo, hi):
    return product(*(range(a,b) for a,b in zip(lo,hi)))


def native_box(lo, hi, axes):
    return (tuple(axes[a][lo[a]] for a in range(3)), tuple(axes[a][hi[a]] for a in range(3)))


def exact_nodes(verts, faces):
    axes = [sorted(set(values)) for values in zip(*verts)]
    occupied = set(cell_owners(axes, verts, faces, [0]*len(faces)))
    choices = []
    for ranges in product(*(combinations(range(len(coords)),2) for coords in axes)):
        lo,hi = zip(*ranges)
        cells = frozenset(all_box_cells(lo,hi))
        if cells <= occupied:
            box = native_box(lo,hi,axes)
            choices.append((-round(volume(*box),9),box,cells))
    boxes = []
    for _, box, cells in sorted(choices):
        if cells <= occupied:
            occupied -= cells
            boxes.append(box)
    assert not occupied
    v = sum(volume(*b) for b in boxes)
    assert abs(mesh_volume(verts,faces)-v) < 1e-6
    return [[box] for box in boxes], {"method":"exact_orthogonal_grid_volume_greedy_disjoint","volumeBoxes":v}


def grid_bounds(cells):
    lo,hi=bounds(cells)
    return lo,tuple(v+1 for v in hi)


def split_candidate(cells):
    """Choose the axis-aligned split which eliminates the most unoccupied voxels."""
    lo, hi = grid_bounds(cells)
    enclosing_volume = volume(lo,hi)
    if len(cells) >= MIN_FILL*enclosing_volume:
        return None
    best = None
    for axis in range(3):
        ordered = sorted(cells,key=lambda c:c[axis])
        prefix, suffix = [], []
        for source, into in [(ordered,prefix),(reversed(ordered),suffix)]:
            aisle_min, aisle_max = list(hi), list(lo)
            for p in source:
                aisle_min = [min(x,y) for x,y in zip(aisle_min,p)]
                aisle_max = [max(x,y+1) for x,y in zip(aisle_max,p)]
                into.append(volume(aisle_min,aisle_max))
        for t in range(1,len(ordered)):
            if ordered[t-1][axis] == ordered[t][axis]:
                continue
            saved = enclosing_volume-prefix[t-1]-suffix[-t-1]
            rank=(saved, -abs(t-len(ordered)/2), -axis, -ordered[t][axis])
            if best is None or rank > best[0]:
                best=(rank,ordered[:t],ordered[t:])
    return best


def desk_nodes(verts, faces):
    extent = bounds(verts)
    axes=[]
    for lo,hi in zip(*extent):
        n=ceil((hi-lo)/GRID_PITCH)
        axes.append([lo+(hi-lo)*i/n for i in range(n+1)])
    labels=components(faces)
    owners=cell_owners(axes,verts,faces,labels)
    initial=sorted(set(labels))
    leaves=[]
    def add(owner,cells):
        leaves.append((owner,cells,split_candidate(cells)))
    for label in initial:
        add(label,[c for c,l in owners.items() if l==label])
    while len(leaves)<LIMIT:
        choices=[(s[0],-i) for i,(_,_,s) in enumerate(leaves) if s is not None]
        if not choices:break
        _, i=max(choices)
        owner,_,s=leaves.pop(-i)
        add(owner,s[1])
        add(owner,s[2])
    nodes=[[] for _ in initial]
    cover=set()
    for owner,cells,_ in leaves:
        lo,hi=grid_bounds(cells)
        nodes[owner].append(native_box(lo,hi,axes))
        cover.update(all_box_cells(lo,hi))
    assert set(owners)<=cover
    cellvol=prod(coords[1]-coords[0] for coords in axes)
    v=mesh_volume(verts,faces)
    return nodes,{
        "method":"regular_voxel_midpoint_occupancy_plus_covering_boxes_within_material_connectivity_islands",
        "gridShape":[len(a)-1 for a in axes],"cellEdgeNativeUnits":[a[1]-a[0] for a in axes],
        "sourceIslands":len(initial),"boxesByIsland":[len(n) for n in nodes],"volumeSourceMesh":v,
        "occupiedVoxelVolume":len(owners)*cellvol,"boxUnionVolume":len(cover)*cellvol,
        "boxUnionVolumeVsMeshPercent":100*(len(cover)*cellvol/v-1),
        "boxUnionExtraVsOccupiedVoxelsPercent":100*(len(cover)/len(owners)-1),
        "occupancyRecallOnVoxelGrid":1.0
    }


def load_asset(name):
    verts,faces=read_obj(name)
    axial=sum(any(len({verts[i][k] for i in ix})==1 for k in range(3)) for ix,_ in faces)
    nodes,detail=exact_nodes(verts,faces) if axial==len(faces) else desk_nodes(verts,faces)
    return nodes,{
        "nativeBounds":bounds(verts),"vertexCount":len(verts),"triangleCount":len(faces),"axisAlignedTriangles":axial,
        "sourceGroups":sorted({g for _,(g,_) in faces}),"sourceMaterials":sorted({m for _,(_,m) in faces}),
        "sourceVolume":mesh_volume(verts,faces),"nodeCount":len(nodes),"boxCount":sum(map(len,nodes)),**detail,
    }


def place(nodes, degrees, x0, y0, scene, ordinal):
    def rotate(x,z):
        return {0:(x,z),90:(-z,x),180:(-x,-z),270:(z,-x)}[degrees]
    # Rotate every bounding-box corner in plan before taking new extrema.
    rotated=[rotate(x,z) for n in nodes for lo,hi in n for x in (lo[0],hi[0]) for z in (lo[2],hi[2])]
    xmin,ymin=map(min,zip(*rotated))
    result=[]
    for j,node in enumerate(nodes):
        boxes=[]
        for lo,hi in node:
            xy=[rotate(x,z) for x in (lo[0],hi[0]) for z in (lo[2],hi[2])]
            (xa,ya),(xb,yb)=bounds(xy)
            box=[[x0+(xa-xmin)*SCALE,y0+(ya-ymin)*SCALE,lo[1]*SCALE],
                 [x0+(xb-xmin)*SCALE,y0+(yb-ymin)*SCALE,hi[1]*SCALE]]
            boxes.append([[round(t,6) for t in p] for p in box])
        key=digest(f"{SEED}/{scene}/{ordinal}/{j}".encode())[:7]
        result.append({"id":"n"+key,"boxes":sorted(boxes)})
    return result


def ground_truth(scene, title, members, room):
    """An exterior door's distance to a union is the minimum of its rectangle distances."""
    boxes = [b for group in members for node in group for b in node["boxes"]]
    assert all(volume(lo,hi)>0 for lo,hi in boxes)
    inside_plan = all(lo[0]>=0 and lo[1]>=0 and hi[0]<=room["width"] and hi[1]<=room["depth"] for lo,hi in boxes)
    inside_room = inside_plan and all(lo[2]>=0 and hi[2]<=room["height"] for lo,hi in boxes)
    assert inside_room
    distances=[]
    for lo,hi in boxes:
        for a,b in room["leftOpenings"]:
            dx=max(0,lo[0],-hi[0])
            dy=max(0,a-hi[1],lo[1]-b)
            distances.append(dist((0,0),(dx,dy)))
    d=min(distances)
    checks={"count":bool(members),"footprint":inside_plan,"doorClearance":d>=1,"wallPenetration":inside_room}
    groups=[sorted(n["id"] for n in g) for g in members]
    return {"id":scene,"title":title,"groups":groups,"uncertain":[],"count":len(members),"minimumM":round(d,9),
            "statuses":{k:"通过" if v else "不通过" for k,v in checks.items()},"overall":"通过" if all(checks.values()) else "不通过"}


def main():
    assets={name:load_asset(name) for name in sorted({a[0] for *_,placements in SCENES for a in placements})}
    tasks=[]; truths=[]
    for scene,title,(w,d,h),openings,placements in SCENES:
        room={"width":w,"depth":d,"height":h,"leftOpenings":openings}
        members=[place(assets[name][0],rot,x,y,scene,j) for j,(name,rot,x,y) in enumerate(placements)]
        flat=sorted((n for g in members for n in g),key=lambda n:n["id"])
        assert len(flat)==len({n["id"] for n in flat})
        tasks.append({"id":scene,"nodes":flat,"room":room,"doorThresholdM":1.0,"inventory":{"candidateListComplete":True}})
        truths.append(ground_truth(scene,title,members,room))
    brief="依据房间、匿名节点与轴对齐包围盒判断家具组和空间条件。坐标单位为米。"
    encoded=json_bytes({"schema":1,"brief":brief,"cases":tasks})
    (OUT/"external_inputs.json").write_bytes(encoded)
    (OUT/"external_truth.json").write_bytes(json_bytes({"cases":truths,"inputSha256":digest(encoded)}))
    names=list(assets)
    sources=["License.txt"]+[name+ext for name in names for ext in [".obj",".mtl"]]
    manifest={"author":"Kenney","license":"CC0-1.0","assetPack":"Furniture Pack (1.0) Exclusive",
        "publisherPage":"https://opengameart.org/content/furniture-kit","authorWebsite":"https://kenney.nl/assets/furniture-kit",
        "archiveURL":"https://opengameart.org/sites/default/files/kenney_furniturePack.zip",
        "archiveSha256":"68afa4e6dc8a53942379fb47f1e84ec735d46b77bb1c1ceb968e245693dde067",
        "sourceFileSha256":{n:digest((HERE/n).read_bytes()) for n in sources},"geometry":{n:assets[n][1] for n in names},
        "scaleMetresPerSourceUnit":SCALE,"scenes":SCENES,
        "reproduction":"python rebuild_external.py (Python 3.10+, standard library, offline)",
        "sourceAxis":"Y up. Source X,Z become room X,Y before rotation. Floor minimum after rotation is translated to scene X,Y.",
        "meaning":"Orthogonal models use exact disjoint cuboids, each a separate anonymous node. Different physical materials can share one cuboid if their boundary does not alter occupancy. Desk groups originate in source mesh group/material connectivity and contain multiple boxes. Score desk geometry as a box proxy. All references use source instance ownership and projected box unions.",
        "selection":"Three scenes were chosen by fixture type before running either evaluator. chair is intentionally reused in E01/E03. All three source models are from one 2018 low-poly kit.",
        "inputSha256":digest(encoded),"truthSha256":digest((OUT/"external_truth.json").read_bytes())}
    (HERE/"manifest.json").write_bytes(json_bytes(manifest))
    print([(m["id"],len(t["nodes"]),sum(len(n["boxes"]) for n in t["nodes"]),m["minimumM"],m["overall"]) for m,t in zip(truths,tasks)])
    print(assets["chairDesk"][1])


if __name__=="__main__":
    main()
