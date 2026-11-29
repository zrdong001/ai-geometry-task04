"""Task 04: read-only inspection of placed furniture in a rectangular three-wall room."""
import argparse
import json
from pathlib import Path

import manifold3d as md
import numpy as np

from model_io import _room_sides, _shape, load_glb, load_triangles

BASE = Path(__file__).resolve().parent
PASS, FAIL, UNKNOWN = "通过", "不通过", "信息不足"
# 1 mm is the reporting tolerance. These much smaller values absorb mesh
# quantization, polygon clipping and floating-point arithmetic only.
EPS = 6e-7
AREA_EPS = 1e-14
VOLUME_EPS = 1e-12
WALL_NAMES = {"left": "左墙", "back": "后墙", "right": "右墙"}


def status(values):
    values = list(values)
    if FAIL in values:
        return FAIL
    return UNKNOWN if not values or UNKNOWN in values else PASS


def infer_roles(meshes):
    shapes = [s for name, m in meshes.items() if (s := _shape(name, m.reshape(-1, 3))) is not None]
    choices = [(s, w) for s in shapes if s.height < .12*s.sides[0] and (w := _room_sides(s, shapes))]
    if len(choices) != 1:
        raise ValueError("无法唯一识别一间三面墙的房间，请提供 --roles")
    floor, (left, back, right) = choices[0]
    height = min(x.height for x in (left, back, right))
    width = floor.sides[0]
    inside = []
    for s in shapes:
        p = s.xy @ floor.axes
        if np.all(p.max(0) >= floor.low - .08*width) and np.all(p.min(0) <= floor.high + .08*width):
            inside.append(s)
    # The supplied brief declares the chair furniture. Restrict geometric
    # auto-binding to chair-like floor-standing meshes within this room family.
    furniture = [s.name for s in inside if abs(s.bottom-floor.top)<.025*height
                 and .12*height < s.height < .58*height and .06*width < s.sides[0]
                 and s.sides[1] < .45*width and s.sides[0] > .25*s.sides[1]]
    candidates = [s.name for s in inside if abs(s.bottom-floor.top)<.035*height
                  and .48*height<s.height<.96*height and s.sides[1]>.10*width
                  and s.sides[0]<.20*s.sides[1]]
    return dict(floor=floor.name, walls=dict(left=left.name,back=back.name,right=right.name),
                furniture=furniture or None, leaf=candidates[0] if len(candidates)==1 else None)


def projection(tris):
    """Union of every nondegenerate triangle projection; preserve holes and disconnected parts."""
    loops = []
    for p in tris[:, :, :2]:
        ab, ac = p[1]-p[0], p[2]-p[0]
        area2 = ab[0]*ac[1]-ab[1]*ac[0]
        if abs(area2)>AREA_EPS:
            loops.append(p if area2>0 else p[::-1])
    return md.CrossSection(loops, md.FillRule.Positive)


def geo(section):
    polys = []
    for component in section.decompose():
        loops = []
        for raw in component.to_polygons():
            p = np.asarray(raw)
            signed = np.sum(p[:,0]*np.roll(p[:,1],-1)-np.roll(p[:,0],-1)*p[:,1])
            loop = np.vstack([p,p[:1]]).tolist()
            loops.append((signed,loop))
        # Component exterior is CCW, with CW holes.
        polys.append([ring for _,ring in sorted(loops,key=lambda item:-item[0])])
    return dict(type="Polygon",coordinates=polys[0]) if len(polys)==1 else dict(type="MultiPolygon",coordinates=polys)


def solid(tris):
    """Validate oriented closed surface before using positive-volume intersections."""
    vertices, indices = np.unique(tris.reshape(-1,3),axis=0,return_inverse=True)
    triangles = np.ascontiguousarray(indices.reshape(-1,3),dtype=np.uint64)
    f = vertices[triangles]-vertices.mean(0)
    signed = np.einsum("ij,ij->i", f[:,0], np.cross(f[:,1],f[:,2])).sum()/6
    if signed<0:
        triangles = np.ascontiguousarray(triangles[:,[0,2,1]])
    body = md.Manifold(md.Mesh64(np.ascontiguousarray(vertices),triangles))
    if body.status()!=md.Error.NoError or body.is_empty() or body.volume()<=VOLUME_EPS:
        raise ValueError("网格未能确认为闭合、有体积的实体")
    return body


def inward(wall, towards):
    normals = np.cross(wall[:,1]-wall[:,0],wall[:,2]-wall[:,0])
    horizontal = normals[np.abs(normals[:,1])<EPS][:,[0,2]]
    lengths = np.linalg.norm(horizontal,axis=1)
    horizontal = horizontal[lengths>AREA_EPS]; lengths=lengths[lengths>AREA_EPS]
    if not len(lengths):
        raise ValueError("缺少墙体竖直参考面")
    normals = horizontal/lengths[:,None]
    # Group opposite parallel faces; the broad wall faces dominate the returns.
    normal=normals[np.argmax((np.abs(normals@normals.T)>1-1e-9)@lengths)]
    return normal if towards@normal>0 else -normal


def room_frame(meshes, roles):
    floor=meshes[roles["floor"]].reshape(-1,3); wall=roles["walls"]
    l=meshes[wall["left"]]; b=meshes[wall["back"]]
    centre=floor[:,[0,2]].mean(0)
    right=inward(l,centre-l.reshape(-1,3)[:,[0,2]].mean(0));back=-inward(b,centre-b.reshape(-1,3)[:,[0,2]].mean(0))
    if abs(right@back)>1e-6:
        raise ValueError("无法从不正交墙面建立房间框架")
    basis=np.stack((right,back))
    top=floor[:,1].max()
    xmin=(l.reshape(-1,3)[:,[0,2]]@right).max()
    ymin=(floor[np.abs(floor[:,1]-top)<EPS][:,[0,2]]@back).min()
    origin=np.linalg.solve(basis,np.array([xmin,ymin]))
    def local(tris):
        xy=(tris[:,:,[0,2]]-origin)@basis.T
        return np.concatenate((xy,(tris[:,:,1]-top)[:,:,None]),axis=2)
    return local, dict(units="m",axes=["向右","向后","向上"],originGltf=[origin[0],top,origin[1]],
                       rightGltf=[right[0],0.,right[1]],backGltf=[back[0],0.,back[1]])


def boundary_segments(section):
    for ring in section.to_polygons():
        for a,b in zip(ring,np.roll(ring,-1,axis=0)):
            yield np.asarray(a),np.asarray(b)


def segment_pair(a,b,c,d):
    def cross(u,v):
        return u[0]*v[1]-u[1]*v[0]
    def foot(p,x,y):
        v=y-x
        return x+np.clip((p-x)@v/(v@v),0,1)*v
    e,f=b-a,d-c
    det=cross(e,f)
    if abs(det)>1e-14:
        t,u=cross(c-a,f)/det,cross(c-a,e)/det
        if 0<=t<=1 and 0<=u<=1:
            p=a+t*e
            return 0.,p,p
    pairs=[(a,foot(a,c,d)),(b,foot(b,c,d)),(foot(c,a,b),c),(foot(d,a,b),d)]
    return min(((float(np.linalg.norm(p-q)),p,q) for p,q in pairs),key=lambda x:x[0])


def witness(footprint, targets):
    targets=list(targets)
    candidates=[segment_pair(a,b,c,d) for a,b in boundary_segments(footprint) for c,d in targets]
    # Several pairs may give the same distance. Prefer the front-most furniture
    # witness for a stable marker across equivalent export triangulations.
    dist,p,q=min(candidates,key=lambda v:(round(v[0],10),v[1][1],v[1][0]))
    return dist,p.tolist(),q.tolist()


def base_intervals(tris, tangent):
    spans=[]
    for tri in tris:
        z=tri[:,2]; points=[]
        for i in range(3):
            a,b=tri[i],tri[(i+1)%3]
            if abs(z[i])<EPS: points.append(a[tangent])
            if z[i]*b[2]<0: points.append((a+(b-a)*(-a[2]/(b[2]-a[2])))[tangent])
        if points and max(points)-min(points)>EPS:
            spans.append((min(points),max(points)))
    merged=[]
    for a,b in sorted(spans):
        if merged and a<=merged[-1][1]+EPS:
            merged[-1][1]=max(merged[-1][1],b)
        else:
            merged.append([a,b])
    return merged


def openings(tris, side, body):
    """Floor-connected gaps bounded by material on both sides, excluding window sills."""
    n,t=(1,0) if side=="back" else (0,1)
    depths=tris[:,:,n]
    inner=depths.max() if side=="left" else depths.min()
    outer=depths.min() if side=="left" else depths.max()
    inner_faces=tris[np.all(abs(depths-inner)<EPS,axis=1)]
    outer_faces=tris[np.all(abs(depths-outer)<EPS,axis=1)]
    def gaps(faces):
        bars=base_intervals(faces,t)
        if not bars:
            raise ValueError("墙面在地板处缺少可识别的左右边界")
        if faces[:,:,t].min()<bars[0][0]-EPS or faces[:,:,t].max()>bars[-1][1]+EPS:
            raise ValueError("墙端存在未被两侧墙体夹住的底部空隙，需补充门洞边界")
        return [(a[1],b[0]) for a,b in zip(bars,bars[1:])]
    inside,outside=gaps(inner_faces),gaps(outer_faces)
    if len(inside)!=len(outside):
        raise ValueError("墙体内外侧底边开口不一致，无法确定贯通门洞")
    cuts=np.unique(tris[:,:,2]);positive=cuts[cuts>EPS]
    if len(positive)==0:raise ValueError("缺少墙高")
    base=body.slice(min(.0001,float(positive.min())/2))
    # Every nonempty 2-D wall cross-section component projects to a closed
    # interval on the tangent axis; material anywhere in the depth blocks a hole.
    material=[]
    for comp in base.decompose():
        points=np.concatenate(comp.to_polygons());material.append((points[:,t].min(),points[:,t].max()))
    doors=[]
    for (a,b),(a2,b2) in zip(inside,outside):
        if max(abs(a-a2),abs(b-b2))>EPS or any(min(hi,b)-max(lo,a)>EPS for lo,hi in material):
            raise ValueError("墙厚内的空隙未贯通或两端有错位")
        def point(v):
            p=[0.,0.];p[n]=float(inner);p[t]=float(v);return p
        doors.append(dict(id=f"{side}-{len(doors)+1}",wallId=side,segment=[point(a),point(b)],widthM=float(b-a)))
    return doors,base


def inspect_room(meshes, roles, door_threshold_m=1.0):
    if not np.isfinite(door_threshold_m) or door_threshold_m < 0:
        raise ValueError("门洞净距要求必须是非负、有限的米数")
    walls=roles.get("walls",{});ids=roles.get("furniture")
    known=[] if ids is None else [k for k in ids if k in meshes and len(meshes[k])]
    complete=ids is not None and len(known)==len(ids) and len(set(known))==len(known)
    checks=dict(count=dict(status=PASS if known else FAIL if complete else UNKNOWN,count=len(set(known)),complete=complete),
                footprint=dict(status=UNKNOWN),doorClearance=dict(status=UNKNOWN,thresholdM=float(door_threshold_m),minimumM=None),
                wallPenetration=dict(status=UNKNOWN,maxIntersectionVolumeM3=None))
    room=dict(floor=None,walls=[],doorways=[],leafPlan=None)
    result=dict(schemaVersion=1,checks=checks,room=room,furniture=[],overall=UNKNOWN,notes=[],
                tolerances=dict(reportedLengthM=.001,numericLengthM=EPS,areaM2=AREA_EPS,volumeM3=VOLUME_EPS))
    try:
        local,result["frame"]=room_frame(meshes,roles)
        fv=local(meshes[roles["floor"]]);floor=projection(fv[np.all(abs(fv[:,:,2])<EPS,axis=1)])
        if floor.is_empty():raise ValueError("缺少地板顶面的非退化三角形")
    except (KeyError,ValueError,TypeError,np.linalg.LinAlgError) as exc:
        result["notes"].append("房间测量参考信息不足："+str(exc));result["overall"]=status(v["status"] for v in checks.values())
        return result
    room["floor"]=geo(floor);room["floorAreaM2"]=float(floor.area())
    if roles.get("leaf") in meshes:room["leafPlan"]=geo(projection(local(meshes[roles["leaf"]])))
    bodies={};doors_complete=True
    for side,label in WALL_NAMES.items():
        name=walls.get(side);record=dict(id=side,node=name,label=label,footprint=None)
        try:
            tri=local(meshes[name]);body=solid(tri);bodies[side]=body
            doors,base=openings(tri,side,body)
            record["footprint"]=geo(base);room["doorways"].extend(doors)
        except (KeyError,ValueError) as exc:
            doors_complete=False;result["notes"].append(label+"开口信息不足："+str(exc))
        room["walls"].append(record)
    floor_status=[];wall_status=[];door_status=[];volumes=[];distances=[]
    if not complete:
        floor_status.append(UNKNOWN);wall_status.append(UNKNOWN);door_status.append(UNKNOWN)
        result["notes"].append("家具清单不完整，已知对象按可用证据报告。")
    for name in dict.fromkeys(known):
        tri=local(meshes[name]);foot=projection(tri)
        item=dict(id=name,label="椅子" if len(known)==1 else f"家具 {name}",footprint=geo(foot),
                  footprintAreaM2=foot.area(),outsideAreaM2=None,inside=None,boundaryClearanceM=None,
                  outside=geo(md.CrossSection()),wallChecks=[],doorChecks=[])
        result["furniture"].append(item)
        if foot.is_empty():
            floor_status.append(UNKNOWN);door_status.append(UNKNOWN);wall_status.append(UNKNOWN)
            continue
        outside=foot-floor; inside=outside.area()<=AREA_EPS
        fdist,p,q=witness(foot,boundary_segments(floor))
        bounds=np.concatenate(foot.to_polygons())
        item.update(inside=inside,outsideAreaM2=outside.area(),outside=geo(outside),boundaryClearanceM=fdist,
                    floorBoundaryWitness=[p,q],footprintCenter=((bounds.min(0)+bounds.max(0))/2).tolist())
        floor_status.append(PASS if inside else FAIL)
        if not room["doorways"] or not doors_complete:door_status.append(UNKNOWN)
        for door in room["doorways"]:
            d,p,q=witness(foot,[np.asarray(door["segment"])])
            state=PASS if d>=door_threshold_m-EPS else FAIL;door_status.append(state);distances.append(d)
            item["doorChecks"].append(dict(doorId=door["id"],distanceM=d,shortfallM=max(0.,door_threshold_m-d),
                                            furniturePoint=p,doorPoint=q,status=state))
        try:
            furniture=solid(tri)
        except ValueError as exc:
            furniture=None;result["notes"].append(f"{name}：{exc}")
        for side,label in WALL_NAMES.items():
            row=dict(wallId=side,wallLabel=label,status=UNKNOWN,intersectionVolumeM3=None,distanceM=None,penetrationPoint=None)
            wall=bodies.get(side)
            if furniture is not None and wall is not None:
                both=furniture ^ wall
                if both.status()==md.Error.NoError:
                    v=max(0.,float(both.volume()))
                    # Search limit exceeds the separation of any pair of mesh vertices.
                    bo=np.array([furniture.bounding_box(),wall.bounding_box()])
                    limit=np.linalg.norm(bo[:,3:].max(0)-bo[:,:3].min(0))+1.
                    d=0. if v>VOLUME_EPS else furniture.min_gap(wall,float(limit))
                    row.update(status=FAIL if v>VOLUME_EPS else PASS,intersectionVolumeM3=v,distanceM=d,
                               relation="穿入" if v>VOLUME_EPS else "接触" if d<=EPS else "分离")
                    if v>VOLUME_EPS:
                        obj=both.to_mesh64()
                        tri0=obj.vert_properties[obj.tri_verts[0],:3]
                        row["penetrationPoint"]=np.mean(tri0,axis=0).tolist()
                        row["pointDefinition"]="穿入体积的交集边界样点"
                    volumes.append(v)
            wall_status.append(row["status"]);item["wallChecks"].append(row)
    checks["footprint"]["status"]=status(floor_status)
    checks["doorClearance"].update(status=status(door_status),minimumM=min(distances,default=None))
    checks["wallPenetration"].update(status=status(wall_status),maxIntersectionVolumeM3=max(volumes,default=None))
    result["overall"]=status(v["status"] for v in checks.values())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=BASE.parent/"模型资料"/"AI-Geometry-Models.zip")
    parser.add_argument("--roles",type=Path,help="Optional explicit floor/walls/furniture/leaf role map in JSON")
    parser.add_argument("--door-threshold",type=float,default=1.0,
                        help="Required minimum door clearance in metres (official task: 1.0)")
    parser.add_argument("--output",type=Path,help="Result JSON; alternate thresholds default to results_variant.json")
    arg=parser.parse_args()
    doc,binary,sha=load_glb(arg.source)
    meshes=load_triangles(doc,binary)
    if arg.roles:
        roles=json.loads(arg.roles.read_text(encoding="utf-8-sig"))
        binding="显式角色清单"
    else:
        try:
            roles=infer_roles(meshes)
            binding="按地板、三墙、落地家具候选几何识别"
        except ValueError as exc:
            roles={"floor":None,"walls":{},"furniture":None}
            binding="自动识别信息不足："+str(exc)
    result=inspect_room(meshes,roles,door_threshold_m=arg.door_threshold)
    result["source"]={"name":arg.source.name,"glbSha256":sha,"format":"glTF 2.0 / GLB","binding":binding,"roles":roles}
    dest=arg.output if arg.output is not None else BASE/("results.json" if arg.door_threshold==1.0 else "results_variant.json")
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(result["overall"], {k:v["status"] for k,v in result["checks"].items()})


if __name__=="__main__":
    main()
