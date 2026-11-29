"""Export anonymous static GLB geometry and apply a JSON inventory to the same model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import manifold3d as md
import numpy as np

from check_layout import BASE, EPS, UNKNOWN, VOLUME_EPS, inspect_room, room_frame, solid, status
from model_io import _room_sides, _shape, load_glb, load_triangles


def require(ok, message):
    if not ok:
        raise ValueError(message)


def serialize(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def fingerprint(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pack_mesh(triangles):
    vertices, inds = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    return {"vertices": vertices.round(9).tolist(), "triangles": inds.reshape(-1, 3).tolist(),
            "min": vertices.min(0).round(9).tolist(), "max": vertices.max(0).round(9).tolist()}


def choose_room(meshes, scope):
    if "room" in scope:
        room = scope["room"]
        require(isinstance(room, dict) and isinstance(room.get("walls"), dict)
                and set(room["walls"]) == {"left", "back", "right"},
                "room 需要 floor 和 left/back/right 三面墙的源节点名")
        ids = [room.get("floor"), *room["walls"].values()]
        require(all(isinstance(n, str) and n in meshes for n in ids) and len(set(ids)) == 4,
                "显式房间节点不存在或重复")
        return {"floor": room["floor"], "walls": dict(room["walls"])}
    shapes = [s for n, f in meshes.items() if (s := _shape(n, f.reshape(-1, 3))) is not None]
    rooms = [(s, walls) for s in shapes if s.height < .12*s.sides[0]
             and (walls := _room_sides(s, shapes))]
    require(len(rooms)==1, "无法唯一识别单个三墙房间；请通过 --scope 指定 room")
    floor, (left, back, right) = rooms[0]
    return {"floor":floor.name, "walls":{"left":left.name, "back":back.name, "right":right.name}}


def make_packet(meshes, source_hash, scope=None):
    scope = {} if scope is None else scope
    require(isinstance(scope, dict) and set(scope) <= {"room","candidateNodes","candidateSetComplete"},
            "scope 仅支持 room、candidateNodes 和 candidateSetComplete")
    roles = choose_room(meshes, scope)
    transform, _ = room_frame(meshes, roles)
    refs = {"floor":roles["floor"], **roles["walls"]}
    references = {k:pack_mesh(transform(meshes[name])) for k,name in refs.items()}
    if "candidateNodes" in scope:
        names = scope["candidateNodes"]
        require(isinstance(names,list) and all(isinstance(n,str) for n in names)
                and len(set(names))==len(names) and set(names)<=meshes.keys()-set(refs.values()),
                "候选节点重复、不存在，或引用了房间结构节点")
        rule = "由操作者显式指定候选范围"
        complete = scope.get("candidateSetComplete", False)
    else:
        floor = references["floor"]
        lo = np.array([floor["min"][0],floor["min"][1],0.0])
        hi = np.array([floor["max"][0],floor["max"][1],max(references[k]["max"][2] for k in roles["walls"])])
        names = []
        for name, tris in meshes.items():
            if name in refs.values():
                continue
            points = transform(tris).reshape(-1,3)
            if np.all(points.max(0)>=lo-EPS) and np.all(points.min(0)<=hi+EPS):
                names.append(name)
        rule = ("候选为房间结构之外、包围盒与地板及三墙界定的房间棱柱相交（含边界）的网格节点。"
                "完整性假设为属于本房间的家具各部件均与该棱柱相交。"
                "若含完全越界部件或多个房间，须显式提供范围。")
        complete = scope.get("candidateSetComplete", True)
    require(type(complete) is bool, "candidateSetComplete 需要布尔值")
    # Number by geometry fingerprint rather than semantic label or file order.
    shapes = {n:pack_mesh(transform(meshes[n])) for n in names}
    ordered = sorted(names,key=lambda n:(fingerprint(serialize(shapes[n])),n))
    mapping = {f"P{i:03d}":name for i,name in enumerate(ordered,1)}
    packet = {"version":1,"sourceSha256":source_hash,
              "selectionSha256":fingerprint(serialize({"room":roles,"candidates":mapping,"complete":complete})),
              "frame":"米；原点为地板前左角，X向右，Y向后，Z向上。网格已应用原场景全部节点变换。",
              "room":references, "selection":{"rule":rule,"candidateSetComplete":complete},
              "nodes":[{"id":pid,**shapes[n]} for pid,n in mapping.items()],
              "instructions":("仅据几何与位置，选择家具并将属于同一家具的候选 ID 合为一组。"
                              "将证据充分的非家具放入 excluded，无法确定者放入 uncertain，"
                              "在 reason 解释关键选择。未分配候选一律按 uncertain 处理。")}
    return packet, roles, mapping


def closed_components(triangles):
    """Split material shells for true solid union. Keep oriented inner cavities."""
    body = solid(triangles)
    shells = body.decompose()
    if any(s.volume() < -VOLUME_EPS for s in shells):
        require(sum(s.volume()>VOLUME_EPS for s in shells)==1,
                "多层实体和空腔的归属不明确")
        outer = next(s for s in shells if s.volume()>VOLUME_EPS)
        for shell in shells:
            if shell.volume() >= -VOLUME_EPS:
                continue
            raw=shell.to_mesh64()
            positive=solid(np.asarray(raw.vert_properties)[:,:3][np.asarray(raw.tri_verts)])
            require((positive-outer).volume()<=VOLUME_EPS, "内部壳未完全位于外壳内")
        return [body]
    require(shells and all(s.volume()>VOLUME_EPS for s in shells), "空或退化实体分件")
    return shells


def group_geometry(parts):
    # Separately closed components may overlap. Open node fragments are pooled
    # to reconstruct a full boundary only when their shared edges actually match.
    closed, fragments = [], []
    for triangles in parts:
        try:
            closed.extend(closed_components(triangles))
        except ValueError:
            fragments.append(triangles)
    raw=np.concatenate(parts)
    try:
        if fragments:
            closed.extend(closed_components(np.concatenate(fragments)))
        union=md.Manifold.batch_boolean(closed,md.OpType.Add)
        require(union.status()==md.Error.NoError and not union.is_empty() and union.volume()>VOLUME_EPS,
                "无法验证组内实体并集")
        mesh=union.to_mesh64()
        return np.asarray(mesh.vert_properties)[:,:3][np.asarray(mesh.tri_verts)], None, float(union.volume())
    except ValueError as e:
        # The projection remains measurable. Unsolved solid geometry must
        # never silently turn into a zero intersection with a wall.
        return raw, str(e), None


def apply_answer(meshes, source_hash, scope, plan, threshold=1.0):
    packet, roles, mapping = make_packet(meshes,source_hash,scope)
    packet_hash=fingerprint(serialize(packet))
    require(isinstance(plan,dict) and plan.get("sourceSha256")==source_hash, "方案的 GLB 指纹不匹配")
    require(plan.get("inputSha256")==packet_hash,"方案的候选包指纹不匹配（含对象范围和坐标）")
    groups, unclear, excluded=plan.get("groups"),plan.get("uncertain"),plan.get("excluded",[])
    require(isinstance(plan.get("reason"),str) and bool(plan["reason"].strip()),"方案缺少分组理由 reason")
    require(isinstance(groups,list) and all(isinstance(g,list) and g for g in groups)
            and isinstance(unclear,list) and isinstance(excluded,list), "groups/uncertain/excluded 格式不正确")
    cited=[n for group in groups for n in group]+unclear+excluded
    require(all(isinstance(n,str) and n in mapping for n in cited),"方案引用未知候选 ID")
    require(len(set(cited))==len(cited),"同一候选不能重复归组或同时标记不确定/排除")
    unresolved=sorted(set(unclear)|(mapping.keys()-set(cited)))
    complete=packet["selection"]["candidateSetComplete"] and not unresolved
    context_names={roles["floor"],*roles["walls"].values()}
    scene={name:meshes[name] for name in context_names}
    groupinfo={}; invalid={}
    for i,ids in enumerate(groups,1):
        key=f"G{i:03d}"
        while key in scene:
            key="@"+key
        tri,problem,vol=group_geometry([meshes[mapping[k]] for k in ids])
        scene[key]=tri
        groupinfo[key]={"candidateIds":ids,"sourceNodes":[mapping[n] for n in ids],"volumeM3":vol}
        if problem:
            invalid[key]=problem
    unknown_marker="unresolved"
    while unknown_marker in scene:
        unknown_marker+="_"
    furniture_ids=list(groupinfo)+([] if complete else [unknown_marker])
    result=inspect_room(scene,{**roles,"furniture":furniture_ids},door_threshold_m=threshold)
    for item in result["furniture"]:
        key=item["id"]
        item["label"]="家具组 "+key
        if key in invalid:
            result["notes"].append(f"{key} 的体积未获证明：{invalid[key]}。穿墙信息不足。")
            for wall in item["wallChecks"]:
                wall.update(status=UNKNOWN,intersectionVolumeM3=None,distanceM=None,penetrationPoint=None)
                wall.pop("relation",None);wall.pop("pointDefinition",None)
    if invalid:
        walls=[w for f in result["furniture"] for w in f["wallChecks"]]
        result["checks"]["wallPenetration"]={"status":status([UNKNOWN]+[w["status"] for w in walls]),
            "maxIntersectionVolumeM3":max((w["intersectionVolumeM3"] for w in walls
                                          if w["intersectionVolumeM3"] is not None),default=None)}
    result["overall"]=status(x["status"] for x in result["checks"].values())
    result["source"]={"format":"glTF 2.0 / GLB","glbSha256":source_hash,"roomRoles":roles}
    result["grouping"]={"inputSha256":packet_hash,"selection":packet["selection"],
                        "reason":plan["reason"],"groups":groupinfo,"uncertain":unresolved,
                        "excluded":excluded,"candidates":mapping,"complete":complete}
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=BASE.parent/"模型资料"/"AI-Geometry-Models.zip")
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export",metavar="PACKET.json",type=Path,help="Write anonymous geometry and print both required SHA-256 values")
    mode.add_argument("--apply",metavar="PLAN.json",type=Path,help="Apply groups/uncertain/excluded/reason with matching fingerprints")
    cli.add_argument("--scope",type=Path,help="JSON with optional room, candidateNodes, candidateSetComplete")
    cli.add_argument("--output",type=Path,help="Report file for --apply; default is stdout")
    cli.add_argument("--door-threshold",type=float,default=1.)
    args=cli.parse_args()
    try:
        dest=args.export or args.output
        inputs=[p.resolve() for p in (args.source,args.scope,args.apply) if p]
        require(not dest or dest.resolve() not in inputs, "输出路径不能覆盖源模型、范围或答卷")
        require(not args.export or args.output is None, "--export 的文件名就是输出，请勿与 --output 同用")
        doc,binary,glb_sha=load_glb(args.source)
        require(not any("skin" in n or any(n.get("weights",[])) for n in doc["nodes"])
                and not any(any(m.get("weights",[])) for m in doc["meshes"]),
                "此入口仅接受静态三角网格；请先导出最终烘焙形状")
        meshes=load_triangles(doc,binary)
        scope=read(args.scope) if args.scope else {}
        if args.export:
            packet,_,_=make_packet(meshes,glb_sha,scope)
            raw=serialize(packet);args.export.write_bytes(raw)
            print(json.dumps({"sourceSha256":glb_sha,"inputSha256":fingerprint(raw),
                              "candidateCount":len(packet["nodes"])},ensure_ascii=False,indent=2))
        else:
            raw=args.apply.read_bytes()
            result=apply_answer(meshes,glb_sha,scope,json.loads(raw.decode("utf-8-sig")),args.door_threshold)
            result["grouping"]["planSha256"]=fingerprint(raw)
            text=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
            if args.output:
                args.output.write_text(text+"\n",encoding="utf-8")
            else:
                print(text)
    except (OSError,ValueError,KeyError) as error:
        cli.exit(2,f"无法完成检查：{error}\n")


if __name__=="__main__":
    main()
