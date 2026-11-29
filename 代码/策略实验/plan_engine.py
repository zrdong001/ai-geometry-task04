"""Apply an anonymous furniture assembly plan using only its input and the geometry engine."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from box_mesh import solid
from check_layout import inspect_room

KEYS=("count","footprint","doorClearance","wallPenetration")


def canonical(groups):
    return sorted(sorted(g) for g in groups)


def node_boxes(case):
    return {n["id"]:n["boxes"] for n in case["nodes"]}


def architecture(room):
    w,d,h=room["width"],room["depth"],room["height"]
    if not all(np.isfinite(v) and v>0 for v in (w,d,h)) or h<=2.1:
        raise ValueError("需要正的房间宽深以及高于 2.1 m 的墙体")
    prev=0.;left=[]
    for a,b in sorted(room["leftOpenings"]):
        if not prev<=a<b<=d:
            raise ValueError("门洞底边越界或相互重叠")
        if a>prev:left.append(([-.2,prev,0],[0,a,h]))
        left.append(([-.2,a,2.1],[0,b,h]));prev=b
    if prev<d:left.append(([-.2,prev,0],[0,d,h]))
    return {"floor":solid([([0,0,-.12],[w,d,0])]),"left":solid(left),
            "back":solid([([-.2,d,0],[w+.2,d+.2,h])]),"right":solid([([w,0,0],[w+.2,d,h])])}


def apply_plan(case,plan):
    """Apply any explicit plan to anonymous box meshes; truth.json is never accessed."""
    ids=[n["id"] for n in case["nodes"]];boxes=node_boxes(case)
    if len(ids)!=len(boxes) or plan.get("id")!=case["id"]:
        raise ValueError("场景/方案编号不匹配，或场景含有重复节点")
    for node,items in boxes.items():
        arr=np.array(items,dtype=float)
        if arr.ndim!=3 or arr.shape[1:]!=(2,3) or not len(arr) or not np.isfinite(arr).all() or (arr[:,1]<=arr[:,0]).any():
            raise ValueError("节点含有无效的三维实体盒："+node)
    groups=plan["groups"];uncertain=plan["uncertain"]
    cited=[n for g in groups for n in g]+uncertain
    if any(not g for g in groups) or len(cited)!=len(set(cited)) or set(cited)-set(ids):
        raise ValueError("方案存在空组、重复引用或陌生节点")
    meshes=architecture(case["room"])
    furniture=[]
    for i,g in enumerate(canonical(groups)):
        name=f"joined_{i}"
        # solid() emits the boundary of the exact axis-aligned union: shared
        # internal faces are absent; handles both gaps and disjoint components.
        meshes[name]=solid([b for node in g for b in boxes[node]])
        furniture.append(name)
    if uncertain or not case["inventory"]["candidateListComplete"]:
        furniture.append("unresolved_inventory")
    roles={"floor":"floor","walls":{k:k for k in ("left","back","right")},"furniture":furniture}
    audit=inspect_room(meshes,roles,door_threshold_m=case["doorThresholdM"])
    return {"groups":canonical(groups),"uncertain":sorted(uncertain),"reason":plan.get("reason",""),
            "statuses":{k:audit["checks"][k]["status"] for k in KEYS},
            "overall":audit["overall"],"minimumM":audit["checks"]["doorClearance"]["minimumM"],
            "count":audit["checks"]["count"]["count"],"countComplete":audit["checks"]["count"]["complete"]}
