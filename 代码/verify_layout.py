"""Known-answer fixtures for Task 04. All meshes are synthetic, in memory."""
from box_mesh import solid
from pathlib import Path
from hashlib import sha256
import json

import numpy as np

from check_layout import infer_roles, inspect_room
from model_io import load_glb, load_triangles


def room(furniture=(), openings=((1.,2.),)):
    panels=[]; previous=0.
    for low,high in openings:
        if previous<low:
            panels.append(([-.2,previous,0],[0,low,3]))
        panels.append(([-.2,low,2.1],[0,high,3]))
        previous=high
    if previous<4:
        panels.append(([-.2,previous,0],[0,4,3]))
    meshes={"floor":solid([([0,0,-.12],[4.8,4,0])]),"left":solid(panels),
            "back":solid([([-.2,4,0],[5,4.2,3])]),
            "right":solid([([4.8,0,0],[5,4,3])])}
    meshes.update({f"fixture{i}":solid(boxes) for i,boxes in enumerate(furniture)})
    roles={"floor":"floor","walls":{key:key for key in ("left","back","right")},
           "furniture":[f"fixture{i}" for i in range(len(furniture))]}
    return meshes,roles


def sample(boxes, openings=((1.,2.),)):
    return inspect_room(*room([boxes],openings))


def status(result,name):
    s=result["checks"][name]["status"]
    return {"PASS":"通过","FAIL":"不通过","INSUFFICIENT":"信息不足"}.get(s,s)


def near(value,expected):
    np.testing.assert_allclose(value,expected,atol=1e-6,rtol=0)


def main():
    here=Path(__file__).resolve().parent
    tested=[]
    def box(x):
        return [([x,1.3,0],[x+.4,1.7,.5])]
    def marks(s,**expected):
        for key,wanted in expected.items():
            assert status(s,key)==wanted,(key,s["checks"][key],wanted)

    # Full static snapshots. Input triangles are never mutated by these tests.
    for x,label in ((.997,"不通过"),(1.,"通过"),(1.003,"通过")):
        s=sample(box(x))
        near(s["checks"]["doorClearance"]["minimumM"],x)
        marks(s,doorClearance=label,wallPenetration="通过",footprint="通过",count="通过")
        tested.append(f"距门 {x:.3f} m：{label}")

    fake=sample([([.86,1.3,0],[1.34,1.7,.5])])
    measured=fake["checks"]["doorClearance"]["minimumM"]
    near(measured,.86)
    door=fake["room"]["doorways"][0]["segment"]
    naive=float(np.linalg.norm(np.array([(.86+1.34)/2,(1.3+1.7)/2])-np.mean(door,axis=0)))
    near(naive,1.10)
    assert naive>=1 and measured<1
    marks(fake,doorClearance="不通过")
    tested.append("中心间距误放行")

    multiple=sample([([.8,.60,0],[1.2,.90,.5])],((.35,1.15),(2.7,3.5)))
    pairs=multiple["furniture"][0]["doorChecks"]
    assert len(multiple["room"]["doorways"])==len(pairs)==2
    distances=sorted(c["distanceM"] for c in pairs)
    near(distances[0],.80);near(distances[1],np.hypot(.8,1.8))
    marks(multiple,doorClearance="不通过")
    tested.append("两扇门分别测量，一扇不足即不通过")

    touching=sample([([0,3,0],[.2,3.4,.50])])
    marks(touching,wallPenetration="通过",footprint="通过")
    near(touching["checks"]["wallPenetration"]["maxIntersectionVolumeM3"],0)
    penetrating=sample([([-.03,3,0],[.17,3.4,.50])])
    marks(penetrating,wallPenetration="不通过",footprint="不通过")
    near(penetrating["checks"]["wallPenetration"]["maxIntersectionVolumeM3"],.006)
    near(penetrating["furniture"][0]["outsideAreaM2"],.012)
    tested.extend(["仅贴墙，无正体积交叠","穿墙 0.006 m³，越界 0.012 m²"])

    ring=[([1,1,0],[1.2,2,.4]),([1.8,1,0],[2,2,.4]),
          ([1.2,1,0],[1.8,1.2,.4]),([1.2,1.8,0],[1.8,2,.4])]
    hollow=sample(ring)
    near(hollow["furniture"][0]["footprintAreaM2"],.64)
    marks(hollow,footprint="通过")
    tested.append("带孔占地保留中间空洞")

    empty=inspect_room(*room())
    marks(empty,count="不通过")
    assert empty["checks"]["count"]["count"]==0
    unknown_meshes,unknown_roles=room()
    unknown_roles["furniture"]=None
    unknown=inspect_room(unknown_meshes,unknown_roles)
    marks(unknown,count="信息不足")
    tested.extend(["房间确认无家具","家具清单未知"])

    two=inspect_room(*room([box(1.1),box(.8)]))
    assert len(two["furniture"])==two["checks"]["count"]["count"]==2
    assert sorted(f["doorChecks"][0]["status"] for f in two["furniture"])==sorted(["通过","不通过"])
    tested.append("逐件检查两件家具")

    glb=json.loads((here/"results.json").read_text(encoding="utf-8-sig"))
    frozen=(here/"ai_review.json").read_bytes()
    assert sha256(frozen).hexdigest()=="e816964eee200677ad9b0b9c4d2e1e818896441890d5a1c8f788dabe7d7bbf38"
    obj=json.loads(frozen)
    from verify_obj import review
    assert review(here.parent/"模型资料"/"AI-Geometry-Models.zip")==obj
    for k,j in (("count","count"),("footprint","footprint"),("doorClearance","door"),("wallPenetration","wall")):
        assert status(glb,k)=={"PASS":"通过","FAIL":"不通过"}[obj["checks"][j]["status"]]
    near(glb["checks"]["doorClearance"]["minimumM"],obj["door"]["distanceM"])
    near(glb["furniture"][0]["footprintAreaM2"],.23)
    tested.append("GLB 与独立 OBJ 的四项判定、净距一致")

    # Fresh in-memory robustness variants only. The formal report always uses the original file.
    doc,binary,_=load_glb(here.parent/"模型资料"/"AI-Geometry-Models.zip")
    current=load_triangles(doc,binary)
    roles=infer_roles(current)
    threshold_trials=[]
    for threshold,expected in ((.45,"通过"),(.47,"通过"),(.50,"不通过")):
        alternate=inspect_room(current,roles,door_threshold_m=threshold)
        marks(alternate,doorClearance=expected)
        measured_m=alternate["checks"]["doorClearance"]["minimumM"]
        near(measured_m,glb["checks"]["doorClearance"]["minimumM"])
        threshold_trials.append({"thresholdM":threshold,"measuredM":measured_m,"status":expected})
        tested.append(f"同一原始模型保留原位，实验门槛 {threshold:.2f} m：{expected}")
    a=np.deg2rad(47.)
    turn=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    for scale in (1.,2.5):
        renamed={f"part-{i:02d}":scale*(mesh@turn.T)+[11,2,-9]
                 for i,mesh in enumerate(reversed(list(current.values())))}
        changed=inspect_room(renamed,infer_roles(renamed))
        near(changed["checks"]["doorClearance"]["minimumM"],scale*glb["checks"]["doorClearance"]["minimumM"])
        marks(changed,doorClearance=("通过" if scale==2.5 else "不通过"),count="通过",footprint="通过",wallPenetration="通过")
        tested.append(f"独立输入：匿名重排、刚体变换、模型尺度 ×{scale:g}")
    record={"fixtures":tested,"thresholdTrials":threshold_trials,"centerCounterexample":{"centerDistanceM":round(naive,9),
            "edgeDistanceM":round(measured,9),"thresholdM":1.0},"objReviewSha256":sha256(frozen).hexdigest()}
    (here/"validation.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"PASS {len(tested)} checks; counterexample {naive:.3f} m vs {measured:.3f} m")


if __name__=="__main__":
    main()
