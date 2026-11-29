"""Execute grouping plans with a shared mesh engine and score only after sealing."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from model_io import _shape
from plan_engine import apply_plan, canonical, node_boxes, KEYS

P,F,U="通过","不通过","信息不足"
METHODS={"node":"逐节点形状筛选","connected":"接触连通后筛选","ai":"AI 封存归组"}


def chair_prior(boxes,room):
    # Match check_layout.infer_roles' size/floor priors. The room is provided
    # identically to every strategy; only the candidate grouping stage varies.
    vertices=np.array([[x,z,-y] for a,b in boxes for x,y,z in product(*zip(a,b))])
    shape=_shape("",vertices)
    w=min(room["width"],room["depth"]);h=room["height"]
    in_room=all(vertices[:,k].max()>=lo-.08*w and vertices[:,k].min()<=hi+.08*w for k,lo,hi in
                ((0,0,room["width"]),(2,-room["depth"],0)))
    return shape is not None and in_room and abs(shape.bottom)<.025*h and .12*h<shape.height<.58*h and (
        .06*w<shape.sides[0] and shape.sides[1]<.45*w and shape.sides[0]>.25*shape.sides[1])


def filter_clusters(case,clusters,reason):
    boxes=node_boxes(case)
    recognized=[c for c in clusters if chair_prior([b for key in c for b in boxes[key]],case["room"])]
    # Mirrors the formal automatic binding's "no plausible chair" uncertainty.
    # A genuinely empty and complete list is direct evidence of zero candidates.
    uncertain=sorted(boxes) if boxes and not recognized else []
    return {"id":case["id"],"groups":canonical(recognized),"uncertain":uncertain,"reason":reason}


def node_plan(case):
    return filter_clusters(case,[[n["id"]] for n in case["nodes"]],"逐个节点应用落地高度和水平尺寸先验。")


def touch(a,b,gap=.001):
    return any(all(max(x[0][i],y[0][i])-min(x[1][i],y[1][i])<=gap+1e-12 for i in range(3))
               for x in a for y in b)


def connected_plan(case,tolerance_m=.001):
    boxes=node_boxes(case)
    remaining=set(boxes); clusters=[]
    while remaining:
        root=min(remaining);remaining.remove(root)
        component=[];stack=[root]
        while stack:
            current=stack.pop();component.append(current)
            neighbors=[other for other in sorted(remaining) if touch(boxes[current],boxes[other],tolerance_m)]
            remaining.difference_update(neighbors);stack.extend(neighbors)
        clusters.append(component)
    return filter_clusters(case,clusters,f"先按各轴 {1000*tolerance_m:g} mm 接触容差求节点连通分量，再施加同一形状筛选。")


def data(filename):
    raw=(HERE/filename).read_bytes()
    return json.loads(raw.decode("utf-8-sig")),sha256(raw).hexdigest()


def groups_match(result,truth):
    return result["groups"]==canonical(truth["groups"]) and result["uncertain"]==sorted(truth["uncertain"])


def metrics(rows,key):
    total=len(rows)
    results=[(r["runs"][key],r["truth"]) for r in rows]
    return {"cases":total,"groupCorrect":sum(groups_match(r,t) for r,t in results),
            "countCorrect":sum(r["count"]==t["count"] for r,t in results),
            "checkCorrect":sum(r["statuses"][k]==t["statuses"][k] for r,t in results for k in KEYS),
            "checkTotal":total*len(KEYS),"overallCorrect":sum(r["overall"]==t["overall"] for r,t in results),
            "falsePass":sum(t["overall"]==F and r["overall"]==P for r,t in results),
            "falseReject":sum(t["overall"]==P and r["overall"]==F for r,t in results),
            "unknownOverall":sum(r["overall"]==U for r,t in results),
            "correctAbstain":sum(t["overall"]==U and r["overall"]==U for r,t in results),
            "unnecessaryAbstain":sum(t["overall"]!=U and r["overall"]==U for r,t in results),
            "unknownAsPass":sum(t["overall"]==U and r["overall"]==P for r,t in results),
            "byCheck":{k:sum(r["statuses"][k]==t["statuses"][k] for r,t in results) for k in KEYS}}


def main():
    seal,_=data("ai_seal.json")
    packet,ih=data("cases.json");answers,ah=data("ai_plan.json")
    reference,th=data("truth.json");protocol,ph=data("protocol.json")
    hashes={"inputSha256":ih,"planSha256":ah,"truthSha256":th,"protocolSha256":ph}
    if not all(seal.get(k)==v for k,v in hashes.items()):
        raise ValueError("输入、答卷或真值与封存记录不同")
    if not all(obj["inputSha256"]==ih for obj in (answers,reference,protocol)) or protocol["truthSha256"]!=th:
        raise ValueError("实验输入的引用指纹不匹配")
    truth={c["id"]:c for c in reference["cases"]}
    ai={c["id"]:c for c in answers["cases"]}
    ids=[c["id"] for c in packet["cases"]]
    if not (len(set(ids))==len(ids)==len(ai)==len(answers["cases"])==len(truth)==len(reference["cases"])
            and set(ai)==set(ids)==set(truth)):
        raise ValueError("场景、答卷、真值必须一一对应")
    rows=[]
    for case in packet["cases"]:
        key=case["id"]; t=truth[key]
        oracle=apply_plan(case,t)
        if oracle["statuses"]!=t["statuses"] or oracle["overall"]!=t["overall"] or oracle["count"]!=t["count"]:
            raise ValueError(f"{key}: 设计者独立真值与几何引擎的判定矛盾 {oracle} {t}")
        d1,d2=t["minimumM"],oracle["minimumM"]
        if ((d1 is None)!=(d2 is None)) or (d1 is not None and abs(d1-d2)>1e-6):
            raise ValueError(f"{key}: 独立门段净距矛盾 {d1} {d2}")
        plans={"node":node_plan(case),"connected":connected_plan(case),"ai":ai[key]}
        rows.append({**case,"title":t["title"],"truth":t,"runs":{k:apply_plan(case,p) for k,p in plans.items()}})
    out={"schema":1,**hashes,"lockedUtc":seal.get("lockedUtc"),"methodNames":METHODS,
         "metrics":{k:metrics(rows,k) for k in METHODS},"cases":rows}
    # Secondary, explicitly post-reveal diagnostic. Keep the 1 mm baseline,
    # recorded AI, packet, truth and all primary scores unchanged.
    sensitivity=[]
    for gap_mm in (1,5,10):
        reruns={r["id"]:r["runs"]["connected"] if gap_mm==1 else
                apply_plan(r,connected_plan(r,gap_mm/1000)) for r in rows}
        changing=[r["id"] for r in rows if r["runs"]["connected"]["groups"]!=reruns[r["id"]]["groups"]
                  or r["runs"]["connected"]["uncertain"]!=reruns[r["id"]]["uncertain"]]
        sweep_rows=[{"truth":r["truth"],"runs":{"variant":reruns[r["id"]]}} for r in rows]
        sensitivity.append({"gapMm":gap_mm,"metrics":metrics(sweep_rows,"variant"),"changedCaseIds":changing,
                            "changedRuns":{i:reruns[i] for i in changing}})
    out["sensitivity"]={"stage":"解盲后附加诊断，容差方案未预注册，不纳入三路主评分",
                        "parameter":"仅改变连通图各轴间隙容差，保持分组筛选、输入和几何内核不变",
                        "runs":sensitivity}
    # The shared brief explicitly warns that an isolated featureless solid
    # can be furniture or a plinth. Also give the tuned rule that same guard.
    guarded=[]
    for row in rows:
        plan=connected_plan(row,.005)
        boxes=node_boxes(row)
        definite=[]
        for group in plan["groups"]:
            if sum(len(boxes[key]) for key in group)==1:
                plan["uncertain"].extend(group)
            else:
                definite.append(group)
        plan["groups"]=definite
        plan["reason"]="5 mm 连通后筛选；单独的无细部实心盒按公开用途约定列为待定。"
        report=apply_plan(row,plan)
        guarded.append({"truth":row["truth"],"runs":{"variant":report},"id":row["id"]})
    out["semanticControl"]={"stage":"解盲后对照，不纳入主评分","gapMm":5,
                           "rule":"将筛选出的孤立无细部单盒列为待定",
                           "metrics":metrics(guarded,"variant"),
                           "runs":{r["id"]:r["runs"]["variant"] for r in guarded}}
    (HERE/"scorecard.json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for k in METHODS:print(k, out["metrics"][k])


if __name__=="__main__":main()
