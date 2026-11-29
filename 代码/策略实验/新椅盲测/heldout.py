"""Assemble a blind packet, lock both predictions, and replay the fixed comparison."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
BRIEF = ("米制房间，X向右、Y向后、Z向上。请识别用于单人坐的椅子或凳子，把属于同一件"
         "家具的匿名节点归组。其他有证据排除的物体不入组；用途或归属无法确定的节点列为"
         "uncertain。部件可以分件导出。candidateListComplete 为假表示有物品可能未导出。"
         "请仅给家具分组与理由，四项检查由下游程序计算。")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def freeze(name, value):
    data = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path = HERE / name
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"已封存的内容不一致：{name}")
    else:
        with path.open("xb") as f:
            f.write(data)


def verify_rule():
    for path, expected in read("规则冻结.json")["files"].items():
        if digest(STUDY / path) != expected:
            raise ValueError(f"规则、协议或评分函数已改变：{path}")


def prepare():
    verify_rule()
    rng = random.Random(112504)
    sources = {}
    rows = []
    for cohort in ("designed", "external"):
        packet_name, truth_name = cohort + "_inputs.json", cohort + "_truth.json"
        source_cases = read(packet_name)["cases"]
        truth_cases = read(truth_name)["cases"]
        answers = {case["id"]:case for case in truth_cases}
        ids = {c["id"] for c in source_cases}
        if not (len(ids) == len(source_cases) == len(answers) == len(truth_cases) and ids == answers.keys()):
            raise ValueError("设计清单和输入清单不一致")
        for name in (packet_name, truth_name):
            sources[name] = digest(HERE / name)
        rows.extend((cohort,c,answers[c["id"]]) for c in source_cases)

    rng.shuffle(rows)
    cases, references = [], []
    for i, (cohort, case, reference) in enumerate(rows, 1):
        case_id = f"H{i:02d}"
        nodes = list(case["nodes"])
        rng.shuffle(nodes)
        labels = rng.sample(range(1000,9999), len(nodes))
        rename = {n["id"]:f"n{label}" for n,label in zip(nodes,labels,strict=True)}
        if len(rename) != len(nodes):
            raise ValueError("节点编号重复")
        cases.append({key:case[key] for key in ("room","doorThresholdM","inventory")} |
                     {"id":case_id,"nodes":[{"id":rename[n["id"]],"boxes":n["boxes"]} for n in nodes]})
        references.append({key:reference[key] for key in ("title","overall","count","minimumM","statuses")} |
                          {"id":case_id,"cohort":cohort,"designId":case["id"],
                           "groups":[[rename[n] for n in g] for g in reference["groups"]],
                           "uncertain":[rename[n] for n in reference["uncertain"]]})
    freeze("blind_input.json", {"schema":1,"brief":BRIEF,"cases":cases})
    freeze("reference.json", {"inputSha256":digest(HERE/"blind_input.json"),"cases":references})
    files = {n:digest(HERE/n) for n in ("规则冻结.json","heldout.py","blind_input.json","reference.json")}
    freeze("试题封存.json", {"files":files | sources})
    print("已封存",len(cases),"个场景",files)


def verify_packet():
    verify_rule()
    for name, expected in read("试题封存.json")["files"].items():
        if digest(HERE/name) != expected:
            raise ValueError(f"输入或参考答案已改变：{name}")


def seal_answers():
    verify_packet()
    names = ("ai_plan.json","rule_plan.json")
    source_sha = digest(HERE/"blind_input.json")
    if any(read(name)["inputSha256"] != source_sha for name in names):
        raise ValueError("答卷引用的输入不符")
    freeze("预测封存.json", {"packetSealSha256":digest(HERE/"试题封存.json"),
                        "files":{n:digest(HERE/n) for n in names}})


def score():
    from plan_engine import apply_plan
    from score_cases import metrics, groups_match

    verify_packet()
    seal = read("预测封存.json")
    if seal["packetSealSha256"] != digest(HERE/"试题封存.json"):
        raise ValueError("预测与封存试题不匹配")
    for name, expected in seal["files"].items():
        if digest(HERE/name) != expected:
            raise ValueError(f"封存预测已改变：{name}")
    packet = read("blind_input.json")["cases"]
    ids = {c["id"] for c in packet}
    truth = {c["id"]:c for c in read("reference.json")["cases"]}
    plans = {}
    for method in ("ai","rule"):
        answers = read(method+"_plan.json")["cases"]
        plans[method] = {c["id"]:c for c in answers}
        if plans[method].keys() != ids or len(answers) != len(ids):
            raise ValueError(f"{method} 答案存在重复、缺少或多余案例")
    rows = []
    for case in packet:
        case_id=case["id"]
        ref=truth[case_id]
        oracle=apply_plan(case,ref)
        for key in ("count","statuses","overall"):
            if oracle[key] != ref[key]:
                raise ValueError(f"{case_id} 参考和几何引擎不一致：{key} {ref[key]} / {oracle[key]}")
        actual,expected=oracle["minimumM"],ref["minimumM"]
        if (actual is None)!=(expected is None) or (actual is not None and abs(actual-expected)>1e-5):
            raise ValueError(f"{case_id} 参考距离不一致：{actual} / {expected}")
        runs={m:apply_plan(case,answers[case_id]) for m,answers in plans.items()}
        rows.append({"id":case_id,"truth":ref,"runs":runs,
                     "groupMatch":{m:groups_match(a,ref) for m,a in runs.items()}})
    scores={}
    for cohort in ("all","designed","external"):
        sub=[r for r in rows if cohort=="all" or r["truth"]["cohort"]==cohort]
        scores[cohort]={m:metrics(sub,m) for m in plans}
    freeze("scores.json",{"predictionSealSha256":digest(HERE/"预测封存.json"),"metrics":scores,"cases":rows})
    print(json.dumps(scores,ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("prepare","seal-answers","score"))
    {"prepare":prepare,"seal-answers":seal_answers,"score":score}[cli.parse_args().step]()
