"""Run a proposed grouping against a case packet without access to the answer key."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def evaluate(packet_path, plan_path):
    from plan_engine import apply_plan

    raw=packet_path.read_bytes()
    packet=json.loads(raw.decode("utf-8-sig"))
    answers=json.loads(plan_path.read_text(encoding="utf-8-sig"))
    fingerprint=sha256(raw).hexdigest()
    if answers.get("inputSha256")!=fingerprint:
        raise ValueError("方案的输入指纹与所选场景包不一致")
    predictions={p["id"]:p for p in answers["cases"]}
    case_ids=[c["id"] for c in packet["cases"]]
    if (set(predictions)!=set(case_ids) or len(case_ids)!=len(set(case_ids))
            or len(predictions)!=len(answers["cases"])):
        raise ValueError("场景与方案必须一一对应")
    outputs=[]
    for case in packet["cases"]:
        plan=predictions[case["id"]]
        ids={n["id"] for n in case["nodes"]}
        groups = plan["groups"]
        if any(not g for g in groups):
            raise ValueError("不能将空组标为家具")
        cited=[n for group in groups for n in group]+plan["uncertain"]
        if len(cited)!=len(set(cited)) or set(cited)-ids:
            raise ValueError("方案含重复或不属于本场景的节点编号")
        outputs.append({"id":case["id"],"audit":apply_plan(case,plan)})
    return {"inputSha256":fingerprint,"planSha256":sha256(plan_path.read_bytes()).hexdigest(),"cases":outputs}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("packet",type=Path)
    cli.add_argument("plan",type=Path)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    result=json.dumps(evaluate(args.packet,args.plan),ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:
        args.output.write_text(result+"\n",encoding="utf-8")
    else:
        print(result)
