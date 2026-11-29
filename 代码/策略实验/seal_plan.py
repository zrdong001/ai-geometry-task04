"""Record local pre-reveal fingerprints for one completed blind plan."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def seal():
    files={"inputSha256":"cases.json","planSha256":"ai_plan.json","truthSha256":"truth.json","protocolSha256":"protocol.json"}
    hashes={k:sha256((ROOT/f).read_bytes()).hexdigest() for k,f in files.items()}
    casefile=json.loads((ROOT/"cases.json").read_text(encoding="utf-8-sig"))
    plan=json.loads((ROOT/"ai_plan.json").read_text(encoding="utf-8-sig"))
    if plan["inputSha256"]!=hashes["inputSha256"]:
        raise ValueError("方案指纹与输入不一致")
    case_ids={case["id"] for case in casefile["cases"]}
    if len(plan["cases"])!=len(case_ids) or {a["id"] for a in plan["cases"]}!=case_ids:
        raise ValueError("方案未逐一覆盖场景")
    dest=ROOT/"ai_seal.json"
    if dest.exists():
        receipt=json.loads(dest.read_text(encoding="utf-8"))
        if any(receipt.get(k)!=v for k,v in hashes.items()):
            raise ValueError("已封存的实验文件发生变化")
        return receipt
    if (ROOT/"scorecard.json").exists():
        raise ValueError("已有评分，不可追记揭晓前的封存时间")
    receipt={**hashes,"lockedUtc":datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with dest.open("x",encoding="utf-8") as f:
        json.dump(receipt,f,indent=2)
    return receipt


if __name__=="__main__":
    print(json.dumps(seal(),ensure_ascii=False))
