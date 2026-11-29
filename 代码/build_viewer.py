"""Embed the GLB solver and independent OBJ review results in an offline exhibit."""
import json
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def real_glb_summary(source_sha):
    lab = ROOT / "真实模型审查"
    inputs = (lab / "glb_candidates.json").read_bytes()
    answer = (lab / "real_ai_plan.json").read_bytes()
    packet, plan = (json.loads(raw.decode("utf-8-sig")) for raw in (inputs, answer))
    report = json.loads((lab / "real_report.json").read_text(encoding="utf-8-sig"))
    binding = report["grouping"]
    input_sha, plan_sha = sha256(inputs).hexdigest(), sha256(answer).hexdigest()
    if not (plan["sourceSha256"] == packet["sourceSha256"] == report["source"]["glbSha256"] == source_sha
            and plan["inputSha256"] == binding["inputSha256"] == input_sha
            and binding["planSha256"] == plan_sha):
        raise ValueError("The real GLB review uses a different model, packet or AI plan")
    approved = sorted(sorted(g) for g in plan["groups"])
    executed = sorted(sorted(g["candidateIds"]) for g in binding["groups"].values())
    if approved != executed or set(binding["candidates"]) != {n["id"] for n in packet["nodes"]}:
        raise ValueError("Executed furniture groups differ from the real candidate packet or plan")
    split_dir = lab / "拆分复核"
    split = json.loads((split_dir / "result.json").read_text(encoding="utf-8-sig"))
    ref = (split_dir / "reference.json").read_bytes()
    trial = (split_dir / "answer.json").read_bytes()
    if sha256(ref).hexdigest() != split["referenceSha256"] or sha256(trial).hexdigest() != split["planSha256"]:
        raise ValueError("Split-chair replay is not bound to its reference and answer")
    reference = json.loads(ref)
    answer = json.loads(trial)
    if reference["originalSha256"] != source_sha or reference["inputSha256"] != answer["inputSha256"] or reference["inputSha256"] != split["inputSha256"]:
        raise ValueError("Split-chair audit belongs to a different model or candidate packet")
    split_summary = {"faces":reference["chairTriangleCount"], "fragments":len(reference["fragmentFaceCounts"]),
                     "uncertain":len(answer["uncertain"]), "auto":split["splitAuto"], "review":split["splitReviewed"]}
    return {"split":split_summary, "candidateCount":len(packet["nodes"]), "groups":plan["groups"], "excluded":binding["excluded"],
            "uncertain":binding["uncertain"], "reason":plan["reason"], "checks":report["checks"],
            "overall":report["overall"], "inputSha256":input_sha, "planSha256":plan_sha}


def method_comparison():
    study = ROOT / "策略实验"
    score = json.loads((study / "scorecard.json").read_text(encoding="utf-8-sig"))
    files = {"inputSha256":"cases.json", "planSha256":"ai_plan.json",
             "truthSha256":"truth.json", "protocolSha256":"protocol.json"}
    for field, filename in files.items():
        if score[field] != sha256((study / filename).read_bytes()).hexdigest():
            raise ValueError(f"The scorecard does not match its {filename}")
    if not score["cases"] or len({c["id"] for c in score["cases"]}) != len(score["cases"]):
        raise ValueError("An experiment must have uniquely labelled cases")
    seat = json.loads((study / "seat_audit.json").read_text(encoding="utf-8-sig"))
    for field in ("inputSha256", "truthSha256"):
        if seat[field] != score[field]:
            raise ValueError("Seat grouping audit used different inputs or reference answers")
    score["seatControl"] = {"stage":seat["stage"], "rule":seat["rule"], "metrics":seat["metrics"]}
    return score


def build():
    result = json.loads((ROOT / "results.json").read_text(encoding="utf-8-sig"))
    raw_review = (ROOT / "ai_review.json").read_bytes()
    review = json.loads(raw_review.decode("utf-8-sig"))
    validation = json.loads((ROOT / "validation.json").read_text(encoding="utf-8-sig"))
    if not {"count", "footprint", "doorClearance", "wallPenetration"} <= result["checks"].keys():
        raise ValueError("The four Task 04 checks are required")
    if not result["room"].get("floor") or not isinstance(result["furniture"], list):
        raise ValueError("The report needs the room floor and furniture inventory")
    if review["sourceFormat"] != "OBJ" or not {"count","footprint","door","wall"} <= review["checks"].keys():
        raise ValueError("Expected an independent OBJ review of all four checks")
    if validation["objReviewSha256"] != sha256(raw_review).hexdigest():
        raise ValueError("The validation run used a different OBJ review")
    data = json.dumps({"glb": result, "obj": review, "validation": validation, "experiment": method_comparison(),
                       "realGlb":real_glb_summary(result["source"]["glbSha256"])},
                      separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    template = (ROOT / "viewer.html.in").read_text(encoding="utf-8")
    if any(template.count(slot) != 1 for slot in ("__INSPECTION_DATA__", "__EXPERIMENT_JS__", "__BLUEPRINT_CSS__")):
        raise ValueError("Expected unique data, script and style slots")
    dest = ROOT.parent / "家具摆放检查.html"
    script = (ROOT / "experiment-viewer.js").read_text(encoding="utf-8")
    style = (ROOT / "blueprint.css").read_text(encoding="utf-8")
    dest.write_text(template.replace("__BLUEPRINT_CSS__", style).replace("__EXPERIMENT_JS__", script)
                    .replace("__INSPECTION_DATA__", data.replace("<", "\\u003c")), encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    build()
