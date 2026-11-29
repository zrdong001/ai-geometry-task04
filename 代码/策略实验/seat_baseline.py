"""Post-reveal, seat-template baseline for the synthetic axis-aligned boxes only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from plan_engine import apply_plan

HERE = Path(__file__).resolve().parent


def seat_panel(box):
    low, high = box
    width, depth, height = [b - a for a, b in zip(low, high)]
    return low[2] > .15 and min(width, depth) >= .20 and height <= min(width, depth) / 3


def within_seat(bounds, boxes):
    return all(bounds[0][axis] - 1e-6 <= corner[axis] <= bounds[1][axis] + 1e-6
               for box in boxes for corner in box for axis in (0, 1))


def plan(case):
    seats = [(n["id"], box) for n in case["nodes"] for box in n["boxes"] if seat_panel(box)]
    groups = {node_id: [] for node_id, _ in seats}
    unknown = []
    for node in case["nodes"]:
        matching = [node_id for node_id, box in seats if within_seat(box, node["boxes"])]
        if len(matching) == 1:
            groups[matching[0]].append(node["id"])
        elif matching or any(b[0][2] <= 1e-6 for b in node["boxes"]):
            unknown.append(node["id"])
    return {"id": case["id"], "groups": [g for g in groups.values() if g], "uncertain": unknown,
            "reason": "以水平座板为候选锚点，归入投影位于唯一座板范围内的节点；未归组的落地节点或歧义节点留为未知。"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=HERE/"cases.json")
    cli.add_argument("--plan", type=Path, help="Write the rule's answer without reading a key.")
    cli.add_argument("--truth", type=Path, default=HERE/"truth.json")
    cli.add_argument("--output", type=Path, default=HERE/"seat_audit.json")
    args = cli.parse_args()
    source = args.input.read_bytes()
    packet = json.loads(source.decode("utf-8-sig"))
    inputs_hash = sha256(source).hexdigest()
    plans = [plan(case) for case in packet["cases"]]
    if args.plan:
        args.plan.write_bytes((json.dumps({"inputSha256": inputs_hash, "cases": plans}, ensure_ascii=False,
                                          indent=2)+"\n").encode("utf-8"))
        return
    # Generate all predictions first. Only scoring imports the shared reference metrics.
    audits = [apply_plan(case, proposal) for case, proposal in zip(packet["cases"], plans)]
    from score_cases import metrics
    truth_raw = args.truth.read_bytes()
    reference = json.loads(truth_raw.decode("utf-8-sig"))
    if reference["inputSha256"] != inputs_hash:
        raise ValueError("Reference and input fingerprints differ")
    truths = {row["id"]: row for row in reference["cases"]}
    inputs = [c["id"] for c in packet["cases"]]
    if len(set(inputs)) != len(inputs) or set(truths) != set(inputs) or len(truths) != len(reference["cases"]):
        raise ValueError("Case IDs do not match")
    rows = [{"truth": truths[p["id"]], "runs": {"seat": audit}} for p, audit in zip(plans, audits)]
    result = {"stage": "2026-11-25 揭晓后设计的固定几何规则，适用公开轴对齐箱体题型。未纳入原协议。",
              "inputSha256": inputs_hash, "truthSha256": sha256(truth_raw).hexdigest(),
              "rule": "水平板下表面高于 0.15 m、短边至少 0.20 m、厚度至多为短边的三分之一。将水平投影完全落入唯一座板范围内的节点归为同一件；未归组的落地节点和匹配多个座板的节点待定。",
              "metrics": metrics(rows, "seat"), "cases": [dict(id=i, **a) for i, a in zip(inputs, audits)]}
    args.output.write_bytes((json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8"))
    print(json.dumps(result["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()

