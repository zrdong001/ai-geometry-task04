"""Rebuild a controlled re-export of the official GLB, freeze the key, or replay a blind answer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))

SOURCE = CODE.parent / "模型资料" / "AI-Geometry-Models.zip"
CHAIR = "C040"  # Organizer's original object identity, used only by the experiment builder.
EXPECTED_SOURCE_SHA = "3e68e8f299e8600c2aeba39ed44b7f6142fdc14a277001e941d1e2fcb54c76e2"
HERE = Path(__file__).resolve().parent


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def signed_faces(tris):
    # Preserve vertex winding, vertex order, floating coordinates and duplicate counts.
    return hash_bytes(b"".join(sorted(np.asarray(t, dtype="<f8").tobytes() for t in tris)))


def compact(report):
    return {"statuses": {k: v["status"] for k, v in report["checks"].items()},
            "overall": report["overall"], "count": report["checks"]["count"]["count"],
            "minimumM": report["checks"]["doorClearance"].get("minimumM"),
            "wallVolumeM3": report["checks"]["wallPenetration"].get("maxIntersectionVolumeM3")}


def dump(path, data):
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def read(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def freeze(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError("Existing frozen reference differs")
    else:
        with path.open("xb") as f:
            f.write((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def partition(tris):
    centroids = tris.mean(axis=1)
    midpoint = (tris.min(axis=(0, 1)) + tris.max(axis=(0, 1))) / 2
    labels = []
    for x, y, z in centroids:
        if z < .3949:
            labels.append(int(x > midpoint[0]) + 2 * int(y > midpoint[1]))
        elif z <= .4501:
            labels.append(4)
        else:
            labels.append(5)
    return np.asarray(labels)


def rebuild(work):
    from check_layout import infer_roles, inspect_room, room_frame
    from glb_plan import make_packet, serialize
    from model_io import accessor, load_glb, load_triangles

    work.mkdir(parents=True, exist_ok=True)
    doc, binary, original_sha = load_glb(SOURCE)
    if original_sha != EXPECTED_SOURCE_SHA:
        raise ValueError("Unexpected official GLB version")
    original = load_triangles(doc, binary)
    original_roles = infer_roles(original)
    if original_roles["furniture"] != [CHAIR]:
        raise ValueError("Reference room no longer binds only the original chair")
    transform, _ = room_frame(original, original_roles)
    labels = partition(transform(original[CHAIR]))
    node = next(n for n in doc["nodes"] if n.get("name") == CHAIR)
    prim, = doc["meshes"][node.pop("mesh")]["primitives"]
    indices = accessor(doc, binary, prim["indices"]).reshape(-1, 3)
    if len(indices) != len(labels) or set(labels) != set(range(6)) or "children" in node:
        raise ValueError("Unexpected source chair topology")
    blob = bytearray(binary)
    part_names = []
    for label in range(6):
        selected = indices[labels == label].astype("<u4")
        data = selected.tobytes()
        blob.extend(b"\0" * (-len(blob) % 4))
        view_index = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data),
                                   "target": 34963})
        blob.extend(data)
        acc_index = len(doc["accessors"])
        doc["accessors"].append({"bufferView": view_index, "componentType": 5125, "count": selected.size,
                                 "type": "SCALAR", "min": [int(selected.min())], "max": [int(selected.max())]})
        mesh_index = len(doc["meshes"])
        doc["meshes"].append({"primitives": [{**prim, "indices": acc_index}]})
        name = "piece_" + str(label)
        part_names.append(name)
        node.setdefault("children", []).append(len(doc["nodes"]))
        doc["nodes"].append({"name": name, "mesh": mesh_index})
    doc["buffers"][0]["byteLength"] = len(blob)
    header = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    chunks = struct.pack("<I4s", len(header), b"JSON") + header + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    variant = work / "variant.glb"
    variant.write_bytes(struct.pack("<4sII", b"glTF", 2, 12+len(chunks)) + chunks)
    derived_doc, derived_binary, derived_sha = load_glb(variant)
    derived = load_triangles(derived_doc, derived_binary)
    raw_chair = signed_faces(original[CHAIR])
    split_chair = signed_faces(np.concatenate([derived[name] for name in part_names]))
    others = set(original) - {CHAIR}
    if raw_chair != split_chair or set(derived) != others | set(part_names):
        raise ValueError("Chair face multiset or scene membership changed")
    if any(not np.array_equal(original[name], derived[name]) for name in others):
        raise ValueError("Another object's triangles changed")
    packet, _, mapping = make_packet(derived, derived_sha)
    packet_raw = serialize(packet)
    (work / "candidates.json").write_bytes(packet_raw)
    ids = sorted(k for k, name in mapping.items() if name in part_names)
    if len(ids) != len(part_names):
        raise ValueError("A chair fragment dropped out of the candidate packet")
    reference = {"originalSha256": original_sha, "sourceSha256": derived_sha, "inputSha256": hash_bytes(packet_raw),
                 "chairOrientedTriangleMultisetSha256": raw_chair, "derivedChairOrientedTriangleMultisetSha256": split_chair,
                 "chairTriangleCount": len(original[CHAIR]), "otherMeshCountIdentical": len(others),
                 "fragmentFaceCounts": [len(derived[n]) for n in part_names], "candidateCount": len(mapping),
                 "groups": [ids], "uncertain": [], "excluded": sorted(set(mapping)-set(ids)),
                 "expected": compact(inspect_room(original, original_roles)), "doorToleranceM": 1e-6}
    return variant, reference


def run_cli(script, *args):
    subprocess.run([sys.executable, "-X", "utf8", str(CODE/script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Directory for the derived GLB and temporary products.")
    parser.add_argument("--reference", type=Path, default=HERE/"reference.json")
    parser.add_argument("--plan", type=Path, help="Replay the reviewer's answer against the frozen reference.")
    parser.add_argument("--result", type=Path, help="Save the compact paired result.")
    args = parser.parse_args()
    if bool(args.plan) != bool(args.result):
        parser.error("--plan and --result are used together")
    work = args.work.resolve()
    variant, reference = rebuild(work)
    if args.plan and not args.reference.is_file():
        raise ValueError("Scoring requires a pre-existing frozen reference")
    freeze(args.reference, reference)
    print("referenceSha256", hash_bytes(args.reference.read_bytes()))
    print("inputSha256", reference["inputSha256"])
    if not args.plan:
        return
    run_cli("check_layout.py", "--source", variant, "--output", work/"auto.json")
    run_cli("glb_plan.py", "--source", variant, "--apply", args.plan, "--output", work/"review.json")
    raw_auto = read(work/"auto.json")
    raw_grouped = read(work/"review.json")
    auto = compact(raw_auto)
    grouped = compact(raw_grouped)
    expected = reference["expected"]
    answer = read(args.plan)
    correct_groups = sorted(sorted(g) for g in answer["groups"]) == reference["groups"]
    correct_inventory = correct_groups and sorted(answer["uncertain"]) == reference["uncertain"] and sorted(answer["excluded"]) == reference["excluded"]
    agrees = grouped["statuses"] == expected["statuses"] and grouped["count"] == expected["count"] and grouped["overall"] == expected["overall"]
    distance_agrees = grouped["minimumM"] is not None and abs(grouped["minimumM"] - expected["minimumM"]) <= reference["doorToleranceM"]
    details = {"referenceSha256": hash_bytes(args.reference.read_bytes()), "inputSha256": reference["inputSha256"],
               "planSha256": hash_bytes(args.plan.read_bytes()), "original": expected, "splitAuto": auto,
               "splitReviewed": grouped, "chairGroupingMatches": correct_groups,
               "inventoryMatches": correct_inventory, "fourChecksAndCountMatch": agrees,
               "referenceMatchingChecks": [k for k, status in grouped["statuses"].items()
                                           if status == expected["statuses"][k]],
               "splitAutoConfirmedCountComplete": raw_auto["checks"]["count"]["complete"],
               "splitReviewedConfirmedCountComplete": raw_grouped["checks"]["count"]["complete"],
               "splitReviewedUncertain": raw_grouped["grouping"]["uncertain"],
               "splitReviewedChairVolumeM3": next(iter(raw_grouped["grouping"]["groups"].values()), {}).get("volumeM3"),
               "doorDistanceMatches": distance_agrees, "faceMultisetIdentical": True}
    dump(args.result, details)
    print(json.dumps(details, ensure_ascii=False))


if __name__ == "__main__":
    main()

