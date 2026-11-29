"""Regressions for the real-model plan executor. These do not score an AI."""
import numpy as np
import manifold3d as md

import glb_plan as live
from check_layout import PASS, infer_roles


def plan_for(meshes, source_hash, members, incomplete=False):
    packet, _, mapping = live.make_packet(meshes,source_hash)
    ids = [key for key,name in mapping.items() if name in members]
    other = sorted(set(mapping)-set(ids))
    return {"inputSha256":live.fingerprint(live.serialize(packet)), "sourceSha256":source_hash,
            "groups":[ids],"excluded":other[1:] if incomplete else other,"uncertain":[],
            "reason":"测试夹具给定分组，只验证执行器，不计入 AI 结果。"}


def main():
    d,b,sha=live.load_glb(live.BASE.parent/"模型资料"/"AI-Geometry-Models.zip")
    meshes=live.load_triangles(d,b)
    chair,=infer_roles(meshes)["furniture"]
    answer=plan_for(meshes,sha,[chair])
    initial=live.apply_answer(meshes,sha,{},answer)
    assert initial["checks"]["count"]["count"]==1
    assert abs(initial["checks"]["doorClearance"]["minimumM"]-.47)<1e-6
    assert initial["checks"]["wallPenetration"]["status"]==PASS

    edited=dict(meshes)
    full=edited.pop(chair)
    edited["fragment1"], edited["fragment2"]=full[::2], full[1::2]
    split=plan_for(edited,sha,["fragment1","fragment2"])
    result=live.apply_answer(edited,sha,{},split)
    assert np.isclose(result["grouping"]["groups"]["G001"]["volumeM3"],
                      initial["grouping"]["groups"]["G001"]["volumeM3"])
    assert result["checks"]==initial["checks"]
    try:
        live.apply_answer(edited,sha,{},answer)
    except ValueError as error:
        assert "指纹" in str(error)
    else:
        raise AssertionError("different packet accepted")
    try:
        live.apply_answer(meshes,"0"*64,{},answer)
    except ValueError as error:
        assert "GLB 指纹" in str(error)
    else:
        raise AssertionError("different GLB accepted")

    edited.pop("fragment2")
    open_result=live.apply_answer(edited,sha,{},plan_for(edited,sha,["fragment1"]))
    assert open_result["checks"]["wallPenetration"]["status"]==live.UNKNOWN
    assert open_result["checks"]["footprint"]["status"]==PASS
    partial=live.apply_answer(meshes,sha,{},plan_for(meshes,sha,[chair],incomplete=True))
    assert partial["checks"]["doorClearance"]["status"]=="不通过"
    assert partial["checks"]["footprint"]["status"]==live.UNKNOWN
    assert not partial["grouping"]["complete"]
    def cube_mesh(dx):
        obj=md.Manifold.cube((1,1,1)).translate((dx,0.,0.)).to_mesh64()
        return obj.vert_properties[obj.tri_verts,:3]
    _, err, volume=live.group_geometry([cube_mesh(0.),cube_mesh(.5)])
    assert err is None and abs(volume-1.5)<1e-9
    print("PASS real GLB grouping, closed shell reconstructed across nodes, two fingerprint refusals, "
          "open mesh/partial-plan uncertainty and 1.5 m³ overlapping-solid union")


if __name__=="__main__":
    main()
