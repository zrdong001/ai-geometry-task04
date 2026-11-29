"""Captioned ending for the scored, held-out chair cases."""
from itertools import product
from math import hypot

from film_explainer import FIELD, GREEN, GRID, INK, RED, RULE, TEAL, TEXT, Shot, cam, patch
from film_scene import blend, box_faces, ramp, read


FOLDER = "策略实验/新椅盲测"
COHORTS = (("all", "全部房间"), ("designed", "构造案例"), ("external", "外部模型（盒体近似）"))
METHODS = (("ai", "AI"), ("rule", "规则"))
GROUP_COLORS = (GREEN, "#497b9d", "#88739c", "#647a48")
OTHER, UNCERTAIN = "#c0cbc5", "#c18749"
SPLIT_SEAT = "四块半座板，究竟有几把椅子？"
OFFICE = "都判出门距不足，为什么量出的距离不同？"
SCORE = "这次盲测，AI 有没有判错？"


def ratio(hits, n):
    return f"{hits} / {n}"


def group_correct(case, method):
    return case["groupMatch"][method]


def room_correct(case, method):
    return case["runs"][method]["overall"] == case["truth"]["overall"]


def nearest_to_door(nodes, plan, opening):
    selected = {node for group in plan["groups"] for node in group}
    a, b = opening
    candidates = []
    for node in nodes:
        if node["id"] not in selected:
            continue
        for (x,y,z), (_,back,top) in node["boxes"]:
            nearest_y = min(max(y,a),back)
            distance = hypot(x, max(0,y-b,a-back))
            candidates.append((distance,node["id"],(x,nearest_y,top)))
    return min(candidates)


def load_chair_test():
    score = read(f"{FOLDER}/scores.json")
    cases = score["cases"]
    inputs = {c["id"]: c for c in read(f"{FOLDER}/blind_input.json")["cases"]}
    if len(inputs) != len(cases) or {c["id"] for c in cases} != inputs.keys():
        raise ValueError("Blind geometry and scored case IDs differ")
    for cohort, _ in COHORTS:
        sample = [c for c in cases if cohort == "all" or c["truth"]["cohort"] == cohort]
        for method, _ in METHODS:
            observed = (len(sample), sum(group_correct(c, method) for c in sample),
                        sum(room_correct(c, method) for c in sample))
            stats = score["metrics"][cohort][method]
            if observed != (stats["cases"], stats["groupCorrect"], stats["overallCorrect"]):
                raise ValueError(f"Blind score rows disagree with totals for {cohort}/{method}")
    by_id = {c["id"]: c for c in cases}
    split, office = by_id["H10"], by_id["H06"]
    if not (split["runs"]["rule"]["count"] > split["truth"]["count"] == split["runs"]["ai"]["count"]
            and group_correct(split,"ai") and not group_correct(split,"rule")
            and room_correct(split,"ai") and not room_correct(split,"rule")
            and office["runs"]["rule"]["overall"] == office["runs"]["ai"]["overall"] == "不通过"
            and group_correct(office,"ai") and not group_correct(office,"rule")
            and abs(office["runs"]["ai"]["minimumM"]-office["truth"]["minimumM"]) < 1e-6
            and office["runs"]["rule"]["minimumM"] > office["truth"]["minimumM"]):
        raise ValueError("The two illustrated cases no longer support this edit. Review the new scores.")
    geometry = inputs[office["id"]]
    opening, = geometry["room"]["leftOpenings"]
    witnesses = {}
    for method, part in (("ai","n2973"), ("rule","n5216")):
        distance, node, point = nearest_to_door(geometry["nodes"], office["runs"][method], opening)
        if node != part or abs(distance-office["runs"][method]["minimumM"]) > 1e-6:
            raise ValueError("The office-chair clearance no longer reaches the illustrated component.")
        witnesses[method] = point
    return dict(metrics=score["metrics"], inputs=inputs, examples=(split,office), witnesses=witnesses)


def scope(case):
    cohort = dict(COHORTS)[case["truth"]["cohort"]]
    return f"新椅盲测   /   {cohort} · {case['id']}"


def status_color(status):
    return {"通过": TEAL, "不通过": RED}.get(status, TEXT)


def illustrate(p, nodes, groups, uncertain, reference, rect, age, witness=None):
    # Retain an object's colour when comparing a split or a merge.
    used_colors = set()
    palette = {}
    ordered = sorted(groups, key=lambda g: tuple(sorted(g)))
    for i, group in enumerate(ordered):
        matches = [len(set(group).intersection(ref)) for ref in reference]
        j = matches.index(max(matches)) if any(matches) else i
        if j in used_colors:
            j = next(k for k in range(len(reference),len(reference)+len(groups)) if k not in used_colors)
        used_colors.add(j)
        palette.update({node: GROUP_COLORS[j % len(GROUP_COLORS)] for node in group})
    palette.update({node: UNCERTAIN for node in uncertain})
    x, y, right, bottom = rect
    angle = (-147 if witness else 26) + 7 * ramp(age, 0, 3)
    project, depth = cam((0,0), (0,0,0), 1, angle, 24)
    boxes = [b for n in nodes for b in n["boxes"]]
    coords = [project(v) for lo, hi in boxes for v in product(*zip(lo, hi))]
    xs, ys = zip(*coords)
    scale = min((right-x-34)/max(max(xs)-min(xs), .01),
                (bottom-y-42)/max(max(ys)-min(ys), .01))
    dx = (x+right-scale*(min(xs)+max(xs))) / 2
    dy = (y+bottom-scale*(min(ys)+max(ys))) / 2
    def viewport(vertex):
        u, v = project(vertex)
        return dx + scale*u, dy + scale*v

    faces = []
    for node in nodes:
        color = palette.get(node["id"], OTHER)
        for b in node["boxes"]:
            for corners, light in box_faces(b):
                faces.append((sum(depth(v) for v in corners), corners, color, light))
    with p.clip(rect):
        for _, corners, color, light in sorted(faces, key=lambda f: f[0]):
            fill = blend("#293e3b", color, light)
            patch(p, corners, viewport, blend(fill, INK, .22), fill, .9)
        if witness:
            p.circle(*viewport(witness),6,RED,"#ffffff",2)


def case_drawing(p, case, data, methods, age):
    names = {"ai": "AI 分组", "rule": "座板规则"}
    truth = case["truth"]
    office = case is data["examples"][1]
    p.rect(40,145,732,465,FIELD)
    p.txt(62,165,truth["title"],26,INK,"bold")
    for i, method in enumerate(methods):
        x = 48+362*i
        plan = case["runs"][method]
        p.txt(x+174,223,names[method],22,TEXT,"bold","middle")
        illustrate(p, data["inputs"][case["id"]]["nodes"], plan["groups"],
                   plan.get("uncertain", []), truth["groups"], (x,264,x+350,537), age,
                   data["witnesses"][method] if office else None)
    p.line((405,226),(405,531),GRID,1)
    for i,color in enumerate(GROUP_COLORS[:min(4,max(len(case["runs"][m]["groups"]) for m in methods))]):
        p.rect(66+i*11,562,10,19,color)
    p.txt(122,557,"同色为一组",20,TEXT)
    for x, label, color in ((282,"待定",UNCERTAIN),(393,"其余节点",OTHER)):
        p.rect(x,562,19,19,color)
        p.txt(x+29,557,label,20,TEXT)
    if office:
        p.circle(566,571,6,RED,"#ffffff",2)
        p.txt(583,557,"离门最近处",20,TEXT)


def verdicts(p, case, is_office):
    truth = case["truth"]
    p.txt(818,165,"两种分组交给同一几何程序",23,TEXT,"bold")
    p.txt(988,231,"最短门距" if is_office else "识别数量",20,TEXT,"normal","middle")
    p.txt(1161,231,"房间总体",20,TEXT,"normal","middle")
    for index, (method, label) in enumerate((("rule","规则"),("ai","AI"))):
        y = 284+76*index
        run = case["runs"][method]
        value = f"{run['minimumM']:.3f} m" if is_office else f"{run['count']} 把"
        status = run["overall"]
        p.txt(818,y,label,28,INK,"bold")
        p.txt(988,y,value,27,TEAL if group_correct(case,method) else RED,"bold","middle")
        p.txt(1161,y,status,27,status_color(status),"bold","middle")
        p.line((818,y+46),(1226,y+46),RULE,1)
    p.txt(818,463,"参考",26,INK,"bold")
    value = f"{truth['minimumM']:.3f} m" if is_office else f"{truth['count']} 把"
    p.txt(988,463,value,27,INK,"bold","middle")
    p.txt(1161,463,truth["overall"],27,status_color(truth["overall"]),"bold","middle")
    if is_office:
        error_cm = 100*(case["runs"]["rule"]["minimumM"]-truth["minimumM"])
        p.txt(818,551,f"漏算扶手，门距高估了 {error_cm:.1f} 厘米。",22,TEXT)


def summary(p, data, age):
    centers = [164, 459, 665, 923, 1131]
    p.txt(160,207,"测试来源",24,TEXT,"bold","middle")
    for center, text in ((559,"零件分组全对"), (1028,"房间总体判对")):
        p.txt(center,157,text,28,INK,"bold","middle")
    for i, text in enumerate(("AI","规则","AI","规则")):
        p.txt(centers[i+1],212,text,23,TEAL if i%2==0 else TEXT,"bold","middle")
    for row, (cohort, name) in enumerate(COHORTS):
        y = 275 + 95*row
        if row == 0:
            p.rect(40,y-9,1200,77,FIELD)
        p.txt(67,y+12,name,27,INK,"bold")
        j = 1
        for field in ("groupCorrect","overallCorrect"):
            for method, _ in METHODS:
                stat = data["metrics"][cohort][method]
                color = TEAL if method=="ai" else TEXT
                p.txt(centers[j],y+4,ratio(stat[field],stat["cases"]),36,color,"bold","middle")
                j += 1
        p.line((47,y+75),(1232,y+75),RULE,1)
    progress=ramp(age,0,2.6)
    for left, right in ((346,768),(802,1231)):
        p.line((left,250),(left+(right-left)*progress,250),TEAL,3)
    p.txt(54,579,"分母是该来源的房间数，每个房间计一次。",21,TEXT)


def chair_shots(data, start):
    split, office = data["examples"]
    rule_count, ai_count = [split["runs"][m]["count"] for m in ("rule","ai")]
    stat = data["metrics"]["all"]["ai"]
    full_score = stat["groupCorrect"] == stat["overallCorrect"] == stat["cases"]
    caption = (f"这 {stat['cases']} 个房间里，AI 的分组和总体判断全部正确。"
               if full_score else
               f"这 {stat['cases']} 个房间里，AI 分组答对 {stat['groupCorrect']} 例，总体答对 {stat['overallCorrect']} 例。")
    return (Shot(start+8, SPLIT_SEAT,
                 f"规则把半座板数成 {rule_count} 把椅子。AI 按椅架配对，还原出 {ai_count} 把。", scope(split)),
            Shot(start+16, OFFICE, "规则只量到座面，AI 还认出了更靠门的扶手。两种方法都判定门距不足。", scope(office)),
            Shot(start+24, SCORE, caption, "新椅盲测   /   封存预测后对照参考答案"))


def draw_shot(index, p, data, age):
    if index == 2:
        summary(p, data, age)
        return
    case = data["examples"][index]
    case_drawing(p, case, data, ("rule","ai"), age)
    verdicts(p, case, index==1)


def required_labels(data, edit):
    from collections import Counter

    labels = {}
    for i, (case, shot) in enumerate(zip(data["examples"],edit[:2],strict=True)):
        expected = [case["truth"]["title"]]
        for run in (case["runs"]["rule"],case["runs"]["ai"],case["truth"]):
            expected.extend((f"{run['minimumM']:.3f} m" if i else f"{run['count']} 把", run["overall"]))
        labels[shot.question] = expected
    values = Counter()
    for cohort, label in COHORTS:
        values[label] += 1
        for method, _ in METHODS:
            stat = data["metrics"][cohort][method]
            for field in ("groupCorrect","overallCorrect"):
                values[ratio(stat[field],stat["cases"])] += 1
    labels[edit[2].question] = list(values.elements())
    return labels
