"""Render the locked new-chair comparison as a self-contained, offline exhibit."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))

def write_report():
    score=read("scores.json")
    packet=read("blind_input.json")
    stats=score["metrics"]
    table=[]
    for cohort,label in [("all","全部新场景"),("designed","新构造"),("external","外部模型盒化")]:
        for method,name in [("ai","AI"),("rule","冻结座板规则")]:
            m=stats[cohort][method]
            table.append(f"<tr><td>{label}</td><td>{name}</td><td>{m['groupCorrect']} / {m['cases']}</td>"
                         f"<td>{m['checkCorrect']} / {m['checkTotal']}</td><td>{m['overallCorrect']} / {m['cases']}</td>"
                         f"<td>{m['falsePass']}</td></tr>")
    data=json.dumps({"rows":score["cases"],"cases":packet["cases"]},ensure_ascii=False,
                    separators=(",",":")).replace("<","\\u003c")
    html=PAGE.replace("__TABLE__","".join(table)).replace("__DATA__",data)
    (HERE.parents[2]/"新椅盲测.html").write_text(html,encoding="utf-8")

PAGE=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>新椅盲测 · 第04题</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f3ec;color:#19353d;font:16px/1.55 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:32px 4vw 55px}a{color:#02685f}h1{font-size:clamp(28px,4vw,46px);margin:14px 0 3px}h2{font-size:23px;margin:23px 0 7px}p{margin:5px 0 13px}.summary{background:#fffdf5;border-top:3px solid #147469;padding:8px 15px 15px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:5px 9px;text-align:left;border-bottom:1px solid #d7ded5}th{color:#42615b}.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}select{border:1px solid #73958d;background:#fff;padding:6px;border-radius:4px;color:inherit;font:inherit;max-width:100%}.views{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.view{background:#fffdf7;padding:12px;border-top:3px solid #758c85}.view h3{margin:0}svg{display:block;width:100%;height:auto;background:#eef1eb;margin:8px 0}.ok{color:#006b52}.bad{color:#a13c22}.legend{color:#536660;font-size:14px}.detail{font-size:14px;overflow-wrap:anywhere}.figuretag{font-size:14px}.fine{font-size:14px;color:#46605c}@media(max-width:790px){.views{grid-template-columns:1fr}.view svg{height:185px}main{padding:16px}} </style>
<main><a href="家具摆放检查.html">返回正式房间</a><h1>座板规则冻结后，再看一批椅子</h1>
<p>规则与 AI 接收同一套匿名盒体，先各自提交家具分组，再用同一几何程序执行四项检查。房间恰好判对时，仍可能漏掉椅子的一部分。</p>
<section class="summary"><h2>两种方法各答对了多少？</h2><div class="scroll"><table><thead><tr><th>样本</th><th>方法</th><th>完整分组</th><th>四项检查</th><th>房间结论</th><th>违规误放行</th></tr></thead><tbody>__TABLE__</tbody></table></div></section>
<h2>逐例查看</h2><div class="bar"><label>完整分组 <select id="filter"><option value="*">全部</option><option value="a">仅 AI 正确</option><option value="r">仅规则正确</option><option value="b">双方正确</option><option value="x">双方有误</option></select></label><label>场景 <select id="case"></select></label></div>
<h2 id="heading"></h2><p class="legend" id="hint"></p><div class="views" id="views"></div>
<p class="fine">绿色、蓝色等分别表示不同家具，橙色表示用途或归属待定，灰色表示排除。图示为双方实际收到的盒体，可将鼠标移到几何上查看节点编号。外部素材源自 Kenney Furniture Kit，曲面和斜撑按随包说明近似；计分以这些输入为准。</p>
<a href="代码/策略实验/新椅盲测/说明.md">查看样本来源、冻结记录和复算步骤</a></main>
<script type="application/json" id="data">__DATA__</script><script>
const {rows,cases}=JSON.parse(document.getElementById("data").textContent), el=id=>document.getElementById(id);
const names={count:"家具数量",footprint:"占地边界",doorClearance:"门洞净距",wallPenetration:"穿墙情况"};
function add(root,tag,text,cls){const n=document.createElement(tag);if(cls)n.className=cls;n.textContent=text;root.appendChild(n);return n}
function kind(r){return r.groupMatch.ai?(r.groupMatch.rule?"b":"a"):(r.groupMatch.rule?"r":"x")}
function iso(n){const [x,y,z]=n;return [(x-y)*.87,(x+y)*.44-z]}
function svgNode(s,tag,attrs){const n=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);s.appendChild(n);return n}
function geom(root,c,r){const groups=new Map();r.groups.forEach((g,i)=>g.forEach(n=>groups.set(n,i)));const pending=new Set(r.uncertain);
const palette=["#258a78","#527fa1","#938b44","#8f75a4","#9f6743"];
const svg=svgNode(root,"svg",{viewBox:"0 0 300 192","aria-label":"候选几何三维示意"}), faces=[];
for(const n of c.nodes){const color=groups.has(n.id)?palette[groups.get(n.id)%palette.length]:pending.has(n.id)?"#d78d47":"#b2b9b5";
 for(const [a,b] of n.boxes){const v=Array.from({length:8},(_,i)=>[i&1?b[0]:a[0],i&2?b[1]:a[1],i&4?b[2]:a[2]]);for(const [idx,shade] of [[[1,3,7,5],.88],[[2,3,7,6],.68],[[4,5,7,6],1]]){const pts=idx.map(i=>v[i]);const z=pts.reduce((a,p)=>a+p[0]+p[1]+.88*p[2],0)/4;
 const rgb=color.match(/\w\w/g).map(ch=>Math.round(parseInt(ch,16)*shade));faces.push({p:pts.map(iso),z,color:"rgb("+rgb.join(",")+")",id:n.id})}}}
if(!faces.length)return;const pts=faces.flatMap(f=>f.p), xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]),l=Math.min(...xs),u=Math.max(...xs),t=Math.min(...ys),v=Math.max(...ys);
const scale=Math.min(278/Math.max(u-l,.01),172/Math.max(v-t,.01));
for(const f of faces.sort((a,b)=>a.z-b.z)){const q=svgNode(svg,"polygon",{points:f.p.map(p=>[(p[0]-(l+u)/2)*scale+150,(p[1]-(t+v)/2)*scale+96].join(",")).join(" "),fill:f.color,stroke:f.color,"stroke-width":".42"});svgNode(q,"title",{}).textContent=f.id}}
function selected(){const r=rows.find(r=>r.id===el("case").value), views=el("views");views.replaceChildren();
if(!r){el("heading").textContent="本批没有符合筛选条件的场景";el("hint").textContent="";return}
const geomCase=cases.find(c=>c.id===r.id);
el("heading").textContent=r.id+" · "+r.truth.title;el("hint").textContent=(r.truth.cohort==="external"?"外部公开模型的盒体代理":"本次新构造")+" · 本例门距要求 "+geomCase.doorThresholdM+" m · "+(r.truth.cohort==="external"?"参考分组来自原始资产身份":"参考分组来自封存的设计记录");
for(const [name,o,match] of [["封存参考",r.truth,true],["冻结座板规则",r.runs.rule,r.groupMatch.rule],["独立 AI",r.runs.ai,r.groupMatch.ai]]){const card=add(views,"section","","view");add(card,"h3",name);geom(card,cases.find(c=>c.id===r.id),o);if(name!=="封存参考")add(card,"b",match?"完整分组正确":"完整分组有误",match?"ok":"bad");
 add(card,"p","房间"+o.overall+" · 确认 "+o.count+" 件 · 最近门距 "+(o.minimumM==null?"未知":o.minimumM.toFixed(3)+" m"),"figuretag");
 const table=add(card,"table","");for(const [k,label] of Object.entries(names)){const row=add(table,"tr","");add(row,"td",label);add(row,"td",o.statuses[k],o.statuses[k]===r.truth.statuses[k]?"":"bad")}
 if(o.reason)add(card,"p",o.reason,"detail");const more=add(card,"details","");add(more,"summary","节点清单");add(more,"p","分组："+(o.groups.map(g=>g.join("、")).join(" / ")||"无")+"。待定："+(o.uncertain.join("、")||"无"),"detail")}}
function filter(){const pick=el("case");pick.replaceChildren();for(const r of rows.filter(r=>el("filter").value==="*"||kind(r)===el("filter").value)){const op=add(pick,"option",r.id+" · "+r.truth.title);op.value=r.id}selected()}
el("filter").onchange=filter;el("case").onchange=()=>{history.replaceState(null,"","#"+el("case").value);selected()};filter();
const first=rows.find(r=>r.id===location.hash.slice(1)) || rows.find(r=>r.groupMatch.ai&&!r.groupMatch.rule&&r.runs.rule.count>r.truth.count&&r.truth.count>=2);
if(first){el("case").value=first.id;selected()}
</script></html>'''

if __name__=="__main__":
    write_report()
