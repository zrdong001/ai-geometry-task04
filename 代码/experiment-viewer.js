/* Offline replay of a frozen furniture-assembly comparison. */
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const study = JSON.parse($("inspection").textContent).experiment;
  const methods = ["node", "connected", "ai"];
  const short = {node:"逐节点", connected:"接触连通", ai:"AI 装配"};
  const methodText = {
    node:"逐个节点用落地、高度与比例条件识别家具，再将入选节点送入共同内核。",
    connected:"先按 1 mm 的轴向间隙容差合并接触连通节点，再使用与逐节点方法相同的识别条件和检查内核。",
    ai:"读取匿名节点的几何与清单条件，先锁定家具分组和待确认项，再交给内核。"
  };
  const dimensions = [
    ["count","家具数量"],["footprint","完整占地"],["doorClearance","门洞净距"],["wallPenetration","穿墙检查"]
  ];
  const pick=$("exp-case"), filter=$("exp-node");
  const possible=new Map(study.cases.map(c=>[c.id,c]));
  let current=study.cases[0], step=0, view="front", active=false;
  const reduced=matchMedia("(prefers-reduced-motion: reduce)");
  function progress(){
    document.querySelectorAll(".flow-progress li").forEach((item,index)=>{
      if(index===step)item.setAttribute("aria-current","step");else item.removeAttribute("aria-current");
    });
  }

  function el(parent, tag, text, klass) {
    const node=document.createElement(tag);
    if(text!=null)node.textContent=text;
    if(klass)node.className=klass;
    parent.append(node);
    return node;
  }
  const string=value=>Array.isArray(value)?value.join("；"):String(value??"");
  const decimal=(value,n=3)=>Number.isFinite(value)?value.toFixed(n)+" m":"信息不足";
  const groupsOf=p=>Array.isArray(p?.groups)?p.groups:[];
  const pending=p=>Array.isArray(p?.uncertain)?p.uncertain:[];
  const groupSummary=p=>groupsOf(p).map(g=>"["+g.join("、")+"]").join("　")||"无确认家具组";
  const flag=status=>status==="通过"?"pass":status==="不通过"?"fail":"unknown";
  function option(select,value,text){const o=el(select,"option",text);o.value=value;}
  for(const c of study.cases)option(pick,c.id,c.id);
  const typical=study.cases.find(c=>c.truth.overall==="不通过"&&c.runs.connected.overall==="通过")
            ||study.cases.find(c=>c.nodes.length>1)||study.cases[0];
  pick.value=typical.id;

  function inputRow(term, value){
    el($("exp-input-data"),"dt",term);
    el($("exp-input-data"),"dd",value);
  }
  function resetCase() {
    current=possible.get(pick.value);
    if(!current)return;
    step=0;progress();view="front";filter.replaceChildren();option(filter,"*","全部节点");
    for(const node of current.nodes)option(filter,node.id,node.id);
    const room=current.room;
    $("exp-input-data").replaceChildren();
    inputRow("房间净尺寸",[room.width,room.depth,room.height].map(v=>Number(v.toFixed(3))).join(" × ")+" m");
    inputRow("门洞净距阈值","≥ "+decimal(current.doorThresholdM));
    inputRow("左墙门洞 Y 范围",room.leftOpenings?.length?room.leftOpenings.map(pair=>pair.map(n=>Number(n.toFixed(3))).join("–")+" m").join("，"):"无门洞");
    inputRow("匿名候选节点",current.nodes.length+" 个");
    inputRow("候选清单",current.inventory.candidateListComplete?"完整":"未确认完整");
    $("exp-plan-groups").replaceChildren();$("exp-plan-reason").textContent="";
    $("exp-result-table").replaceChildren();$("exp-parts-list").replaceChildren();$("exp-score-table").replaceChildren();
    $("exp-case-title").textContent="";$("exp-outcome").textContent="";
    $("exp-parts").open=false;$("exp-protocol").open=false;
    $("exp-plan").hidden=true;$("exp-score").hidden=true;$("exp-comparison").hidden=true;
    $("exp-color-controls").hidden=true;$("exp-method").value="ai";$("exp-case-sensitivity").hidden=true;
    $("exp-ai").disabled=false;$("exp-reveal").disabled=true;
    $("exp-phase").textContent="先根据节点形状、位置和清单完整性，判断哪些零件属于同一件家具。";
    draw();
  }
  pick.addEventListener("change",resetCase);
  filter.addEventListener("change",draw);
  $("exp-method").addEventListener("change",draw);
  for(const key of ["top","front"]){
    $("exp-"+key).addEventListener("click",()=>{view=key;draw();});
  }
  function viewPlan(){
    if(step!==0)return;
    step=1;progress();
    const plan=current.runs.ai;
    $("exp-plan-groups").replaceChildren();
    const groups=groupsOf(plan);
    if(!groups.length)el($("exp-plan-groups"),"span","无确认家具组");
    groups.forEach((parts,i)=>el($("exp-plan-groups"),"span","家具 "+(i+1)+"　"+parts.join(" + ")));
    if(pending(plan).length)el($("exp-plan-groups"),"span","待确认　"+pending(plan).join("、"));
    const used=new Set([...groups.flat(),...pending(plan)]);
    const excluded=current.nodes.map(x=>x.id).filter(id=>!used.has(id));
    if(excluded.length)el($("exp-plan-groups"),"span","已排除　"+excluded.join("、"));
    $("exp-plan-reason").textContent=string(plan.reason);
    $("exp-plan").hidden=false;$("exp-ai").disabled=true;$("exp-reveal").disabled=false;
    $("exp-phase").textContent="已显示这次实验预先锁定的分组和理由。现在可以揭晓共同内核的检查结果。";
    draw();
  }
  $("exp-ai").addEventListener("click",viewPlan);

  function table(holder, headers){
    holder.replaceChildren();
    const t=el(holder,"table",null,"exp-tables"),row=el(el(t,"thead"),"tr");
    headers.forEach(v=>el(row,"th",v).scope="col");
    return el(t,"tbody");
  }
  function addRow(body,name,values,truth,highlight,final=false){
    const tr=el(body,"tr",null,final?"total":"");el(tr,"th",name).scope="row";
    values.forEach((v,i)=>{
      const td=el(tr,"td",string(v));
      if(highlight){td.className=i>0&&v!==truth?"mismatch":flag(v);}
    });
  }
  function reveal(){
    if(step!==1)return;
    step=2;progress();
    const gt=current.truth, rows=[gt,...methods.map(m=>current.runs[m])];
    $("exp-case-title").textContent=current.id+" · "+current.title;
    const diffs=methods.filter(m=>current.runs[m].overall!==gt.overall);
    $("exp-outcome").textContent=diffs.length?
      "总体真值为「"+gt.overall+"」。"+diffs.map(m=>short[m]+"给出「"+current.runs[m].overall+"」").join("，")+"。":
      "三种方法给出的总体结果均为「"+gt.overall+"」，下表保留逐项结果。";
    const body=table($("exp-result-table"),["检查项","设计真值",...methods.map(m=>short[m])]);
    addRow(body,"总体",rows.map(v=>v.overall),gt.overall,true,true);
    for(const [k,label] of dimensions)addRow(body,label,rows.map(v=>v.statuses[k]),gt.statuses[k],true);
    addRow(body,"确认家具数",rows.map(v=>v.count??groupsOf(v).length),null,false);
    addRow(body,"最短净距",rows.map(v=>Number.isFinite(v.minimumM)?decimal(v.minimumM):"—"),null,false);
    const list=$("exp-parts-list");list.replaceChildren();
    for(let i=0;i<rows.length;i++){
      const p=el(list,"p");
      el(p,"strong",(i?short[methods[i-1]]:"设计真值")+"　");
      p.append(groupSummary(rows[i]));
      if(pending(rows[i]).length)p.append("；待确认　"+pending(rows[i]).join("、"));
      if(i>0&&rows[i].reason)el(list,"p",string(rows[i].reason),"small");
    }
    $("exp-comparison").hidden=false;$("exp-reveal").disabled=true;
    $("exp-color-controls").hidden=false;
    const changed=study.sensitivity?.runs.filter(r=>r.changedCaseIds.includes(current.id));
    if(changed?.length){
      const alt=changed[0].changedRuns[current.id];
      $("exp-case-sensitivity").hidden=false;
      $("exp-case-sensitivity").textContent="解盲后复算：接触连通容差改为 "+changed.map(r=>r.gapMm+" mm").join(" 或 ")+"，本例的连通基线改判「"+alt.overall+"」。主表为预先固定的 1 mm 容差。";
    }
    $("exp-score-tab").setAttribute("aria-expanded","false");
    $("exp-phase").textContent="当前案例已揭晓。可以展开三种分组，或查看整组实验的准确项数和错误放行。";
  }
  $("exp-reveal").addEventListener("click",reveal);

  function experimentScore(){
    if(step!==2)return;
    const panel=$("exp-score");
    const opening=panel.hidden;
    panel.hidden=!opening;$("exp-score-tab").setAttribute("aria-expanded",String(opening));
    if(!opening)return;
    const body=table($("exp-score-table"),["全部 "+study.cases.length+" 例",...methods.map(m=>short[m])]);
    for (const [title,key,den] of [
      ["分组正确","groupCorrect","cases"],["四项答对","checkCorrect","checkTotal"],["总体答对","overallCorrect","cases"],
      ["违规误放行","falsePass"],["合规误拒","falseReject"],["信息不足报通过","unknownAsPass"],["输出信息不足","unknownOverall"],["其中多余拒判","unnecessaryAbstain"]
    ]){
      addRow(body,title,methods.map(m=>{const a=study.metrics[m];return den?a[key]+" / "+a[den]:a[key]+" 例";}),null,false);
    }
    const a=study.metrics.ai,c=study.metrics.connected,n=study.metrics.node;
    $("exp-lessons").replaceChildren();
    const claim="三种方法共用地板、门洞、墙体网格和净距阈值。逐节点、接触连通、AI 分组分别正确复原 "+n.groupCorrect+"、"+c.groupCorrect+"、"+a.groupCorrect+" 个案例的装配关系。";
    el($("exp-lessons"),"p",claim);
    if(study.sensitivity?.runs?.length){
      const alt=study.sensitivity.runs.find(r=>r.gapMm===5);
      if(alt){
        const missed=study.cases.filter(c=>(alt.changedRuns[c.id]??c.runs.connected).overall!==c.truth.overall).map(c=>c.id);
        const note="解盲后将连通容差调至 "+alt.gapMm+" mm，连通法总体答对从 "+c.overallCorrect+" / "+c.cases+" 变为 "+alt.metrics.overallCorrect+" / "+alt.metrics.cases+"，违规误放行从 "+c.falsePass+" 次变为 "+alt.metrics.falsePass+" 次。"+(missed.length?"仍与真值不同的案例为 "+missed.join("、")+"。":"");
        el($("exp-lessons"),"p",note).id="exp-sensitivity";
      }
    }
    if(study.semanticControl){
      const m=study.semanticControl.metrics;
      el($("exp-lessons"),"p","再把公开约定中「无细部实心块应保留未知」写进 5 mm 规则，传统方法总体答对 "+m.overallCorrect+"/"+m.cases+"。S07 是执行已给定的拒判政策。这个解盲后对照仍误拒了 S04 的摆放。").id="exp-semantic-control";
    }
    const seat=study.seatControl.metrics;
    el($("exp-lessons"),"p","看到这批题型后，按座板投影归组的固定规则也判对 "+seat.overallCorrect+"/"+seat.cases+" 个房间、"+seat.checkCorrect+"/"+seat.checkTotal+" 项，与 AI 同分。这批数据能说明漏掉家具会改变结论，还不能说明 AI 胜过专门规则。").id="exp-seat-control";
    const others=study.cases.filter(c=>c.id!==current.id);
    const ex=others.find(c=>c.truth.overall==="不通过"&&c.runs.connected.overall==="通过")
      ||others.find(c=>c.truth.overall==="不通过"&&methods.some(m=>c.runs[m].overall==="通过"))
      ||others.find(c=>methods.some(m=>c.runs[m].overall!==c.truth.overall))
      ||others.find(c=>methods.some(m=>dimensions.some(([k])=>c.runs[m].statuses[k]!==c.truth.statuses[k])));
    $("exp-example").hidden=!ex;
    if(ex){$("exp-example-label").textContent=ex.id+" · "+ex.title;$("exp-example").onclick=()=>{
      pick.value=ex.id;resetCase();pick.scrollIntoView({block:"nearest"});pick.focus();
    };}else $("exp-example-label").textContent="本组逐项结果一致。";
    const meth=$("exp-methods");meth.replaceChildren();for(const m of methods){const col=el(meth,"div");el(col,"b",study.methodNames?.[m]||short[m]);el(col,"p",methodText[m]);}
    $("exp-limits").textContent="错误放行统计真值不通过而方法给出通过的案例；输出信息不足也包括证据确实不完整的合理保留。分组和判定准确项数只反映这批匿名输入。网页离线回放本次封存预测。";
    $("exp-digests").textContent=["输入 "+study.inputSha256,"装配计划 "+study.planSha256,"真值 "+study.truthSha256,"协议 "+study.protocolSha256].join("　／　");
    panel.scrollIntoView({block:"nearest"});
  }
  $("exp-score-tab").addEventListener("click",experimentScore);

  const ns="http://www.w3.org/2000/svg";
  function mark(root,tag,attrs,text){
    const child=document.createElementNS(ns,tag);
    for(const [k,v] of Object.entries(attrs))child.setAttribute(k,v);
    if(text!=null)child.textContent=text;
    root.append(child);return child;
  }
  const groupsPaint=["#e8a456","#68c4d4","#ac93db","#abc47d","#db8795"];
  const groupKey=members=>JSON.stringify([...members].sort());
  function nodeColors(plan) {
    const palette=new Map();
    function register(groups) {
      for(const key of [...new Set(groups.map(groupKey))].sort()) {
        if(palette.has(key))continue;
        const index=palette.size;
        palette.set(key,groupsPaint[index]??("hsl("+((index*137.5)%360)+" 56% 70%)"));
      }
    }
    // The already-disclosed AI groups retain their colors. Only after reveal
    // do we allocate colors for additional groupings. No outcome labels or
    // reference answers influence the colors of the three methods.
    register(groupsOf(current.runs.ai));
    if(step>=2){
      register([...groupsOf(current.runs.node),...groupsOf(current.runs.connected)]);
      if(plan===current.truth)register(groupsOf(current.truth));
    }
    const byNode=new Map();
    for(const group of groupsOf(plan))for(const id of group)byNode.set(id,palette.get(groupKey(group)));
    return byNode;
  }
  function draw(){
    const fig=$("exp-diagram");
    if(!active||!current||fig.clientWidth<10)return;
    $("exp-top").setAttribute("aria-pressed",String(view==="top"));
    $("exp-front").setAttribute("aria-pressed",String(view==="front"));
    const w=fig.clientWidth,h=fig.clientHeight,vAxis=view==="top"?1:2;
    const nodes=current.nodes;
    const boxes=nodes.flatMap(n=>n.boxes.map((b,i)=>({id:n.id,key:n.id+"."+i,lo:b[0],hi:b[1]})));
    const identity=current.id+"/"+view, previous=new Map();
    if(fig.dataset.projection===identity&&!reduced.matches){
      for(const rect of fig.querySelectorAll("[data-box]")){
        const style=getComputedStyle(rect);
        previous.set(rect.dataset.box,{fill:style.fill,stroke:style.stroke,fillOpacity:style.fillOpacity});
      }
    }
    fig.dataset.projection=identity;
    fig.replaceChildren();fig.setAttribute("viewBox","0 0 "+w+" "+h);
    mark(fig,"title",{},current.id+" 匿名几何的"+(view==="top"?"俯视":"正视")+"投影，单位米");
    if(!boxes.length){mark(fig,"text",{x:w/2,y:h/2,"text-anchor":"middle",fill:"#c0d3e2","font-size":14},"输入中没有候选节点");$("exp-geom-readout").textContent="";return;}
    let x0=Math.min(...boxes.map(b=>b.lo[0])),x1=Math.max(...boxes.map(b=>b.hi[0]));
    let y0=Math.min(...boxes.map(b=>b.lo[vAxis])),y1=Math.max(...boxes.map(b=>b.hi[vAxis]));
    if(view==="front")y0=Math.min(0,y0);
    const extra=Math.max(.10,.10*Math.max(x1-x0,y1-y0));x0-=extra;x1+=extra;y0-=extra;y1+=extra;
    const s=Math.min((w-34)/(x1-x0),(h-53)/(y1-y0)),xmid=(x0+x1)/2,ymid=(y0+y1)/2;
    const X=x=>w/2+(x-xmid)*s,Y=y=>(h-21)/2-(y-ymid)*s;
    const rect=(p,lo,hi,attrs)=>mark(p,"rect",{x:X(lo[0]),y:Y(hi[vAxis]),width:Math.max(.4,(hi[0]-lo[0])*s),height:Math.max(.4,(hi[vAxis]-lo[vAxis])*s),...attrs});
    const defs=mark(fig,"defs",{}), clip=mark(defs,"clipPath",{id:"exp-clip"});
    mark(clip,"rect",{x:2,y:1,width:w-4,height:h-25});
    const g=mark(fig,"g",{"clip-path":"url(#exp-clip)"});
    if(view==="top"){
      rect(g,[0,0,0],[current.room.width,current.room.depth,0],{fill:"#1a2d4b",stroke:"#a5c7e1","stroke-width":1.3});
    }else{
      mark(g,"line",{x1:2,x2:w-2,y1:Y(0),y2:Y(0),stroke:"#a4c0d5","stroke-dasharray":"5 3"});
    }
    const stride=s>85?.25:s>40?.5:1;
    for(let x=Math.ceil(x0/stride)*stride;x<=x1;x+=stride)mark(g,"line",{x1:X(x),x2:X(x),y1:0,y2:h-25,stroke:"#415875","stroke-width":.65});
    for(let y=Math.ceil(y0/stride)*stride;y<=y1;y+=stride)mark(g,"line",{x1:0,x2:w,y1:Y(y),y2:Y(y),stroke:"#415875","stroke-width":.65});
    const activeKey=step<2?"ai":$("exp-method").value,shownPlan=activeKey==="truth"?current.truth:current.runs[activeKey];
    const pendingIds=new Set(pending(shownPlan));
    const byNode=step?nodeColors(shownPlan):new Map();
    // Draw higher boxes last in plan view, closest boxes last in elevation.
    const depth=view==="top"?2:1;
    boxes.sort((a,b)=>view==="top"?a.lo[depth]-b.lo[depth]:b.lo[depth]-a.lo[depth]);
    const sel=filter.value;
    $("exp-geom-readout").textContent=sel==="*"?(step?"同一组节点沿用相同颜色。灰色虚线为排除的节点，金色虚线为待确认节点。":"点击几何块或用上方列表选取节点。"):"";
    for(const b of boxes){
      const muted=sel!=="*"&&b.id!==sel;
      const ungrouped=step&&!byNode.has(b.id), uncertain=ungrouped&&pendingIds.has(b.id);
      const fill=step&&byNode.has(b.id)?byNode.get(b.id)
                :uncertain?"#e8b35f":step?"#738497":"#8aaac9";
      const stroke=muted?"#8195af":sel===b.id?"#f4fcff":ungrouped?"#a9b6c6":step?fill:"#c5d9ed";
      const rectNode=rect(g,b.lo,b.hi,{fill,"fill-opacity":muted?.17:ungrouped?.32:.72,stroke,
          "stroke-width":muted?.7:sel===b.id?2:1.3,"stroke-dasharray":ungrouped?"4 2":"","pointer-events":"all","data-box":b.key});
      const prev=previous.get(b.key);
      if(prev){
        const computed=getComputedStyle(rectNode);
        const next={fill:computed.fill,stroke:computed.stroke,fillOpacity:computed.fillOpacity};
        if(prev.fill!==next.fill||prev.stroke!==next.stroke||prev.fillOpacity!==next.fillOpacity){
          rectNode.animate([prev,next],{duration:310,easing:"ease-out"});
        }
      }
      mark(rectNode,"title",{},b.id+"　"+b.lo.map(v=>v.toFixed(2)).join(", ")+" 至 "+b.hi.map(v=>v.toFixed(2)).join(", ")+" m");
      rectNode.addEventListener("click",()=>{filter.value=b.id;draw();});
    }
    if(sel!=="*"){
      const chosen=boxes.filter(b=>b.id===sel);
      if(chosen.length){const x=Math.max(...chosen.map(b=>b.hi[0])),y=Math.max(...chosen.map(b=>b.hi[vAxis]));
        $("exp-geom-readout").textContent=sel+" · "+chosen.length+" 个几何盒 · "+["X","Y","Z"].map((axis,i)=>axis+" "+Math.min(...chosen.map(b=>b.lo[i])).toFixed(3)+"–"+Math.max(...chosen.map(b=>b.hi[i])).toFixed(3)).join("，")+" m";
        mark(g,"text",{x:Math.min(w-65,X(x)+4),y:Math.max(15,Y(y)-3),fill:"#e1f7fc",stroke:"#132443","stroke-width":3,"paint-order":"stroke","font-size":12},sel);}
    }
    const unit=s>130?.25:s>50?.5:1, x=13, y=h-10;
    mark(fig,"path",{d:"M"+x+","+(y-4)+"v4h"+(unit*s)+"v-4",fill:"none",stroke:"#abd0e7","stroke-width":1.4});
    mark(fig,"text",{x:x+unit*s+5,y,fill:"#bfdaeb","font-size":11},unit+" m");
    mark(fig,"text",{x:w-10,y,"text-anchor":"end",fill:"#bfdaeb","font-size":11},view==="top"?"X → 右　Y ↑ 后":"X → 右　Z ↑ 上");
  }
  function route(){
    const fragment=location.hash.slice(1).split("/");
    active=fragment[0]==="experiment";
    $("formal-tab").setAttribute("aria-pressed",String(!active));$("experiment-tab").setAttribute("aria-pressed",String(active));
    $("formal-work").hidden=active;$("formal-outcome").hidden=active;$("experiment-work").hidden=!active;
    $("page-title").textContent=active?"家具装配方法对照":"家具摆放检查";
    $("page-sub").textContent=active?study.cases.length+" 个合成诊断场景 · 匿名节点分组 · 统一内核评分":"模型 C · 原始房间与椅子";
    if(active){
      if(possible.has(fragment[1]))pick.value=fragment[1];
      resetCase();requestAnimationFrame(draw);
    }
  }
  $("formal-tab").onclick=()=>{if(location.hash==="#formal")route();else location.hash="formal";};
  $("experiment-tab").onclick=()=>{if(!active)location.hash="experiment";};
  new ResizeObserver(draw).observe($("exp-diagram"));
  window.addEventListener("hashchange",route);
  route();
})();
