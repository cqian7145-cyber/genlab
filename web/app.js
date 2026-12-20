"use strict";
const S = {
  page:"lab",c:defaults("flow"),runs:[],run:null,result:null,system:null,
  menu:false,modal:"",task:"",field:true,trails:true,target:false,
  t:.87,playing:false,speed:1,expanded:false,compare:[],pair:[],quiz:"flow",
  answer:null,layer:"transformer",head:0,token:2,text:"The robot picks up the red cube",
  algorithm:"grpo",rewards:[1,0,.5,1],ratios:[1.1,.9,1.3,.85],value:.5,
  mode:"text",sampleA:true,reverse:false,noise:.4
};
let live, fallback, cache, renderKey=0, toastTimer, runningFrame;
const labTitles={home:"工作台",lab:"生成机制",arch:"网络架构",train:"训练与优化",studio:"生成中心",tutor:"学习导师",history:"实验记录"};
const base="/api/runs/";
function notify(msg){
  S.notice=msg;render();
  clearTimeout(toastTimer);toastTimer=setTimeout(()=>{S.notice="";render()},4800);
}
async function api(url, data){
  const r=await fetch(url,data==null?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
  const v=await r.json();
  if(!r.ok)throw Error(typeof v.detail==="string"?v.detail:(v.detail?.[0]?.msg||"请求失败"));
  return v;
}
function stopWatch(){
  if(live){live.onclose=null;live.close();live=null;}
  clearTimeout(fallback);
}
function refresh(){
  if(localFile)return;
  Promise.all([api("/api/system"),api("/api/runs")]).then(([system,runs])=>{
    S.system=system;S.runs=runs;render();
  }).catch(()=>{S.system=null;render()});
}
function observe(id){
  stopWatch();
  const current=()=>S.run?.id===id;
  const poll=async()=>{
    if(!current())return;
    try{
      const row=await api(base+id);
      if(!current())return;
      S.run=row;S.result=row.result;
      if(!active(row)){S.t=1;refresh();render();return;}
      render();
    }catch(e){S.system=null}
    if(current())fallback=setTimeout(poll,1300);
  };
  const ws=live=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/ws/"+id);
  ws.onmessage=e=>{
    if(!current())return;
    const r=JSON.parse(e.data);
    S.run=r;S.system=r.system;
    if(!active(r)){stopWatch();poll()}else render();
  };
  ws.onclose=()=>{if(current())poll()};
}
function clearResult(){
  if(!localFile&&S.run)history.replaceState(null,"","#lab/"+S.c.kind);
  stopWatch();S.run=null;S.result=null;S.playing=false;S.reverse=false;S.t=.87;
  S.compareSample=null;S.sampleOptions=null;
}
function changePage(page){
  S.page=page;S.menu=false;S.modal="";S.playing=false;S.expanded=false;render();
  if(["home","history","studio","train"].includes(page))refresh();
  if(!localFile)history.replaceState(null,"",page==="lab"&&S.run?"#run/"+S.run.id:"#"+(page==="lab"?"lab/"+S.c.kind:page));
  window.scrollTo(0,0);
}
function choose(kind){
  clearResult();S.c=defaults(kind);S.quiz=kind;S.answer=null;S.upload=null;
  changePage("lab");
}
function configure(key,value,redraw=true){
  S.c[key]=value;
  if(key==="dataset"){
    S.c.drawing=[];S.c.batch=imageNames.includes(value)?32:S.c.kind==='flow'?256:128;
    S.c.updates=imageNames.includes(value)?3000:defaults(S.c.kind).updates;
  }
  if(["dataset","schedule","mode","base"].includes(key))clearResult();
  if(redraw)render();
}
function num(key,title,min,max,step=1){
  return label(title,h("input",{type:"number",min,max,step,key:key+S.c.kind+S.c.dataset+String(S.run?.id||""),
    defaultValue:S.c[key],onBlur:e=>{
      const value=Math.max(min,Math.min(max,Number(e.target.value)||min));
      e.target.value=step===1?Math.round(value):value;
      configure(key,Number(e.target.value),key==="seed"&&!S.result);
    },onInput:e=>{if(e.target.validity.valid&&e.target.value!=="")S.c[key]=Number(e.target.value)}}));
}
function requireServer(){
  if(S.system)return true;
  S.modal="connect";render();return false;
}
async function submit(){
  if(!requireServer()||S.task)return;
  if(S.c.dataset==="draw"&&S.c.drawing.length<8)return notify("请先在画布中拖动画笔，绘制至少 8 个点。");
  S.task="提交中";render();
  try{
    const row=await api("/api/runs",S.c);
    clearResult();S.run=row;history.replaceState(null,"","#run/"+row.id);observe(row.id);refresh();
  }catch(e){notify(e.message)}finally{S.task="";render()}
}
async function openRun(id){
  try{
    const r=await api(base+id);
    clearResult();S.run=r;S.c=structuredClone(r.config);S.result=r.result;S.t=1;S.quiz=S.c.kind;S.answer=null;
    if(active(r))observe(id);
    changePage("lab");
  }catch(e){notify(e.message)}
}
async function action(verb){
  try{
    const row=await api(base+S.run.id+"/"+verb,{});
    if(verb==="retry")return openRun(row.id);
    S.run=row;render();refresh();
  }catch(e){notify(e.message)}
}
async function resample(compare=false){
  if(!S.run?.checkpoint||S.task)return;
  const id=S.run.id, cfg=S.c;
  const options=Object.fromEntries(["steps","seed","solver","a","b","prompt","length","temperature","topP","topK"].map(k=>[k,cfg[k]]));
  S.task="采样中";render();
  try{
    const r=await api(base+id+"/sample",options);
    if(S.run?.id!==id)return;
    if(compare){
      const b=await api(base+id+"/sample",{...options,solver:options.solver==="heun"?"euler":"heun"});
      if(S.run?.id===id)S.compareSample=b;
    }else S.compareSample=null;
    if(S.run?.id===id){S.result=r;S.sampleOptions=options;S.t=1;S.playing=false;}
  }catch(e){notify(e.message)}finally{S.task="";render()}
}
function brand(){
  return div("brand",h("svg",{viewBox:"0 0 40 40",width:36,height:36,fill:"none"},
    [0,1,2].map(i=>h("path",{key:i,transform:"translate(0 "+(i*6)+")",d:"M3 14 18 5Q20 3.8 22 5L37 14 22 23Q20 24.2 18 23Z",fill:["#a99bff","#7d6bf6","#5341dc"][2-i],stroke:"#fff",strokeWidth:1.3}))),
    "GenLab");
}
function sidebar(){
  const nav=(id,icon)=>btn(labTitles[id],()=>changePage(id),"nav "+(S.page===id?"current":""),icon);
  return h("aside",{className:S.menu?"visible":""},brand(),div("sideScroll",
    nav("home","home"),div("groupname","实验室"),
    btn(["生成机制",ico("down",14)],()=>{S.fold=S.page==="lab"?!S.fold:false;changePage("lab")},"nav "+(S.page==="lab"?"current":""),"flask"),
    !S.fold&&div("sub",["ar","vae","gan","ddpm","realnvp","flow"].map(k=>btn(lessons[k][0],()=>choose(k),
      S.page==="lab"&&S.c.kind===k?"picked":"",null,{key:k}))),
    nav("arch","nodes"),nav("train","tune"),nav("studio","star"),
    div("groupname","学习与管理"),nav("history","history"),nav("tutor","book")),
    div("resource",div("row",ico("cpu"),h("strong",{},S.system?.gpu?"GPU 已连接":S.system?"本地 CPU":"离线探索")),
      span("muted",S.system?.gpu?(S.system.gpu+" · 剩余 "+S.system.free_mb+" MB"):S.system?"PyTorch "+S.system.torch:"数学演示可用"),
      btn(S.system?"查看运行环境":"连接训练服务",()=>{S.modal="connect";render()},"plain")));
}
function topbar(){
  const title=S.page==="lab"?lessons[S.c.kind][0]:labTitles[S.page];
  return h("header",{},iconBtn("menu","导航",()=>{S.menu=!S.menu;render()},"icon mobile"),
    div("crumb",ico(S.page==="lab"?"flask":"home"),S.page==="lab"?"生成机制实验室":"GenLab",ico("right",13),h("b",{},title)),
    div("row",span("status",span("light "+(S.system?"online":"")),S.system?(S.system.busy?"设备使用中":"服务已连接"):"探索模式"),
      btn("实验记录",()=>changePage("history"),"historyLink","history")));
}
function controls(){
  const c=S.c,k=c.kind, hasData=["flow","realnvp","gan","ddpm","vae"].includes(k);
  const allowed={flow:[...planeNames,...imageNames],gan:planeNames,realnvp:planeNames,ddpm:imageNames,vae:imageNames};
  return div("card control",
    head("实验参数",iconBtn("reset","恢复默认参数",()=>choose(k)),"tune"),
    div("fields",
      hasData&&label("数据分布",select(c.dataset,Object.fromEntries(allowed[k].map(n=>[n,datasets[n]])),v=>configure("dataset",v))),
      c.dataset==="draw"&&btn("清空笔迹",()=>{clearResult();c.drawing=[];render()}),
      k==="flow"&&div("input",span("","ODE 求解器"),tabs(c.solver,{euler:"Euler",heun:"Heun"},v=>configure("solver",v))),
      k==="ddpm"&&div("input",span("","噪声日程"),tabs(c.schedule,{cosine:"余弦",linear:"线性 β"},v=>configure("schedule",v))),
      ["flow","ddpm"].includes(k)&&label(k==="flow"?"采样步数":"扩散步数",div("rangebox",
        h("input",{type:"range",value:c.steps,min:2,max:k==="flow"?100:256,onChange:()=>{},onInput:e=>{
          c.steps=+e.target.value;$("stepValue").textContent=c.steps;
        },onPointerUp:render,onKeyUp:render}),h("output",{id:"stepValue"},c.steps))),
      k==="vae"&&num("beta","KL 权重 β",0,10,.1),
      k==="ar"&&textControls(),
      div("divider"),div("two",num("updates","训练步数",1,100000),k!=="mlp"?num("batch","Batch Size",1,512):null),
      div("two",num("lr",k==="gan"?"生成器学习率":"学习率",.000001,.1,.0001),num("seed","随机种子",0,2147483647)),
      k==="gan"&&num("dlr","判别器学习率",.000001,.1,.0001),
      label("计算设备",select(c.device,{auto:"自动选择",cpu:"CPU",cuda:"CUDA"},v=>configure("device",v))),
      S.run?.checkpoint&&btn("按当前设置重新采样",()=>resample(),"outline","reset",{disabled:!!S.task}),
      S.run?.checkpoint&&k==="flow"&&btn("对比 Euler 与 Heun",()=>resample(true),"outline","axes",{disabled:!!S.task}),
      S.run?.checkpoint&&para(k==="ddpm"?"扩散步数与日程属于训练配置，重新采样只更换随机种子。":"重新采样复用已保存的权重。修改训练参数后需重新训练。")
    ));
}
function toggle(label,key){
  return btn([span("tick",S[key]&&ico("check",12)),label],()=>{S[key]=!S[key];render()},"toggle "+(S[key]?"on":""),null,{"aria-pressed":S[key]});
}
function playback(n){
  return div("timeline",
    iconBtn(S.playing?"pause":"play",S.playing?"暂停播放":"播放轨迹",play,"round"),
    iconBtn("reset","回到起点",()=>{S.playing=false;S.t=S.reverse?1:0;render()}),
    h("input",{id:"timeline",type:"range",min:0,max:1000,value:Math.round(S.t*1000),"aria-label":"采样进度",onChange:()=>{},onInput:e=>{
      S.t=+e.target.value/1000;S.playing=false;drawFrame();
    },onPointerUp:render,onKeyUp:render}),
    span("mono",h("b",{id:"frameIndex"},Math.round(S.t*n))," / "+n),
    btn(S.speed+"×",()=>{S.speed=S.speed===2?.5:S.speed*2;render()},"speed"));
}
function play(){
  S.playing=!S.playing;
  if(S.playing&&((!S.reverse&&S.t>=.999)||(S.reverse&&S.t<=.001)))S.t=S.reverse?1:0;
  render();cancelAnimationFrame(runningFrame);
  let prev=performance.now();
  function tick(now){
    if(!S.playing||!$("timeline"))return;
    S.t=Math.min(1,Math.max(0,S.t+(S.reverse?-1:1)*S.speed*(now-prev)/5600));prev=now;
    drawFrame();
    if(S.t===1||S.t===0){S.playing=false;render()}else runningFrame=requestAnimationFrame(tick);
  }
  if(S.playing)runningFrame=requestAnimationFrame(tick);
}
let visual, inversePoint;
function preview(){
  const c=S.c, name=c.dataset;
  if(S.result)return S.result;
  if(c.kind==="gan"&&S.run?.preview)return {type:"points",frames:[S.run.preview],training:true};
  if(c.kind==="flow"&&planeNames.includes(name)&&(name!=="draw"||c.drawing.length>=8)){
    const key=JSON.stringify([name,c.seed,c.solver,c.steps,c.drawing]);
    if(cache?.key!==key)cache={key,data:LabMath.integrate(c)};
    return cache.data;
  }
  if(planeNames.includes(name)){
    const base=LabMath.points("gaussian",640,c.seed);
    if(c.kind==="realnvp"){
      const frames=[base],logdet=[0];
      for(let i=0;i<6;i++){
        let ld=0;
        frames.push(frames[i].map(([x,y])=>{
          const a=i%2?y:x,b=i%2?x:y,s=.24*Math.cos(a+i);
          ld+=s/base.length;
          const w=b*Math.exp(s)+.39*Math.sin(2*a+i);
          return i%2?[w,a]:[a,w];
        }));
        logdet.push(logdet.at(-1)+ld);
      }
      return {type:"points",frames,logdet,analytic:true};
    }
    return {type:"points",frames:[base],analytic:true};
  }
  return null;
}
function drawStart(e){
  if(S.c.dataset!=="draw"||S.result||active(S.run))return;
  e.target.setPointerCapture(e.pointerId);S.drawing=true;drawMore(e);
}
function drawMore(e){
  if(!S.drawing||!inversePoint||S.c.drawing.length>=1500)return;
  const r=e.target.getBoundingClientRect();
  const p=inversePoint(e.clientX-r.left,e.clientY-r.top);
  if(p.some(v=>Math.abs(v)>6))return;
  S.c.drawing.push(p);
  const ctx=e.target.getContext("2d");ctx.fillStyle="#009d89";ctx.beginPath();ctx.arc(e.clientX-r.left,e.clientY-r.top,3,0,7);ctx.fill();
}
function drawEnd(){if(S.drawing){S.drawing=false;render()}}
function drawFrame(){
  const v=visual;
  if(!v?.frames)return;
  const n=v.frames.length-1,i=Math.round(S.t*n);
  if($("timeline"))$("timeline").value=Math.round(S.t*1000);
  if($("frameIndex"))$("frameIndex").textContent=i;
  if($("tt"))$("tt").textContent=(v.times?.[i]??(i/(n||1))).toFixed(2);
  if($("ld"))$("ld").textContent=fmt(v.logdet[i]);
  if(v.type==="digits"){
    v.frames[i].forEach((d,j)=>{if($("d"+j))Plots.digit($("d"+j),d)});
    S.compareSample?.frames[i]?.forEach((d,j)=>{if($("b"+j))Plots.digit($("b"+j),d)});
    return;
  }
  if(v.type!=="points"||!$("plot"))return;
  const draw=S.c.dataset==="draw", target=S.target||S.c.kind==="gan"||draw;
  inversePoint=Plots.scatter($("plot"),v,i,{field:S.field,trails:S.trails,
    target:target?(draw?S.c.drawing:LabMath.points(S.c.dataset,480,S.c.seed)):null});
  if($("plotB")&&S.compareSample)Plots.scatter($("plotB"),S.compareSample,i,{field:S.field,trails:S.trails});
}
function pointView(v){
  const c=S.c,n=v.frames.length-1,flow=c.kind==="flow", other=S.compareSample;
  const heading=flow?"粒子演化":c.kind==="gan"?"样本分布":"可逆变换";
  const tag=v.analytic?(flow?"解析速度场":c.kind==="gan"?"初始噪声":"示例耦合层"):v.training?"训练预览":"模型采样";
  return div("card viz "+(S.expanded?"full":""),
    head(heading,div("row actions",flow&&toggle("速度场","field"),n>0&&toggle("轨迹","trails"),c.kind!=="gan"&&toggle("目标","target"),
      iconBtn(S.expanded?"close":"expand","切换放大视图",()=>{S.expanded=!S.expanded;render()}))),
    div(other?"plotRow":"",div("plotbox",
      h("canvas",{id:"plot",className:"plot "+(c.dataset==="draw"?"draw":""),"aria-label":"二维粒子分布",onPointerDown:drawStart,
        onPointerMove:drawMore,onPointerUp:drawEnd,onPointerCancel:drawEnd}),
      span("plotTag",span("light"),tag),
      n>0&&span("timestamp","t = ",h("b",{id:"tt"},S.t.toFixed(2))),
      c.dataset==="draw"&&!c.drawing.length&&span("drawText","按住并拖动，绘制训练分布"),
      other&&span("solverTag",v.solver+" · "+fmt(v.ms)+" ms")),
      other&&div("plotbox",h("canvas",{id:"plotB",className:"plot"}),span("solverTag",other.solver+" · "+fmt(other.ms)+" ms"))),
    n>0&&playback(n),div("legend",
      span("",span("dot"),v.frames[0].length+" 个粒子"),
      flow&&S.field&&span("",ico("arrow",15),"速度向量"),
      (S.target||c.kind==="gan"||c.dataset==="draw")&&span("",span("dot green"),"目标样本"),
      v.logdet&&span("","平均 log |det J| = ",h("b",{id:"ld"},"0")),
      v.inverse_error!=null&&span("","逆运算误差 "+fmt(v.inverse_error)),
      flow&&span("push",v.analytic?"解析演示 · 未训练":other?"两种解法终点 RMS 差 "+endpointRMS(v,other):v.solver+" · "+fmt(v.ms)+" ms"),
      c.kind==="realnvp"&&btn(S.reverse?"正向播放":"反向播放",()=>{S.reverse=!S.reverse;S.playing=false;S.t=S.reverse?1:0;play()},"plain")
    ));
}
function digitStrip(arr,prefix="d"){
  return div("digits",arr.map((_,i)=>h("canvas",{id:prefix+i,key:prefix+i})));
}
function endpointRMS(a,b){
  const p=a.frames.at(-1).flat(),q=b.frames.at(-1).flat();
  return fmt(Math.sqrt(p.reduce((s,x,i)=>s+(x-q[i])**2,0)/p.length));
}
function digitsView(v){
  const n=v.frames.length-1;
  return div("card",head("生成轨迹",span("muted",v.steps+" 步 · "+fmt(v.ms)+" ms")),
    div("pad",S.compareSample&&para((S.sampleOptions?.solver||"")+" · "+fmt(v.ms)+" ms"),digitStrip(v.frames[0]),
      S.compareSample&&[para((S.sampleOptions?.solver==="heun"?"euler":"heun")+" · "+fmt(S.compareSample.ms)+" ms"),
        digitStrip(S.compareSample.frames[0],"b"),para("终点灰度 RMS 差 "+endpointRMS(v,S.compareSample))]),
      playback(n),div("legend","从独立高斯噪声采样 · 每格 28 × 28 像素",
      btn("保存首张",()=>saveCanvas("d0"),"plain","save")));
}
function saveCanvas(id){
  const a=document.createElement("a");a.download="GenLab-"+id+".png";a.href=$(id).toDataURL();a.click();
}
function vaeView(v){
  return card(h("h3",{},"潜空间与重建"),para("点击散点区域依次选取 A、B，解码器将在两点间插值。"),
    h("canvas",{id:"latent",className:"plot latent",onClick:e=>{
      if(S.task)return;
      const rect=e.target.getBoundingClientRect(),p=inversePoint(e.clientX-rect.left,e.clientY-rect.top);
      S.c[S.sampleA?"a":"b"]=p;S.sampleA=!S.sampleA;resample();
    }}),
    para("A ("+S.c.a.map(fmt).join(", ")+")  →  B ("+S.c.b.map(fmt).join(", ")+")"),
    digitStrip(v.strip,"z"),btn("保存起点数字",()=>saveCanvas("z0"),"plain","save"),para("原始样本"),digitStrip(v.source,"x"),para("重建结果"),digitStrip(v.recon,"r"));
}
function runPanel(){
  const r=S.run;
  if(!r)return null;
  const rows=r.history, point=rows.at(-1);
  return div("card training",
    head("训练监控",div("row",span("badge",states[r.status]),span("mono","#"+r.id))),
    div("pad",div("row spread",h("b",{},r.progress+" / "+r.config.updates+" 步"),span("mono",fmt(r.elapsed)+" s")),
      h("progress",{max:r.config.updates,value:r.progress}),
      point&&div("metrics",Object.entries(point).filter(([k])=>k!=="step").map(([k,x])=>div("",span("muted",k),h("b",{},fmt(x))))),
      rows.length>0&&h("canvas",{id:"loss",className:"chart"}),
      point?.discriminator!=null&&div("legend",span("",span("dot"),"生成器"),span("",span("dot green"),"判别器")),
      para(r.status==="running"&&r.progress>0?"正在训练 · "+r.device:r.message),r.parameters&&para("总参数 "+r.parameters.toLocaleString()+" · 可训练 "+r.trainable.toLocaleString()),
      div("row wrap",
        r.status==="running"&&btn("暂停",()=>action("pause")),r.status==="paused"&&btn("继续",()=>action("resume")),
        active(r)?btn("取消任务",()=>action("cancel")):btn("按原配置重跑",()=>action("retry")),
        r.checkpoint&&link("下载权重",base+r.id+"/weights"),link("实验报告",base+r.id+"/report"),
        btn("导出 JSON",()=>download("GenLab-"+r.id+".json",JSON.stringify(S.sampleOptions?{...r,resampled:{options:S.sampleOptions,result:S.result,comparison:S.compareSample}}:r),"application/json"))),
      h("details",{},h("summary",{},"运行日志"),r.log.map(([t,m])=>para(new Date(t*1000).toLocaleTimeString()+"  "+m)))) );
}
function lab(){
  const c=S.c,k=c.kind,l=lessons[k];visual=preview();
  const result=visual?.type;
  return [
    div("intro",div("",div("title",h("h1",{},l[0]),span("translation",l[1])),para(l[2])),
      div("row",btn("原理讲解",()=>{S.modal="theory";render()},"secondary","book"),
        btn(S.task||(active(S.run)?states[S.run.status]:"开始训练"),submit,"primary","play",{disabled:!!(S.task||active(S.run))}))),
    active(S.run)&&div("liveSummary",span("badge",states[S.run.status]),span("mono",S.run.progress+" / "+S.run.config.updates),
      h("progress",{value:S.run.progress,max:S.run.config.updates}),span("mono","Loss "+fmt(S.run.history.at(-1)?.loss)),
      btn("查看监控",()=>$("monitor").scrollIntoView({block:"center"}),"plain","axes")),
    div("workgrid",div("stack",
      result==="points"?pointView(visual):result==="digits"?digitsView(visual):result==="vae"?vaeView(visual):
        result==="text"?generatedText(visual):result==="xor"?xorView(visual):
        k==="ddpm"?noiseView():k==="ar"?textDemo():k==="mlp"?mlpView():digitDemo(),
      S.run&&h("div",{id:"monitor"},runPanel()),
      div("card equation",head("核心公式",btn("随堂测验",()=>{S.quiz=k;S.answer=null;changePage("tutor")},"plain","book")),
        div("formula",l[3]),para(l[5]))),controls())
  ];
}
function modal(){
  if(!S.modal)return null;
  const l=lessons[S.c.kind];
  const close=()=>{S.modal="";render()};
  return div("shade",div("dialog",
    head(S.modal==="connect"?"本地训练服务":l[0]+" · "+l[1],iconBtn("close","关闭",close)),
    div("pad",S.modal==="connect"?[
      para(S.system?"PyTorch "+S.system.torch+" · "+(S.system.gpu||"CPU"):"当前为数学探索模式。启动本地服务后可训练模型、保存权重并查看实验记录。"),
      h("pre",{},"cd D:\\genlab\n.\\start.cmd"),para("首次启动会在项目内准备依赖。也可以先激活已安装 PyTorch 的环境。"),
      h("a",{className:"button primary",href:"http://127.0.0.1:8765/"},"打开本地实验室")
    ]:[div("formula",l[3]),para(l[4]),h("h3",{},"动手实验"),para(l[5]),note(l[9])])) );
}
function paint(){
  const v=visual;
  if(S.page==="lab"){
    drawFrame();
    if(v?.type==="vae"&&$("latent")){
      inversePoint=Plots.scatter($("latent"),{frames:[v.latent]},0,{target:[S.c.a,S.c.b],hover:S.c.a});
      for(const [key,arr] of Object.entries({x:v.source,r:v.recon,z:v.strip}))arr.forEach((x,i)=>Plots.digit($(key+i),x));
    }
    if($("loss")&&S.run){
      const rows=S.run.history;
      const line=[{values:rows.map(p=>p.loss),color:"#5948e7"}];
      if(rows[0]?.discriminator!=null)line.push({values:rows.map(p=>p.discriminator),color:"#00ab91"});
      Plots.chart($("loss"),line);
    }
  }
  paintExtras();
}
function render(){
  const section={lab,history:historyPage,home:homePage,tutor:tutorPage,train:trainingPage,arch:architecturePage,studio:studioPage};
  const content=section[S.page]();
  const tree=div("shell",sidebar(),S.menu&&btn("",()=>{S.menu=false;render()},"mask"),
    div("main",topbar(),h("main",{key:S.page+S.c.kind},content)),modal(),S.notice&&div("toast",S.notice));
  if(useReact)ReactDOM.flushSync(()=>reactRoot.render(tree));
  else $("root").replaceChildren(tree);
  const key=++renderKey;
  requestAnimationFrame(()=>{if(key===renderKey)paint()});
}
window.addEventListener("resize",()=>requestAnimationFrame(paint));
document.addEventListener("keydown",e=>{
  if(e.key==="Escape"){S.menu=false;S.expanded=false;S.modal="";render()}
});
async function boot(){
  if(!localFile){
    try{
      for(const name of ["react","react-dom"]){
        await new Promise((ok,fail)=>{
          const s=document.createElement("script");
          s.src="/vendor/"+name;s.onload=ok;s.onerror=fail;document.head.append(s);
        });
      }
      reactRoot=ReactDOM.createRoot($("root"));useReact=true;
    }catch{useReact=false}
  }
  const [,section,id]=/^#([a-z]+)(?:\/([a-z0-9]+))?$/.exec(location.hash||"")||[];
  if(section==="lab"&&Object.hasOwn(lessons,id))S.c=defaults(id);
  if(Object.hasOwn(labTitles,section))S.page=section;
  if(section==="run"&&!localFile&&/^[a-f0-9]{12}$/.test(id))await openRun(id);
  else render();
  refresh();
  if(!localFile)setInterval(()=>{if(["home","history"].includes(S.page))refresh()},4000);
}
boot();
