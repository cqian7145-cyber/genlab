"use strict";
function intro(title,subtitle,extra){
  return div("intro",div("",h("h1",{},title),para(subtitle)),extra);
}
function textControls(){
  const c=S.c;
  const models=S.runs.filter(r=>r.checkpoint&&r.config.kind==="ar"&&r.config.mode==="pretrain");
  return [label("训练方法",select(c.mode,{pretrain:"预训练",sft:"监督微调 · 全量",lora:"LoRA · 输出层"},v=>configure("mode",v))),
    c.mode!=="pretrain"&&label("基础模型",select(c.base,{"":"选择预训练记录",...Object.fromEntries(models.map(m=>[m.id,"#"+m.id]))},v=>configure("base",v))),
    c.mode==="lora"&&div("two",num("rank","Rank",1,32),num("alpha","Alpha",1,64)),
    label(c.mode==="pretrain"?"训练文本":"问答语料",h("textarea",{key:c.mode,defaultValue:c.corpus,placeholder:"留空使用内置语料",maxLength:5000,onInput:e=>c.corpus=e.target.value})),
    label("提示词",h("input",{defaultValue:c.prompt,maxLength:200,onInput:e=>c.prompt=e.target.value})),
    div("two",num("temperature","温度",.05,3,.05),num("length","生成长度",1,200)),
    div("two",num("topK","Top-K",1,200),num("topP","Top-P",.01,1,.01))];
}
function textDemo(){
  return card(h("h3",{},"下一字符预测"),para("字符级分词 · 训练目标为右移一位的真实字符。"),
    div("tokens",Array.from((S.c.corpus||"春风吹过西湖，湖面上浮起一层薄雾。").slice(0,28)).map(ch=>span("",ch))),
    para("先训练基础模型，再选择全量监督微调或低秩更新。默认训练文本与问答语料共用词表，微调使用完整问答序列上的交叉熵。"),
    note("预训练和微调均使用小型单层 Transformer，上下文长度为 32 个字符。"));
}
function generatedText(r){
  return card(h("h3",{},"字符生成"),div("generated",h("strong",{},r.prompt),r.tokens.join("")),
    r.unknown.length>0&&note("词表外字符已映射到 �　"+r.unknown.join(" ")),
    btn("保存文本",()=>download("GenLab.txt",r.prompt+r.tokens.join("")),"plain","save"),
    h("h3",{},"首个新字符的概率"),
    r.first.map(([ch,p])=>div("prob",span("mono",JSON.stringify(ch)),h("progress",{value:p,max:1}),fmt(p*100)+"%")),
    para("提示词嵌入 · 前 8 维"),heat(r.embedding,r.context),
    para("因果注意力 · 第一个头"),heat(r.attention[0],r.context));
}
function heat(rows,names=[]){
  return div("heat",rows.map((row,i)=>div("heatrow",names.length>0&&span("axis",names[i]),row.map(x=>
    h("span",{className:"cell",title:String(x),style:{backgroundColor:(x<0?"rgba(0,161,149,":"rgba(86,68,234,")+(Math.min(.85,Math.abs(x)*.72)+.055)+")",color:Math.abs(x)>.78?"white":"#252b42"}},x.toFixed(2))))));
}
function mlpView(){
  return card(h("h3",{},"XOR · 多层感知机"),
    para("输入 2 维，经过三个 8 维 SiLU 隐藏层，再输出一个二分类概率。"),
    network([2,8,8,8,1]),para("训练后可逐层查看四组输入对应的激活值。"));
}
function network(widths){
  const coords=widths.map((n,i)=>Array.from({length:n},(_,j)=>[34+432*i/(widths.length-1),120+(j-(n-1)/2)*26]));
  const lines=[];
  coords.slice(1).forEach((layer,i)=>layer.forEach(([x2,y2])=>coords[i].forEach(([x1,y1])=>lines.push(h("line",{x1,y1,x2,y2,stroke:"#cbc8ec",strokeWidth:.7})))));
  return h("svg",{viewBox:"0 0 500 240",className:"network"},lines,coords.map((layer,i)=>layer.map(([cx,cy])=>h("circle",{cx,cy,r:7,fill:i===0?"#05b49f":"#6756ed"}))));
}
function xorView(v){
  return card(h("h3",{},"XOR 输出概率"),heat(v.predicted.map((p,i)=>[p,[0,1,1,0][i]]),["00","01","10","11"]),
    para("左列为模型概率，右列为目标值。"),v.layers.slice(1).map((x,i)=>[para("隐藏层 "+(i+1)),heat(x,["00","01","10","11"])]));
}
function sourceDigit(){
  return Array.from({length:784},(_,i)=>{
    const x=i%28,y=Math.floor(i/28);
    return (x>6&&x<22&&((y>=4&&y<=6)||(y>=13&&y<=15)||(y>=22&&y<=24)||x>=19))?255:0;
  });
}
function digitDemo(){
  return card(h("h3",{},"数字生成"),para("输入形状 1 × 28 × 28"),div("sampleDigit",h("canvas",{id:"digitDemo"})),
    para("七段数字输入示例。选择 MNIST 时，系统首次运行将下载并校验训练图像。"),
    note(S.c.kind==="vae"?"训练后可探索二维潜空间、比较原图和重建图，并在两点间插值。":"训练完成后播放从高斯噪声到数字的采样轨迹。"));
}
function noiseView(){
  return card(h("h3",{},"正向加噪"),para("选择本地图片，或使用内置数字。图片只在浏览器内处理。"),
    h("input",{type:"file",accept:"image/*",onChange:e=>{
      const file=e.target.files[0];if(!file)return;
      const url=URL.createObjectURL(file),img=new Image();
      img.onload=()=>{
        const el=document.createElement("canvas");el.width=el.height=128;
        const ctx=el.getContext("2d");ctx.drawImage(img,0,0,128,128);
        const a=ctx.getImageData(0,0,128,128).data;
        S.upload=Array.from({length:16384},(_,i)=>.299*a[4*i]+.587*a[4*i+1]+.114*a[4*i+2]);
        URL.revokeObjectURL(url);render();
      };
      img.onerror=()=>{URL.revokeObjectURL(url);notify("图片无法读取")};img.src=url;
    }}),
    div("two noise",h("canvas",{id:"original"}),h("canvas",{id:"noisy"})),
    label("时间步",h("input",{type:"range",min:0,max:S.c.steps,defaultValue:Math.round(S.noise*S.c.steps),key:S.c.steps,
      onInput:e=>{S.noise=e.target.value/S.c.steps;drawNoise()}})),div("mono",h("b",{id:"noiseLevel"})),
    para("反向采样使用数字模型，从新的随机噪声开始。"));
}
function drawNoise(){
  const n=S.c.steps,j=Math.round(S.noise*n),data=S.upload||sourceDigit(),dim=Math.sqrt(data.length);
  let a=1;
  if(S.c.schedule==="cosine"){
    const f=t=>Math.cos((t+.008)/1.008*Math.PI/2)**2;
    for(let i=1;i<=j;i++)a*=Math.max(.001,f(i/n)/f((i-1)/n));
  }else for(let i=0;i<Math.round(j*1000/n);i++)a*=1-(.0001+.0199*i/999);
  const r=LabMath.random(S.c.seed);
  Plots.digit($("original"),data,dim);
  Plots.digit($("noisy"),data.map(v=>127.5*(1+Math.sqrt(a)*(v/127.5-1)+Math.sqrt(1-a)*LabMath.normal(r))),dim);
  $("noiseLevel").textContent="t = "+j+" / "+n+"   ·   ᾱ = "+fmt(a);
}
function architecturePage(){
  const k=S.layer;
  const options={mlp:"MLP",cnn:"CNN",unet:"U-Net",transformer:"Transformer",dit:"DiT",mmdit:"MMDiT"};
  let content;
  if(k==="mlp")content=[mlpView(),btn("训练 XOR 模型",()=>choose("mlp"),"primary","play")];
  else if(k==="cnn"||k==="unet"){
    const u=k==="unet", kernels={edge:[0,-1,0,-1,4,-1,0,-1,0],smooth:Array(9).fill(1/9),vertical:[-1,0,1,-2,0,2,-1,0,1]};
    const kernel=kernels[S.kernel||"edge"];
    content=card(h("h3",{},u?"U-Net · 跳跃连接":"卷积、激活与池化"),
      para(u?"实际训练网络的通道和尺寸如下。下方用固定卷积核演示单通道特征的变化。":"在示例数字上做带零填充的二维互相关，再取 ReLU 和最大池化。"),
      u&&div("flowstrip",["16 × 28²","32 × 14²","64 × 7²","96 → 32 × 14²","48 → 16 × 28²"].map(t=>span("",t))),
      u&&para("解码时先上采样，与相同分辨率的编码特征拼接。64+32 得到 96 个通道，32+16 得到 48 个通道。"),
      tabs(S.kernel||"edge",{edge:"轮廓",smooth:"均值",vertical:"纵向边缘"},v=>{S.kernel=v;render()}),
      heat([kernel.slice(0,3),kernel.slice(3,6),kernel.slice(6)]),
      div("conv",["输入 28²","ReLU 28²","最大池化 14²",...(u?["上采样 28²"]:[])].map((v,i)=>div("",h("canvas",{id:"conv"+i}),para(v)))),
      u&&btn("训练 U-Net 去噪",()=>choose("ddpm"),"primary","play"));
    S.currentKernel=kernel;
  }else{
    const words=S.text.trim().split(/\s+/).filter(Boolean).slice(0,9);
    if(!words.length)words.push("AI");
    const patches=["P₁","P₂","P₃","P₄"], names=k==="dit"?patches:k==="mmdit"?words.concat(patches):words;
    const a=LabMath.attention(names,S.head,k==="transformer");
    const i=Math.min(S.token,names.length-1);
    content=card(h("h3",{},k==="mmdit"?"文本与图像的联合注意力":k==="dit"?"图像分块与自注意力":"因果自注意力"),
      para("教学计算使用固定种子的示例投影。每个头的维度为 4，热力图数值来自实际矩阵运算。"),
      k!=="dit"&&label("输入序列 · 按空格分词",h("input",{maxLength:100,defaultValue:S.text,onChange:e=>{S.text=e.target.value},onBlur:e=>{S.text=e.target.value;render()}})),
      k!=="transformer"&&para("将图像划为 2 × 2 个示例块，P₁ 至 P₄ 表示位置标识。此处聚焦注意力运算，未加载图像编码器。"),
      div("row wrap",...names.map((t,j)=>btn(t,()=>{S.token=j;render()},i===j?"primary":""))),
      tabs(String(S.head),{"0":"Head 1","1":"Head 2","2":"Head 3","3":"Head 4"},v=>{S.head=+v;render()}),
      div("formula","Attention = softmax(QKᵀ / √4 + mask) V"),
      para("选中 "+names[i]+" 的 Q、K、V 和加权输出"),heat([a.q[i],a.k[i],a.v[i],a.out[i]],["Q","K","V","输出"]),
      para("当前查询位置对各 Token 的权重"),heat([a.weights[i]],[names[i]]),
      para("完整注意力矩阵 · 行为查询位置，列为被关注位置"),heat(a.weights,names));
  }
  return [intro("网络架构","逐层检查信息如何在网络中变换。"),tabs(k,options,v=>{S.layer=v;render()},"switcher"),content];
}
function paintExtras(){
  if($("original"))drawNoise();
  if($("digitDemo"))Plots.digit($("digitDemo"),sourceDigit());
  if($("conv0")){
    const src=sourceDigit();
    const feat=src.map((_,i)=>S.currentKernel.reduce((s,k,j)=>{
      const x=i%28+j%3-1,y=Math.floor(i/28)+Math.floor(j/3)-1;
      return s+k*(x>=0&&x<28&&y>=0&&y<28?src[y*28+x]:0);
    },0)).map(x=>Math.max(0,x));
    const pool=Array.from({length:196},(_,i)=>Math.max(...[0,1,28,29].map(k=>feat[56*Math.floor(i/14)+2*(i%14)+k])));
    Plots.digit($("conv0"),src);Plots.digit($("conv1"),feat);Plots.digit($("conv2"),pool,14);
    if($("conv3"))Plots.digit($("conv3"),src.map((_,i)=>pool[Math.floor(i/56)*14+Math.floor(i%28/2)]));
  }
  if($("compareLoss")&&S.pair.length)Plots.chart($("compareLoss"),S.pair.map((r,i)=>({values:r.history.map(p=>p.loss),color:i?"#00a38e":"#5948e7"})));
  S.pair.forEach((r,i)=>{
    if(!$("pair"+i)||!r.result)return;
    const v=r.result;
    if(v.type==="points")Plots.scatter($("pair"+i),v,v.frames.length-1,{});
    if(v.type==="digits"||v.type==="vae")Plots.digit($("pair"+i),v.type==="vae"?v.strip[0]:v.frames.at(-1)[0]);
  });
}
function trainingPage(){
  const a=LabMath.advantages(S.rewards,S.value,S.ratios);
  return [intro("训练与优化","在小型 Transformer 上微调，或逐项计算策略优化的目标。"),
    tabs(S.algorithm,{grpo:"PPO 与 GRPO",finetune:"预训练 / SFT / LoRA"},v=>{S.algorithm=v;render()},"switcher"),
    S.algorithm==="grpo"?card(h("h3",{},"单步终止任务 · 算法模拟"),para("同一道题有四个候选回答。调整奖励和新旧策略的概率比，观察每个回答在两种目标中的贡献。"),
      note("使用手动奖励与比值，不更新语言模型。PPO 设下一状态价值为零，GRPO 用组内总体标准差，忽略 KL 惩罚。"),
      div("formula","δ = r − V　　Aᵢ = (rᵢ − μ) / σ　　L = min(ρA, clip(ρ, 0.8, 1.2)A)"),
      label("Critic 估值 V",h("input",{type:"number",step:.1,value:S.value,onChange:e=>{S.value=+e.target.value;render()}})),
      para("组内均值 "+fmt(a.mean)+"　标准差 "+fmt(a.std)),
      div("tablebox",h("table",{},h("thead",{},h("tr",{},["回答","奖励","概率比 ρ","PPO δ","GRPO A","PPO L","GRPO L"].map(t=>h("th",{},t)))),
        h("tbody",{},a.rows.map((row,i)=>h("tr",{},h("td",{},"ABCD"[i]),
          [S.rewards,S.ratios].map((arr,j)=>h("td",{},h("input",{type:"number",step:.1,min:j?0:-10,max:10,
            value:arr[i],onChange:e=>{arr[i]=Math.min(10,Math.max(j?0:-10,+e.target.value));render()}}))),
          [row.ppo,row.grpo,row.p,row.g].map(x=>h("td",{},fmt(x)))))))),
      para("正优势倾向提高对应动作的概率，负优势相反。若本组奖励完全相同，组内优势全部设为 0。")):
      card(h("h3",{},"同一个字符模型，三种训练设置"),
        para("预训练使用内置文本或自定义文本。全量 SFT 从预训练权重继续学习问答序列。LoRA 冻结原模型，仅在输出投影旁训练两个低秩矩阵。"),
        div("formula","ΔW = (α / r) BA　　可训练参数 = r × (64 + 词表大小)"),
        btn("打开字符模型实验",()=>choose("ar"),"primary","play"))];
}
function savedScores(){
  try{return JSON.parse(localStorage.getItem("genlab-progress-v1")||"{}")}catch{return {}}
}
function tutorPage(){
  const k=S.quiz,l=lessons[k],scores=savedScores(),answered=S.answer!==null;
  return [intro("学习导师","离线知识卡与随堂测验 · 本机已答对 "+Object.values(scores).filter(Boolean).length+" / 7 个主题"),
    tabs(k,Object.fromEntries(Object.keys(lessons).map(id=>[id,lessons[id][0]])),v=>{S.quiz=v;S.answer=null;render()},"switcher"),
    div("stack",card(h("h3",{},l[1]+"的原理"),div("formula",l[3]),para(l[4]),para(l[5]),note(l[9])),
    card(h("h3",{},l[6]),div("answers",l[7].map((answer,i)=>btn(answer,()=>{
      S.answer=i;scores[k]=i===l[8];try{localStorage.setItem("genlab-progress-v1",JSON.stringify(scores))}catch{}
      render();
    },answered&&i===l[8]?"correct":S.answer===i?"wrong":"",null,{disabled:answered}))),
    answered&&para((S.answer===l[8]?"本题正确。":"再检查一下。")+l[4]),
    div("row",btn("动手实验",()=>choose(k),"primary","flask"),answered&&btn("重新作答",()=>{S.answer=null;render()}))))];
}
function studioPage(){
  const models=S.runs.filter(r=>r.checkpoint&&(S.mode==="text"?r.config.kind==="ar":imageNames.includes(r.config.dataset)));
  return [intro("生成中心","复用本机训练的模型，调整采样参数并下载结果。"),
    tabs(S.mode,{text:"文本续写",image:"数字图像",audio:"语音朗读"},v=>{S.mode=v;render()},"switcher"),
    S.mode==="audio"?card(h("h3",{},"浏览器语音合成"),para("使用当前浏览器的语音服务，音色和可用性取决于系统设置。"),
      h("textarea",{id:"readText",defaultValue:S.result?.tokens?.join("")||"欢迎来到生成式人工智能实验室。"}),
      div("row",btn("朗读",()=>{
        if(!window.speechSynthesis)return notify("当前浏览器没有语音合成服务");
        speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance($("readText").value));
      },"primary","play"),btn("停止",()=>window.speechSynthesis?.cancel()))):
      card(h("h3",{},S.mode==="text"?"字符模型":"数字生成模型"),para("打开记录后，在参数栏调整提示词、随机种子或潜变量并重新采样。"),
        models.length?runList(models):para("还没有可用的权重。先完成一次本地训练。"),
        btn(S.mode==="text"?"训练文本模型":"训练图像模型",()=>choose(S.mode==="text"?"ar":"vae"),"primary","play"))];
}
async function compareRun(id){
  const items=S.compare.includes(id)?S.compare.filter(v=>v!==id):[...S.compare.slice(-1),id];
  S.compare=items;S.pair=[];render();
  if(items.length===2){
    try{
      const rows=await Promise.all(items.map(x=>api(base+x)));
      if(S.compare===items){S.pair=rows;render();requestAnimationFrame(()=>$("compareLoss")?.scrollIntoView?.({block:"center"}))}
    }catch(e){notify(e.message)}
  }
}
function runList(list,compare=false){
  return div("runList",list.map(r=>div("runrow",
    compare&&h("input",{type:"checkbox",checked:S.compare.includes(r.id),"aria-label":"对比 "+r.id,onChange:()=>compareRun(r.id)}),
    div("expand",h("b",{},lessons[r.config.kind][0]+(r.config.kind==="ar"?" · "+({lora:"LoRA",sft:"SFT",pretrain:"预训练"}[r.config.mode]):"")),para(datasets[r.config.dataset]+" · "+r.config.updates+" 步 · "+new Date(r.created*1000).toLocaleString())),
    span("mono","Loss "+fmt(r.last?.loss)),span("badge",states[r.status]),btn("查看",()=>openRun(r.id),"plain","right"))));
}
function historyPage(){
  return [intro("实验记录","勾选两项记录，比较配置、曲线与采样结果。",btn("刷新",refresh,"secondary","reset")),
    !S.system&&note("启动本地训练服务后可查看保存的记录。"),
    S.pair.length===2&&card(h("h3",{},"实验对比"),div("two",S.pair.map((r,i)=>{
      const v=r.result,c=r.config;
      return div("comparison",h("b",{},(i?"B · ":"A · ")+lessons[c.kind][0]+" / "+datasets[c.dataset]),
        para("种子 "+c.seed+" · 训练 "+r.progress+" 步 · 批量 "+c.batch+" · 学习率 "+c.lr),
        para((c.kind==="flow"?c.solver+" · ":"")+"采样 "+(v?.steps||"—")+" 步 · "+fmt(v?.ms)+" ms"),
        v?.type==="text"?para(v.tokens.join("")):v?.type==="xor"?para(v.predicted.map(fmt).join(" / ")):
          v&&h("canvas",{id:"pair"+i,className:v.type==="points"?"plot small":"pairDigit"}));
    })),h("canvas",{id:"compareLoss",className:"chart"}),para("紫色为 A，绿色为 B。横轴按各自训练进度归一化，不同目标的 Loss 不能直接比较。")),
    card(S.runs.length?runList(S.runs,true):para("暂无记录。完成首次实验后，参数、指标和结果会保存在这里。"))];
}
function homePage(){
  const done=S.runs.filter(r=>r.status==="done").length;
  return [intro("实验工作台","本地实验 "+S.runs.length+" 项 · 已完成 "+done+" 项 · 已答对 "+Object.values(savedScores()).filter(Boolean).length+" 个主题"),
    div("gallery",Object.entries(lessons).map(([k,l])=>btn([h("b",{},l[0]),para(l[2])],()=>choose(k),"lesson"))),
    card(head("最近实验",btn("全部记录",()=>changePage("history"),"plain")),
      S.runs.length?runList(S.runs.slice(0,5)):para("可以先从 Flow Matching 的二维分布开始。"))];
}
