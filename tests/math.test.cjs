// No network or external packages needed.
const fs = require("node:fs");
const path = require("node:path");
const src = ["math","plots","lessons","ui","extras","app"]
  .map(name=>fs.readFileSync(path.join(__dirname,"../web/"+name+".js"),"utf8")).join("\n");
const mathTests = function(){
let passed=0;
function check(ok,message){if(!ok)throw Error(message);passed++}
const {integrate,advantages,attention}=LabMath;
const c={steps:12,seed:42,solver:"heun",dataset:"moons"};
let m=integrate(c,64);
check(m.frames.length===13&&m.grids.length===13,"missing frames");
check(m.grids[0].length===289,"grid");
check(JSON.stringify(m.frames)===JSON.stringify(integrate(c,64).frames),"seed");
check(JSON.stringify(m.frames.at(-1))!==JSON.stringify(integrate({...c,solver:"euler"},64).frames.at(-1)),"solver");
for(const dataset of ["moons","spiral","ring","checker","gaussian","draw"]){
 const q=integrate({...c,dataset,drawing:[[1,1],[-1,-1]]},20);
 check(q.frames.flat(2).every(Number.isFinite),dataset+" frames");
 check(q.grids.flat(2).every(Number.isFinite),dataset+" velocities");
}
const g=advantages([1,1,1],.5,[.8,1,1.3]);
check(g.rows.every(r=>r.grpo===0),"equal rewards");
const a=advantages([0,1],.2,[.5,1.4]);
check(a.rows[0].g===-.8&&a.rows[1].g===1.2,"clipped surrogate");
check(a.rows[1].ppo===.8&&a.rows[1].grpo===1,"advantages");
for(const mask of [true,false]){
 const att=attention(["The","robot","moves","P1"],1,mask);
 check(att.weights.every(row=>Math.abs(row.reduce((s,w)=>s+w)-1)<1e-10),"sum");
 check(att.weights.every((row,i)=>row.every((p,j)=>mask&&j>i?p===0:p>0)),"causality");
}
const analytic=integrate({...c,dataset:"gaussian",steps:20},16);
check(analytic.frames.at(-1).every((p,j)=>p.every((v,k)=>Math.abs(v-analytic.frames[0][j][k])<0.001)),"Gaussian transport");

return passed;
};
const location={protocol:"file:"};
const ctx=new Proxy({createLinearGradient(){return {addColorStop(){}}},createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}}},{get(t,k){return k in t?t[k]:(...args)=>{if(args.some(x=>typeof x==="number"&&!Number.isFinite(x)))throw Error("NaN in "+k)}}});
class Element {
  constructor(tag){this.tag=tag;this.style={};this.kids=[];this.events={}}
  addEventListener(k,v){this.events[k]=v}
  setAttribute(k,v){this[k]=v}
  append(...kids){this.kids.push(...kids)}
  replaceChildren(...kids){this.kids=kids}
  getContext(){return ctx}
  find(id){if(this.id===id)return this;for(let child of this.kids)if(child instanceof Element){const el=child.find(id);if(el)return el}}
}
const root=new Element("div");
const document={addEventListener(){},getElementById(id){return id==="root"?root:root.find(id)},createElement:t=>new Element(t),createElementNS:(ns,t)=>new Element(t)};
const requestAnimationFrame=f=>f();
const window={addEventListener(){},scrollTo(){}};
const localStorage={getItem(){return null},setItem(){}};


function uiTests(){
 let runs=0;
 function test(){render();runs++;if(!$("root").kids[0]) throw Error("empty")}
 test();
 if(!$("plot")||!$("timeline"))throw Error("no canvas/slider");
 for(const k of Object.keys(lessons)){choose(k);test();S.modal="theory";test();S.modal="";S.page="tutor";test();S.answer=1;test()}
 for(const k of ["mlp","cnn","unet","transformer","dit","mmdit"]){S.page="arch";S.layer=k;test()}
 for(const page of Object.keys(labTitles)){S.page=page;test()}
 for(const mode of ["text","image","audio"]){S.page="studio";S.mode=mode;test()}
 choose("flow");S.c.dataset="draw";test();S.c.dataset="segments";test();
 const d=Array(784).fill(35),r={id:"test",config:S.c,history:[{loss:.5,step:1}],elapsed:.2,status:"done",progress:1,log:[],last:{loss:.5},checkpoint:"a.pt"};
 S.run=r;
 for(let result of [
   {type:"points",frames:[[[.1,.2]]]},
   {type:"digits",frames:[[d],[d]],steps:10},
   {type:"text",prompt:"a",tokens:["b"],first:[["a",.8]],context:["a"],unknown:[],embedding:[[1]],attention:[[[1]]]},
   {type:"vae",latent:[[1,1]],strip:[d],recon:[d],source:[d]},
   {type:"xor",layers:[[[1]],[[2]]],predicted:[.5]}
 ]){S.result=result;test()}
 S.runs=[r];S.pair=[r,r];S.page="history";test();
 return runs;
}

const run = new Function("location","window","document","requestAnimationFrame","localStorage",
  src+"\n"+uiTests.toString()+"\nreturn [("+mathTests.toString()+")(), uiTests()]");
const [num,views] = run(location,window,document,requestAnimationFrame,localStorage);
console.log(num+" numerical checks and "+views+" offline render checks passed.");
