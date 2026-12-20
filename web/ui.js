"use strict";
const icons={
 home:"M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
 flask:"M9 3h6 M10 3v6l-6 10q-1 2 2 2h12q3 0 2-2L14 9V3 M8 14h8",
 nodes:"M12 6v4M5 15v-4h14v4M3 16h5v5H3zM16 16h5v5h-5zM9 2h6v5H9z",
 tune:"M4 7h10m4 0h2M4 17h2m4 0h10M14 5h4v4h-4zM6 15h4v4H6z",
 box:"M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5M12 12v10",
 star:"M11 3q0 9-8 9 8 0 8 9 0-9 8-9-8 0-8-9M19 2v5m-2.5-2.5h5",
 book:"M12 6q-4-3-10-2v15q6-1 10 2 4-3 10-2V4Q16 3 12 6v15",
 history:"M3 5v5h5M3 10a9 9 0 1 1 2 8 M12 7v6l3 2",
 play:"M6 4l13 8-13 8z",pause:"M7 5h3v14H7z M14 5h3v14h-3z",
 right:"M9 5l7 7-7 7",down:"M5 9l7 7 7-7", reset:"M4 4v6h6M4 10a8 8 0 1 1 2 8",
 cpu:"M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
 axes:"M4 4v16h16 M8 15l4-6 4 3 5-7", close:"M5 5l14 14M19 5L5 19",
 expand:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",menu:"M3 6h18M3 12h18M3 18h18",
 save:"M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",arrow:"M4 12h16m-6-6 6 6-6 6",
 check:"M4 12l5 5L20 6", info:"M12 11v6M12 7v.5M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0"
};
const localFile = location.protocol === 'file:';
let reactRoot, useReact=false;
// Opening index.html directly uses native elements, so mathematical exploration
// is available even before the Python and React runtimes have been installed.
function h(tag, props={}, ...children){
  props=props||{};
  const kids=children.flat(Infinity).filter(x=>x!=null&&x!==false);
  if(useReact) return React.createElement(tag,props,...kids);
  const svg=["svg","path","circle","rect","line","polyline","g","text"].includes(tag);
  const el=svg?document.createElementNS("http://www.w3.org/2000/svg",tag):document.createElement(tag);
  for(const [k,v] of Object.entries(props)){
    if(v==null||k==="key"||k==="value")continue;
    if(k.startsWith("on")) el.addEventListener(k.slice(2).toLowerCase(),v);
    else if(k==="style") Object.assign(el.style,v);
    else if(svg) el.setAttribute(k==="className"?"class":k.replace(/[A-Z]/g,m=>"-"+m.toLowerCase()),v);
    else if(k.startsWith("aria-")||k.startsWith("data-")) el.setAttribute(k,v);
    else el[k]=v;
  }
  el.append(...kids);
  if(props.value!=null)el.value=props.value;
  return el;
}
const $=id=>document.getElementById(id);
const div=(cls,...kids)=>h("div",{className:cls},kids);
const span=(cls,...kids)=>h("span",{className:cls},kids);
const ico=(name,size=18)=>h("svg",{width:size,height:size,viewBox:"0 0 24 24",fill:["play","pause"].includes(name)?"currentColor":"none",stroke:"currentColor",strokeWidth:1.75,strokeLinecap:"round",strokeLinejoin:"round","aria-hidden":"true"},h("path",{d:icons[name]}));
const btn=(label,fn,cls="",icon="",props={})=>h("button",{type:"button",className:cls,onClick:fn,...props},icon&&ico(icon,17),label);
const iconBtn=(icon,title,fn,cls="icon")=>btn("",fn,cls,icon,{title,"aria-label":title});
const label=(title,control)=>h("label",{className:"input"},span("",title),control);
function select(value,items,change,props={}){
  return h("select",{value,onChange:e=>change(e.target.value),...props},
    Object.entries(items).map(([k,v])=>h("option",{key:k,value:k},v)));
}
function tabs(value,items,change,cls="tabs"){
  return div(cls,Object.entries(items).map(([key,title])=>btn(title,()=>change(key),value===key?"selected":"",null,{key,"aria-pressed":key===value})));
}
const fmt=x=>typeof x==="number"?Number(x.toPrecision(4)).toString():"—";
const head=(title,others,icon)=>div("cardhead",h("h3",{},icon&&ico(icon),title),others);
const para=t=>h("p",{},t);
const card=(...kids)=>div("card pad",kids);
const note=t=>div("note",ico("info",16),t);
function download(name,content,type="text/plain"){
  const a=document.createElement("a");
  const url=URL.createObjectURL(new Blob([content],{type}));
  a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
const link=(name,href)=>h("a",{href,className:"button",download:true},ico("save",15),name);
