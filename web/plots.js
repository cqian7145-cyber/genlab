"use strict";
const Plots = (() => {
  function sizing(canvas) {
    const w=canvas.clientWidth||640, h=canvas.clientHeight||360, d=Math.min(window.devicePixelRatio||1,2);
    if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
      canvas.width=Math.round(w*d); canvas.height=Math.round(h*d);
    }
    const ctx=canvas.getContext("2d");
    ctx.setTransform(d,0,0,d,0,0);
    ctx.clearRect(0,0,w,h);
    const scale=Math.min(w/5.8,h/3.86);
    return {ctx,w,h,scale,X:x=>w/2+x*scale,Y:y=>h/2-y*scale};
  }
  function scatter(el,result,frame,opts={}){
    const {ctx:c,w,h,scale,X,Y}=sizing(el);
    const i=Math.min(result.frames.length-1,Math.max(0,frame));
    const set=result.frames[i];
    c.fillStyle="#dfe3ef";
    for(let x=w/2%21;x<w;x+=21) for(let y=h/2%21;y<h;y+=21) c.fillRect(x,y,1.25,1.25);
    c.lineCap="round";
    if(opts.field && result.grids){
      c.strokeStyle="#8794b9a3";c.lineWidth=1.08;
      result.grids[i].forEach(([vx,vy],j)=>{
        const x=X((Math.floor(j/17)-8)*.375),y=Y((j%17-8)*.375);
        const len=4+Math.min(1,Math.hypot(vx,vy)/2)*10;
        const a=Math.atan2(-vy,vx);
        if(Math.hypot(vx,vy)<.015)return;
        c.save();c.translate(x,y);c.rotate(a);c.beginPath();c.moveTo(-len*.5,0);c.lineTo(len*.5,0);
        c.lineTo(len*.5-3,-2);c.moveTo(len*.5,0);c.lineTo(len*.5-3,2);c.stroke();c.restore();
      });
    }
    if(opts.target){
      c.fillStyle="#02a78e8f";
      for(const [x,y] of opts.target) {c.beginPath();c.arc(X(x),Y(y),2.3,0,7);c.fill();}
    }
    const color=c.createLinearGradient(X(-2),Y(1),X(2),Y(-1));
    color.addColorStop(0,"#7640ed");color.addColorStop(.48,"#5148ee");color.addColorStop(1,"#1778f4");
    if(opts.trails && i){
      c.strokeStyle=color;c.lineWidth=1.22;
      const n=Math.max(2,Math.ceil(result.frames.length*.25));
      for(let k=Math.max(1,i-n+1);k<=i;k++){
        c.globalAlpha=.32*(1-(i-k)/n);
        const p=result.frames[k-1],q=result.frames[k];
        c.beginPath();
        for(let j=0;j<p.length;j+=2){c.moveTo(X(p[j][0]),Y(p[j][1]));c.lineTo(X(q[j][0]),Y(q[j][1]));}
        c.stroke();
      }
      c.globalAlpha=1;
    }
    c.fillStyle=color;
    set.forEach(([x,y],j)=>{
      c.globalAlpha=.62+(j%7)*.055;c.beginPath();c.arc(X(x),Y(y),Math.max(1.6,Math.min(2.6,scale*.022)),0,7);c.fill();
    });
    c.globalAlpha=1;
    if(opts.hover){
      const [x,y]=opts.hover;c.strokeStyle="#132442";c.beginPath();c.arc(X(x),Y(y),6,0,7);c.stroke();
    }
    return (x,y)=>[(x-w/2)/scale,(h/2-y)/scale];
  }
  function digit(el,data,dim=28){
    el.width=dim;el.height=dim;
    const c=el.getContext('2d'), p=c.createImageData(dim,dim);
    data.forEach((v,i)=>{p.data[i*4]=v;p.data[i*4+1]=v;p.data[i*4+2]=v;p.data[i*4+3]=255;});
    c.putImageData(p,0,0);
  }
  function chart(el,series){
    const {ctx:c,w,h}=sizing(el);
    const all=series.flatMap(s=>s.values);
    if(!all.length) return;
    const lo=Math.min(...all), hi=Math.max(...all);
    c.font="11px Consolas, monospace"; c.textBaseline="middle";
    for(let j=0;j<=4;j++){
      const y=12+(h-25)*j/4;
      c.fillStyle="#7e87a0";c.fillText((hi-(hi-lo)*j/4).toPrecision(3),0,y);
      c.strokeStyle="#e9eaf2";c.beginPath();c.moveTo(52,y);c.lineTo(w-2,y);c.stroke();
    }
    series.forEach(({values,color})=>{
      c.beginPath();c.strokeStyle=color;c.lineWidth=2;c.lineJoin="round";
      values.forEach((v,i)=>{
        const x=53+(w-58)*i/Math.max(1,values.length-1),y=12+(h-25)*(hi-v)/(hi-lo||1);
        if(i===0)c.moveTo(x,y);else c.lineTo(x,y);
        if(values.length===1)c.lineTo(x+2,y);
      });
      c.stroke();
    });
  }
  return {scatter,digit,chart};
})();
