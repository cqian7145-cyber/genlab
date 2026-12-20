"use strict";
const LabMath = (() => {
  function random(seed) {
    let state = seed | 0;
    return () => {
      state = (Math.imul(state, 1664525) + 1013904223) | 0;
      return (state >>> 0) / 4294967296;
    };
  }
  const normal = r => Math.sqrt(-2 * Math.log(Math.max(1e-10, r()))) * Math.cos(2 * Math.PI * r());
  function points(name, n, seed, drawing = []) {
    const r = random(seed), g = () => normal(r), pi = Math.PI;
    return Array.from({length:n}, (_,i) => {
      const u = (i+.5)/n, a = (u*2%1)*pi, s = u < .5 ? 1 : -1;
      if (name === 'moons') return [s*(Math.cos(a)-.5)*1.42, s*(Math.sin(a)-.25)*1.42];
      if (name === 'spiral') {
        const b = (Math.sqrt(u)*3.5+.35)*pi;
        return [Math.cos(b)*b*.19, Math.sin(b)*b*.19];
      }
      if (name === 'ring') return [1.85*Math.cos(i*pi/4),1.85*Math.sin(i*pi/4)];
      if (name === 'checker') {
        const x = 4*r()-2, y = 2*r()-1;
        return [x, y+Math.floor(y)+(Math.floor(x)&1)];
      }
      if (name === "draw" && drawing.length) return drawing[Math.floor(u*drawing.length)];
      return [g(),g()];
    });
  }

  // Exact regression field for the interpolation between N(0,I) and a mixture
  // of Gaussians. Posterior responsibilities are computed in log space.
  function field(centers, sigma, t) {
    const varT = (1-t)**2 + (t*sigma)**2, slope = (t*sigma*sigma+t-1)/varT;
    const weights = new Float64Array(centers.length);
    return (x,y) => {
      if (!centers.length) return [slope*x,slope*y];
      let best = -Infinity, wx = 0, wy = 0, sum = 0;
      for(let j=0;j<centers.length;j++){
        const p = centers[j], d = -((x-t*p[0])**2+(y-t*p[1])**2)/(2*varT);
        weights[j]=d; best=Math.max(d,best);
      }
      for(let j=0;j<centers.length;j++){
        const w=Math.exp(weights[j]-best);
        wx+=w*centers[j][0]; wy+=w*centers[j][1]; sum+=w;
      }
      return [slope*x+(1-slope*t)*wx/sum, slope*y+(1-slope*t)*wy/sum];
    };
  }
  function integrate(c, count = 880) {
    const n = Math.min(c.steps, 100), ds=c.dataset, h=1/n;
    const centers = ds==='gaussian' ? [] : points(ds,ds==='ring'?8:ds==='checker'?168:56,c.seed,c.drawing);
    const sigma = {gaussian:1,ring:.16,checker:.11}[ds] || .065;
    const frames = [points("gaussian",count,c.seed)], grids = [];
    let f = field(centers,sigma,0);
    for(let i=0;i<=n;i++){
      grids.push(Array.from({length:289},(_,j)=>f((Math.floor(j/17)-8)*.375, (j%17-8)*.375)));
      if(i===n) break;
      const next=field(centers,sigma,(i+1)*h);
      frames.push(frames[i].map(([x,y])=>{
        const [a,b]=f(x,y), u=x+h*a,v=y+h*b;
        if(c.solver==='euler') return [u,v];
        const [d,e]=next(u,v);
        return [x+.5*h*(a+d),y+.5*h*(b+e)];
      }));
      f=next;
    }
    return {frames,grids,type:"points",analytic:true,steps:n};
  }
  function advantages(rewards, value, ratios, clip=.2) {
    const mean=rewards.reduce((s,x)=>s+x,0)/rewards.length;
    const std=Math.sqrt(rewards.reduce((s,x)=>s+(x-mean)**2,0)/rewards.length);
    return {mean,std, rows:rewards.map((r,i)=>{
      const ppo=r-value, grpo=std>1e-8?(r-mean)/std:0;
      const surrogate=a=>Math.min(a*ratios[i],a*Math.max(1-clip,Math.min(1+clip,ratios[i])));
      return {reward:r,ppo,grpo,p:surrogate(ppo),g:surrogate(grpo)};
    })};
  }
  const softmax = a => {
    const m=Math.max(...a), ex=a.map(x=>Math.exp(x-m)), s=ex.reduce((x,y)=>x+y,0);
    return ex.map(x=>x/s);
  };
  function attention(tokens,head,causal) {
    const vec=(token,j)=> {
      const r=random(Array.from(token).reduce((s,c)=>Math.imul(s,31)+c.codePointAt(0),17));
      return Array.from({length:8},(_,i)=>2*r()-1+.15*Math.sin((j+1)*(i+1)));
    };
    const embedding=tokens.map(vec), r=random(127+head);
    const project=()=>{
      const mat=Array.from({length:4},()=>Array.from({length:8},()=>r()*2-1));
      return embedding.map(e=>mat.map(w=>w.reduce((s,v,i)=>s+v*e[i],0)));
    };
    const q=project(),k=project(),v=project();
    const weights=q.map((row,i)=>softmax(k.map((key,j)=>causal&&j>i?-Infinity:row.reduce((s,x,d)=>s+x*key[d],0)/2)));
    const out=weights.map(w=>v[0].map((_,j)=>w.reduce((s,x,i)=>s+x*v[i][j],0)));
    return {embedding,q,k,v,weights,out};
  }
  return {random,normal,points,field,integrate,advantages,attention};
})();
