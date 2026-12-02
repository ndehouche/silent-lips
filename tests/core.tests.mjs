import * as core from '../core.js';
import assert from 'node:assert/strict';
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => Math.sqrt(-2*Math.log(rnd()+1e-12))*Math.cos(2*Math.PI*rnd());
const C = core.CHANNELS;
const rest = Array.from({length:C},(_, c)=> c<17 ? 0.05 : [0.02,0.1,0.45][c-17]);
// word pattern: each word drives a random subset of channels with bumps at random phases
const words = ['alpha','bravo','charlie','delta','echo','foxtrot'];
const patterns = words.map(() => Array.from({length:C},()=>({amp: rnd()<0.5? rnd():0, ph: rnd(), w: 0.15+rnd()*0.2, ph2: rnd()})));
function take(word, {amp=1, dur=1.2, warp=1, lead=0.4, tail=0.4, noise=0.006, head=0}={}) {
  const fps=30, frames=[], times=[]; const total=lead+dur+tail;
  for (let i=0;i*1/fps<total;i++){ const t=i/fps; const u=(t-lead)/dur; const f=[];
    for (let c=0;c<C;c++){ let v=rest[c];
      if (word!=null && u>=0 && u<=1){ const p=patterns[word][c]; const uu=Math.pow(u,warp);
        v += amp*p.amp*0.4*(Math.exp(-((uu-p.ph)**2)/(2*p.w*p.w)) - 0.6*Math.exp(-((uu-p.ph2)**2)/(2*p.w*p.w))); }
      if (head) v += head*0.05*Math.sin(2*Math.PI*0.7*t + c);
      v += noise*gauss(); f.push(v);} frames.push(f); times.push(1000+t);}
  return {frames, times};
}
let id=0; const raw=[];
for (let w=0; w<words.length; w++) for (let p=1;p<=3;p++){
  raw.push({id:id++, label:words[w], pair:p, kind:'spoken', control:null, ...take(w,{amp:1, dur:1+rnd()*0.4, warp:0.85+rnd()*0.3})});
  raw.push({id:id++, label:words[w], pair:p, kind:'silent', control:null, ...take(w,{amp:0.45, dur:1.1+rnd()*0.6, warp:0.85+rnd()*0.3, noise:0.006})});
}
for (const c of ['idle','head','idle','head']) raw.push({id:id++, label:null, pair:null, kind:'control', control:c, ...take(null,{head: c==='head'?1:0, noise:0.006})});
const norm = core.fitNormalizer(raw.map(r=>r.frames));
const ex = raw.map(r=>({...r, trace: core.makeTrace(r.frames, r.times, norm)}));
assert(ex.every(e=>e.trace), 'all traces built');
const cv = core.crossValidate(ex);
console.log('CV', JSON.stringify(cv));
assert(cv.silent.correct >= cv.silent.total - 2, 'silent CV mostly correct');
assert.equal(cv.controls.rejected, cv.controls.total);
const model = core.buildClassifier(ex);
// fresh silent take, new tempo
for (let w=0; w<words.length; w++){ const t=take(w,{amp:0.4,dur:1.8,warp:1.2,noise:0.006}); const m=core.match(model,{trace:core.makeTrace(t.frames,t.times,norm)}); console.log(words[w],'->',m&&m.label, m&&m.distance.toFixed(3), m&&m.tentative); }
const idleT = take(null,{}); assert.equal(core.match(model,{trace:core.makeTrace(idleT.frames,idleT.times,norm)}), null);
// Segmenter on a continuous stream: bravo, echo, alpha separated by pauses
const thr = core.segmenterThreshold(ex.filter(e=>e.control==='idle').map(e=>core.normalizeFrames(e.frames,norm)), ex.filter(e=>e.label).map(e=>core.normalizeFrames(e.frames,norm)));
console.log('threshold', thr.toFixed(3));
const seg = new core.Segmenter({threshold: thr});
const stream = [1,4,0].map(w=>take(w,{amp:0.6,dur:1.3,lead:0.9,tail:0.3,noise:0.006})); stream.push(take(null,{lead:0.8,dur:0,tail:0}));
let t0=0, out=[];
for (const s of stream){ for (let i=0;i<s.frames.length;i++){ const r=seg.push(core.normalizeFrames([s.frames[i]],norm)[0], s.frames[i], t0+ (s.times[i]-1000)); if(r){ const m=core.match(model,{trace:core.makeTrace(r.frames,r.times,norm)}); out.push(m?m.label:'∅'); } } t0 += s.times.at(-1)-1000+1/30; }
console.log('stream ->', out);
assert.deepEqual(out, ['bravo','echo','alpha']);
console.log('ok');
