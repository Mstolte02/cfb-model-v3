'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const C=require('../viz/committee-watch.js'),E=require('../viz/championship-explorer.js');
function fixture(){
  const confs=E.CONFS;
  const teams=confs.flatMap((conference,i)=>['A','B'].map(s=>({team:'T'+i+s,conference,rating:0})));
  for(let i=0;i<5;i++)teams.push({team:'Idle'+i,conference:'SEC',rating:0});
  const names=[...confs.slice(0,4).map((_,i)=>'T'+i+'A'),'Idle0',...confs.slice(0,4).map((_,i)=>'T'+i+'B'),...confs.slice(4).flatMap((_,i)=>['T'+(i+4)+'A','T'+(i+4)+'B']),...Array.from({length:4},(_,i)=>'Idle'+(i+1))];
  const poll={season:2026,released:'2026-11-24',games_through:'2026-11-23',rankings:names.map((team,i)=>({team,rank:i+1}))};
  const schedule=teams.map((t,i)=>({h:t.team,a:'FCS'+i,d:'2026-11-21',f:1,hp:28,ap:7,w:12}));
  const weights=Object.fromEntries(['prior_rank','prior_sq','recent_margin','win_pct','sos','quality_wins','bad_losses','recent_win','recent_loss','recent_win_quality','recent_loss_badness','title_win','title_loss','power','games','title_margin','title_win_opponent','title_loss_opponent'].map(k=>[k,0]));
  Object.assign(weights,{prior_rank:1,title_margin:-.4,title_win:-.1,title_loss:.1});
  const model={version:3,intercept:0,weights,pod_head_to_head_bonus:0};
  const titles=confs.map((conf,i)=>({conf,h:'T'+i+'A',a:'T'+i+'B',winner:'T'+i+'A',margin:7}));
  const prepared=E.prepare({schedule,teams,poll,model});
  return {schedule,teams,poll,model,titles,prepared};
}
test('no invented weekly transition when no results follow the poll',()=>{
  const f=fixture(),r=C.scenarioTimeline(f);
  assert.deepEqual(r.order,f.poll.rankings.map(x=>x.team));
  assert.equal(r.transitions.length,0);
});
test('a pending regular-season result blocks the field until explicitly supplied',()=>{
  const f=fixture(),g={h:'T0A',a:'T1A',d:'2026-11-28',w:13,id:777};
  const p=E.prepare({...f,schedule:[...f.schedule,g]});
  assert.equal(p.missing.length,1);assert.throws(()=>E.evaluate({...f,prepared:p}));
  const chosen=E.prepare({...f,schedule:[...f.schedule,g],regular:{777:{winner:'T1A',margin:14}}});
  assert.equal(chosen.missing.length,0);assert.equal(chosen.games.at(-1).ap,14);
});
test('selects exactly twelve unique teams with all four champions and highest G6',()=>{
  const f=fixture(),r=E.evaluate(f);
  assert.equal(r.field.length,12);assert.equal(new Set(r.field.map(x=>x.team)).size,12);
  assert.deepEqual(r.field.map(x=>x.seed),Array.from({length:12},(_,i)=>i+1));
  for(const g of f.titles.slice(0,4))assert.ok(r.field.some(x=>x.team===g.winner));
  assert.ok(r.field.some(x=>x.team===r.g6));
  assert.deepEqual(r.field.map(x=>x.rank),r.field.map(x=>x.rank).slice().sort((a,b)=>a-b));
});
test('a low-ranked conference champion can displace an at-large without a protected seed',()=>{
  const f=fixture();
  const low='T3B',names=f.poll.rankings.map(x=>x.team).filter(t=>t!==low).concat(low);
  f.poll={...f.poll,rankings:names.map((team,i)=>({team,rank:i+1}))};
  f.prepared=E.prepare(f);
  const base=E.evaluate(f),titles=f.titles.map(g=>g.conf==='Big Ten'?{...g,winner:g.a}:g),r=E.evaluate({...f,titles});
  assert.ok(r.field.some(x=>x.team===titles[3].winner));
  assert.notDeepEqual(r.field.map(x=>x.team),base.field.map(x=>x.team));
});
test('G6 qualifier need not be a conference champion',()=>{
  const f=fixture(),order=f.poll.rankings.map(x=>x.team);
  const r=E.selectField(order,f.teams,f.titles.map(g=>({...g,winner:g.a})));
  assert.equal(r.g6,'T4A');assert.ok(r.field.some(x=>x.team==='T4A'));
});
test('margin sweeps cover both winners and the model cap without mutating inputs',()=>{
  const f=fixture(),before=JSON.stringify(f);
  const bs=E.bands({...f,conference:'SEC',team:'T0A',winner:'T0B'});
  assert.equal(bs[0].from,1);assert.equal(bs.at(-1).to,35);
  for(let i=1;i<bs.length;i++)assert.equal(bs[i].from,bs[i-1].to+1);
  assert.ok(bs.length>1);
  const r35=E.evaluate({...f,titles:f.titles.map(g=>g.conf==='SEC'?{...g,margin:35}:g)});
  const r70=E.evaluate({...f,titles:f.titles.map(g=>g.conf==='SEC'?{...g,margin:70}:g)});
  assert.deepEqual(r35.order,r70.order);assert.equal(JSON.stringify(f),before);
});
test('rejects ties, invalid margins, duplicate conferences and foreign participants',()=>{
  const f=fixture();
  for(const margin of [0,-1,1.5,71,NaN])assert.throws(()=>E.evaluate({...f,titles:f.titles.map((g,i)=>i?g:{...g,margin})}));
  assert.throws(()=>E.evaluate({...f,titles:f.titles.slice(0,4)}));
  assert.throws(()=>E.evaluate({...f,titles:f.titles.map((g,i)=>i?g:{...g,a:g.h})}));
  assert.throws(()=>E.evaluate({...f,titles:f.titles.map((g,i)=>i?g:{...g,h:'Idle4',winner:'Idle4',conf:'ACC'})}));
});
test('a weekly advance retains its own prior poll for the next transition',()=>{
  const f=fixture(),regular={h:'T0A',a:'T1A',d:'2026-11-28',w:13,f:1,hp:7,ap:21};
  const titles=f.titles.map(g=>({h:g.h,a:g.a,d:'2026-12-05',game_type:'CONF_CHAMP',f:1,hp:7,ap:0}));
  const all=C.scenarioTimeline({...f,schedule:[...f.schedule,regular,...titles]});
  const first=C.scenarioTimeline({...f,schedule:[...f.schedule,regular]});
  const second=C.scenarioTimeline({...f,schedule:[...f.schedule,regular,...titles],poll:first.poll});
  assert.deepEqual(all.order,second.order);assert.equal(all.transitions.length,2);
});
