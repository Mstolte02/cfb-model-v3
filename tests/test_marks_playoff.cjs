const assert=require('node:assert/strict');
const {selectField,comparison}=require('../viz/marks-playoff.js');
const {deserving}=require('../viz/ranking-history.js');
const rows=Array.from({length:30},(_,i)=>({team:`T${i+1}`,rank:i+1,score:100-i}));
const meta=Object.fromEntries(rows.map(r=>[r.team,{conference:'SEC'}]));
meta.T1.conference='ACC';meta.T2.conference='Big Ten';meta.T20.conference='Big 12';meta.T25.conference='Mountain West';
let f=selectField(rows,meta);
assert.equal(f.field.length,12);assert.equal(new Set(f.field.map(r=>r.team)).size,12);
assert.equal(f.field[10].team,'T20');assert.equal(f.field[11].team,'T25');
assert.deepEqual(f.field.slice(0,4).map(r=>r.team),['T1','T2','T3','T4']);
assert.equal(f.out[0].team,'T11');
// An actual conference champion overrides the résumé leader, and can displace a Top 12 team.
f=selectField(rows,meta,{SEC:'T29'});assert(f.field.some(r=>r.team==='T29'&&r.bid==='SEC champion'));assert.equal(f.field.length,12);
const nd=rows.map(r=>({...r,team:r.team==='T10'?'Notre Dame':r.team}));
assert(selectField(nd,{...meta,'Notre Dame':{conference:'FBS Independents'}}).field.some(r=>r.team==='Notre Dame'));
assert(selectField(rows,{...meta,T20:{conference:'SEC'}}).error);
assert.deepEqual(comparison(rows,{rankings:[{team:'T1',rank:3},{team:'T2',rank:1}]}).slice(0,3).map(r=>r.delta),[-2,1,null]);
// Run the actual résumé model and field against the committed live snapshot.
const schedule=require('../viz/data/schedule.json'),teams=require('../viz/data/teams.json');
const ratings=require('../viz/data/ratings.json'),model=require('../viz/data/deserving-model.json');
const live=deserving(schedule,teams,ratings.teams.map(r=>r.team),model);
const liveField=selectField(live,teams);assert.equal(liveField.field.length,12);assert.equal(liveField.error,null);
console.log('Mark playoff selection passed: P4/G6 inclusion, straight byes, champion override, Notre Dame, missing data, comparison signs and live field');
const {projectedHTML}=require('../viz/marks-playoff.js');
const seeds=Array.from({length:12},(_,i)=>`Team ${i+1}`);
const projected=projectedHTML({games:Array.from({length:11},()=>({top:seeds[0],bottom:seeds[1],p:.67,winner:seeds[0]})),seeds,
  teams:seeds.map((team,i)=>({team,current_cfp_rank:i+1,playoff:.7,champ:.1,avg_wins:10,avg_losses:2})),autoBids:[seeds[0]],season:2026,
  anchor:{released:'2026-11-03'},preseason:false,esc:s=>String(s),crestOf:()=>({mark:'logo.png',plate:'#123456'}),meta:{}});
assert(projected.includes('PROJECTED PLAYOFF'));assert(projected.includes('PROJECTED CHAMPION'));
assert(projected.includes('Starting from CFP rankings · 2026-11-03'));
assert(projected.includes('67%'));assert(projected.includes('33%'));assert(projected.includes('CFP #1'));
assert(projected.includes('ALL MATCHUPS ARE PROJECTED'));
const official=require('../viz/data/playoff_current.json');
const fixed=projectedHTML({games:official.bracket.games,seeds:official.bracket.seeds,teams:official.teams,
  autoBids:official.bracket.auto_bids,season:2026,anchor:official.committee_anchor,
  official:true,esc:s=>String(s),crestOf:()=>({mark:'logo.png',plate:'#123456'}),meta:{}});
assert(fixed.includes('OFFICIAL FIELD'));
assert(fixed.includes('The official field and seeds are locked'));
assert(!fixed.includes('PROJECTED FIELD'));
assert(!fixed.includes('The projected bracket uses average final committee points'));
assert(!fixed.split('<aside class="mp-field">')[1].split('</aside>')[0].includes('data-team="Boise State"'));
