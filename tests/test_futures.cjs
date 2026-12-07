const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const F=require('../viz/futures.js');
const read=n=>JSON.parse(fs.readFileSync(require.resolve(`../viz/data/${n}.json`),'utf8'));
const input={odds:read('odds'),preseason:read('playoff_preseason'),model:read('model_v4'),
  schedule:read('schedule'),championshipWeekend:read('championship_weekend'),
  bracket:read('cfp_bracket_2026'),futuresPreseason:read('futures_preseason'),players:read('players')};
test('preseason futures settle official CFP, confirmed titles, and regular-season totals',()=>{
  const data=F.evaluate(input);
  const cfp=data.make_cfp.FanDuel;
  assert.equal(cfp.find(r=>r.team==='Georgia').result,'Won');
  assert.equal(cfp.find(r=>r.team==='Ohio State').result,'Lost');
  const titles=data.conference_title.DraftKings;
  assert.equal(titles.find(r=>r.team==='Miami').result,'Lost');
  assert.equal(titles.find(r=>r.team==='Utah').result,'Won');
  const wins=data.win_totals.BetMGM;
  assert.equal(wins.find(r=>r.team==='Notre Dame').actualWins,11);
  assert.equal(wins.find(r=>r.team==='Army')?.result??'Pending','Pending');
  assert(data.heisman.BetMGM.every(r=>r.result==='Pending'&&!r.flag&&r.index>=20&&r.index<=100));
  assert(data.national_title.BetMGM.every(r=>r.result==='Pending'&&!r.flag));
});
test('profit and ROI use only settled flagged tickets and return pushes',()=>{
  const s=F.summary([
    {flag:true,result:'Won',profitUnits:1.5},
    {flag:true,result:'Lost',profitUnits:-1},
    {flag:true,result:'Push',profitUnits:0},
    {flag:true,result:'Pending',profitUnits:null},
    {flag:false,result:'Won',profitUnits:null}
  ]);
  assert.deepEqual(s,{flagged:4,settled:3,pending:1,won:1,lost:1,pushes:1,profit:25,roi:.25,risked:100});
});
test('Most Deserving includes ten confirmed title games but excludes future CFP results',()=>{
  const source=fs.readFileSync(require.resolve('../viz/app.js'),'utf8');
  const block=source.slice(source.indexOf('  const deservingSchedule = schedule.concat('),
    source.indexOf('  // The board and résumé lab use the same complete results snapshot.'));
  const ctx=vm.createContext({schedule:input.schedule,championshipWeekend:input.championshipWeekend,
    ratings:{season:2026}});
  vm.runInContext(block+'\nthis.games=deservingSchedule;',ctx);
  const extra=ctx.games.slice(input.schedule.length);
  assert.equal(extra.length,10);
  assert(extra.every(g=>g.marginOnly&&g.st==='conference'&&g.hp-g.ap!==0));
  const R=require('../viz/ranking-history.js'),names=read('ratings').teams.map(t=>t.team);
  const rows=R.deserving(ctx.games,{},names,read('deserving-model'));
  assert.equal(rows.find(r=>r.team==='Utah').wins,12); // Idaho is FCS.
});
