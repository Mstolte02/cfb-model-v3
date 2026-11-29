/* Championship scenarios use the shared weekly committee transition model. */
(function(root){
  'use strict';
  const P4=['SEC','ACC','Big 12','Big Ten'];
  const G6=['American Athletic','Conference USA','Mid-American','Mountain West','Pac-12','Sun Belt'];
  const CONFS=[...P4,...G6];
  const day=g=>String(g.d||'').slice(0,10);
  const final=g=>Boolean(g.f)&&Number.isFinite(g.hp)&&Number.isFinite(g.ap)&&g.hp!==g.ap;
  const key=g=>String(g.id||[g.h,g.a,g.d].join('|'));
  const margin=n=>{n=Number(n);if(!Number.isInteger(n)||n<1||n>70)throw new Error('Margins must be whole numbers from 1 to 70.');return n;};
  const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const isTitle=g=>root.CommitteeWatch.isTitle(g);
  function result(g,pick){
    if(!pick||![g.h,g.a].includes(pick.winner))throw new Error('Choose a winner for '+g.a+' at '+g.h+'.');
    const m=margin(pick.margin);
    return {...g,f:1,hp:pick.winner===g.h?m:0,ap:pick.winner===g.a?m:0};
  }
  function prepare({schedule,teams,poll,model,regular={}}){
    const pending=schedule.filter(g=>g.st!=='postseason'&&!isTitle(g)&&day(g)<='2026-12-06'&&!final(g));
    const missing=pending.filter(g=>!regular[key(g)]);
    if(missing.length)return {missing,pending};
    const games=schedule.filter(g=>g.st!=='postseason'&&!isTitle(g)&&day(g)<='2026-12-06').map(g=>final(g)?{...g}:result(g,regular[key(g)]));
    const baseline=root.CommitteeWatch.scenarioTimeline({schedule:games,teams,poll,model});
    return {games,baseline,missing:[],pending};
  }
  function selectField(order,teams,titles){
    const conf=new Map(teams.map(t=>[t.team,t.conference]));
    const automatic=new Map();
    for(const c of P4) {
      const t=titles.find(g=>g.conf===c);
      if(!t||!conf.has(t.winner))throw new Error('All four Power 4 champions are required.');
      automatic.set(t.winner,c+' champion');
    }
    const g6=order.find(t=>G6.includes(conf.get(t)));
    if(!g6)throw new Error('No Group of 6 team is available.');
    automatic.set(g6,'G6 qualifier');
    const selected=new Set(automatic.keys());
    if(order.slice(0,12).includes('Notre Dame'))selected.add('Notre Dame');
    for(const t of order){if(selected.size>=12)break;selected.add(t);}
    const field=order.filter(t=>selected.has(t)).map((team,i)=>({team,seed:i+1,rank:order.indexOf(team)+1,bid:automatic.get(team)||'At-large'}));
    return {field,out:order.filter(t=>!selected.has(t)).slice(0,5),g6};
  }
  function evaluate({prepared,teams,model,titles}){
    if(!prepared?.baseline)throw new Error('Resolve the regular season first.');
    const used=new Set(),confs=new Set();
    for(const g of titles){
      if(!CONFS.includes(g.conf)||confs.has(g.conf))throw new Error('Choose one championship per conference.');
      confs.add(g.conf);
      if(g.h===g.a||![g.h,g.a].includes(g.winner))throw new Error('Choose two different participants and a winner.');
      for(const t of [g.h,g.a]){
        if(used.has(t)||!teams.some(x=>x.team===t&&x.conference===g.conf))throw new Error('Championship participants must belong to their conference.');
        used.add(t);
      }
      margin(g.margin);
    }
    if(confs.size!==CONFS.length)throw new Error('Resolve all conference championships so G6 selection is modeled too.');
    const games=[...prepared.games,...titles.map(g=>result({h:g.h,a:g.a,d:'2026-12-05',w:15,n:1,game_type:'CONF_CHAMP'},g))];
    const projection=root.CommitteeWatch.scenarioTimeline({schedule:games,teams,poll:prepared.baseline.poll,model});
    return {...projection,...selectField(projection.order,teams,titles)};
  }
  const position=(r,team)=>{const row=r.field.find(x=>x.team===team);return row?'Seed '+row.seed+' · '+(row.seed<=4?'Bye':row.seed<=8?'Hosts':'Away'):'Out · ranked '+(r.order.indexOf(team)+1);};
  function bands({prepared,teams,model,titles,conference,team,winner}){
    const list=[];let last=null;
    for(let m=1;m<=35;m++){
      const r=evaluate({prepared,teams,model,titles:titles.map(g=>g.conf===conference?{...g,winner,margin:m}:g)});
      const label=position(r,team);
      if(last?.label===label)last.to=m;else {last={from:m,to:m,label};list.push(last);}
    }
    return list;
  }
  function mount(host,ctx){
    if(!ctx.committee||!ctx.model){host.innerHTML='<p class="ce-notice">Committee rankings and model are not available.</p>';return;}
    const teams=ctx.ratings.map(r=>({team:r.team,conference:ctx.meta[r.team]?.conference,rating:r.power??0}));
    const regular={},choices={};let prepared,focus=ctx.committee.rankings[0].team,branch=P4[0];
    const members=c=>teams.filter(t=>t.conference===c).map(t=>t.team).sort();
    const base=()=>({schedule:ctx.schedule,teams,poll:ctx.committee,model:ctx.model,regular});
    const options=(values,v,placeholder='Choose a team')=>'<option value="">'+placeholder+'</option>'+values.map(t=>'<option '+(t===v?'selected ':'')+'value="'+esc(t)+'">'+esc(t)+'</option>').join('');
    const emblem=t=>t&&ctx.crestOf?'<img class="ce-logo" src="'+esc(ctx.crestOf(t).mark)+'" alt="">':'';
    function seedList(r){return '<ol class="ce-seeds">'+r.field.map(x=>'<li class="'+(x.seed<=4?'ce-bye':'')+'"><b>'+x.seed+'</b>'+emblem(x.team)+'<span>'+esc(x.team)+'<small>Committee #'+x.rank+' · '+esc(x.bid)+'</small></span><strong>'+(x.seed<=4?'BYE':x.seed<=8?'HOSTS':'AWAY')+'</strong></li>').join('')+'</ol>';}
    function regularHTML(){
      const pending=ctx.schedule.filter(g=>g.st!=='postseason'&&!isTitle(g)&&day(g)<='2026-12-06'&&!final(g));
      return '<details '+(pending.some(g=>!regular[key(g)])?'open':'')+' class="ce-panel"><summary>Regular season · '+pending.filter(g=>regular[key(g)]).length+' / '+pending.length+' unresolved results selected</summary><p>Saved finals are locked. Select results below or explicitly fill them with the matchup model. These choices apply only to this explorer.</p><button type="button" data-ce-action="regular-model">Fill remaining with model predictions</button><div class="ce-regular">'+pending.map(g=>'<label>'+esc(g.a)+' at '+esc(g.h)+'<select data-ce-regular="'+esc(key(g))+'">'+options([g.h,g.a],regular[key(g)]?.winner,'Choose winner')+'</select><span>Winning margin <input type="number" min="1" max="70" step="1" value="'+(regular[key(g)]?.margin||7)+'" data-ce-reg-margin="'+esc(key(g))+'" aria-label="'+esc(g.a+' at '+g.h+' winning margin')+'"></span></label>').join('')+'</div></details>';
    }
    function titleCard(c){
      const g=choices[c]||{},opts=members(c);
      return '<article class="ce-card"><h3>'+esc(c)+'</h3><div class="ce-participants"><label>Team A<select data-ce-conf="'+esc(c)+'" data-ce-part="h">'+options(opts,g.h)+'</select></label><label>Team B<select data-ce-conf="'+esc(c)+'" data-ce-part="a">'+options(opts,g.a)+'</select></label></div><svg class="ce-fork" viewBox="0 0 320 40" aria-hidden="true"><path d="M160 0 V12 M80 40 V26 Q80 16 90 16 H230 Q240 16 240 26 V40" /></svg><div class="ce-winners" role="group" aria-label="'+esc(c)+' winner">'+[g.h,g.a].map(t=>'<button type="button" data-ce-conf="'+esc(c)+'" data-ce-winner="'+esc(t||'')+'" aria-pressed="'+Boolean(t&&g.winner===t)+'" '+(!t?'disabled':'')+'>'+emblem(t)+esc(t||'Select participant')+'</button>').join('')+'</div><label class="ce-margin">Winning margin <output id="ce-margin-'+CONFS.indexOf(c)+'">'+(g.margin||7)+'</output><input type="range" min="1" max="70" step="1" value="'+(g.margin||7)+'" data-ce-conf="'+esc(c)+'" data-ce-margin aria-label="'+esc(c)+' winning margin"></label></article>';
    }
    function draw(){
      try {prepared=prepare(base());}catch(e){host.innerHTML='<p role="alert">'+esc(e.message)+'</p>';return;}
      host.innerHTML='<div class="ce-head"><span class="eyebrow">The championship decision tree</span><h2>Every result changes the bracket.</h2><p>Select championship winners and margins. The committee model ranks the full field, awards automatic bids and fills the remaining spots.</p><button type="button" data-ce-action="reset">Reset all choices</button></div><p class="ce-notice">Starting poll: '+esc(ctx.committee.released)+' · games through '+esc(ctx.committee.games_through)+'. Saved schedule finals only; live scores are not fetched here. No team or seed is protected.</p>'+regularHTML()+'<div class="ce-toolbar"><button type="button" data-ce-action="model" '+(prepared.missing.length?'disabled':'')+'>Fill championship projections</button><span>Projected matchups use conference record, head-to-head and power as a fallback. Verify tiebreakers; every matchup is editable.</span></div><div class="ce-cards">'+P4.map(titleCard).join('')+'</div><details class="ce-panel"><summary>Group of 6 championships · affects the automatic qualifier</summary><div class="ce-cards">'+G6.map(titleCard).join('')+'</div></details><p>Margins above 35 points share the model’s capped margin effect. All selected margins remain visible.</p><div data-ce-results aria-live="polite"></div><section class="ce-panel"><h3>Where does a seed change?</h3><p>Both branches below vary one game’s winner and margin. Every other selected result stays fixed.</p><div class="ce-participants"><label>Follow a team<select data-ce-focus>'+options(teams.map(t=>t.team).sort(),focus)+'</select></label><label>Branch game<select data-ce-branch>'+options(CONFS,branch,'Choose conference')+'</select></label></div><button type="button" data-ce-action="thresholds">Calculate both branches</button><div data-ce-thresholds></div></section>';
      renderResults();
    }
    function validTitles(){return CONFS.map(c=>({conf:c,...choices[c]}));}
    function renderResults(){
      const node=host.querySelector('[data-ce-results]');
      if(prepared.missing.length){node.innerHTML='<p class="ce-notice">Select '+prepared.missing.length+' remaining regular-season results to calculate the field.</p>';return;}
      try{
        const r=evaluate({prepared,teams,model:ctx.model,titles:validTitles()});
        const games=[[5,12],[6,11],[7,10],[8,9]];
        node.innerHTML='<div class="ce-result-grid"><section><h3>Selected field</h3>'+seedList(r)+'</section><section><h3>First round</h3><div class="ce-matchups">'+games.map(([h,a])=>'<article><span>'+a+' '+esc(r.field[a-1].team)+'</span><small>at</small><b>'+h+' '+esc(r.field[h-1].team)+'</b></article>').join('')+'</div><h3>First five out</h3><p>'+r.out.map(t=>'#'+(r.order.indexOf(t)+1)+' '+esc(t)).join(' · ')+'</p><p class="ce-notice">G6 bid: '+esc(r.g6)+'. The highest-ranked G6 team qualifies, whether or not it wins its conference.</p></section></div>';
      }catch(e){node.innerHTML='<p class="ce-notice">'+esc(e.message)+'</p>';}
      const threshold=host.querySelector('[data-ce-thresholds]');if(threshold)threshold.innerHTML='';
    }
    function suggest(){
      const regularPicks={};
      for(const g of prepared.games)regularPicks[root.ScenarioLab.key(g)]=g.hp>g.ap?g.h:g.a;
      const proposed=root.ScenarioLab.evaluate({schedule:prepared.games,meta:ctx.meta,ratings:ctx.ratings,picks:regularPicks}).titleGames;
      for(const c of CONFS){
        if(choices[c]?.winner)continue;
        const scheduled=ctx.schedule.find(g=>isTitle(g)&&ctx.meta[g.h]?.conference===c&&ctx.meta[g.a]?.conference===c);
        const g=scheduled||proposed.find(g=>g.conf===c);
        if(!g)continue;
        const p=ctx.predict(g.h,g.a,'N'),m=Math.max(1,Math.min(70,Math.round(Math.abs(p?.margin||1))));
        choices[c]={h:g.h,a:g.a,winner:final(g)?(g.hp>g.ap?g.h:g.a):(p?.pA>=.5?g.h:g.a),margin:final(g)?Math.abs(g.hp-g.ap):m};
      }
    }
    host.addEventListener('click',e=>{
      const b=e.target.closest('button');if(!b)return;
      if(b.dataset.ceWinner){const c=b.dataset.ceConf;choices[c]={...choices[c],winner:b.dataset.ceWinner};draw();return;}
      const action=b.dataset.ceAction;
      if(action==='reset'){for(const k of Object.keys(regular))delete regular[k];for(const k of Object.keys(choices))delete choices[k];draw();}
      if(action==='regular-model'){
        for(const g of ctx.schedule.filter(g=>g.st!=='postseason'&&!isTitle(g)&&day(g)<='2026-12-06'&&!final(g))){
          if(regular[key(g)])continue;
          const p=ctx.predict(g.h,g.a,g.n?'N':'A');
          if(p)regular[key(g)]={winner:p.pA>=.5?g.h:g.a,margin:Math.max(1,Math.min(70,Math.round(Math.abs(p.margin))))};
        }draw();
      }
      if(action==='model'){suggest();draw();}
      if(action==='thresholds'){
        const target=host.querySelector('[data-ce-thresholds]');
        try {
          const titles=validTitles();evaluate({prepared,teams,model:ctx.model,titles});
          const g=titles.find(t=>t.conf===branch);
          target.innerHTML='<p><b>'+esc(focus)+'</b> · '+esc(branch)+' · all other game results fixed</p><svg class="ce-fork" viewBox="0 0 320 40" aria-hidden="true"><path d="M160 0 V12 M80 40 V26 Q80 16 90 16 H230 Q240 16 240 26 V40" /></svg><div class="ce-branches">'+[g.h,g.a].map(winner=>'<article><h4>'+esc(winner)+' wins</h4>'+bands({prepared,teams,model:ctx.model,titles,conference:branch,team:focus,winner}).map(b=>'<p><b>'+(b.to===35?(b.from===35?'35+':b.from+'–35+'):(b.from===b.to?b.from:b.from+'–'+b.to))+' points</b><span>'+esc(b.label)+'</span></p>').join('')+'</article>').join('')+'</div>';
        }catch(err){target.innerHTML='<p role="alert">'+esc(err.message)+'</p>';}
      }
    });
    host.addEventListener('change',e=>{
      const el=e.target,d=el.dataset;
      if(d.ceFocus!==undefined){focus=el.value;host.querySelector('[data-ce-thresholds]').innerHTML='';return;}
      if(d.ceBranch!==undefined){branch=el.value;host.querySelector('[data-ce-thresholds]').innerHTML='';return;}
      if(d.ceRegular){if(el.value)regular[d.ceRegular]={winner:el.value,margin:regular[d.ceRegular]?.margin||7};else delete regular[d.ceRegular];draw();return;}
      if(d.ceRegMargin){if(regular[d.ceRegMargin])regular[d.ceRegMargin].margin=Number(el.value);draw();return;}
      if(d.cePart){const c=d.ceConf;choices[c]={...choices[c],[d.cePart]:el.value,winner:null,margin:choices[c]?.margin||7};draw();return;}
      if(d.ceMargin!==undefined){choices[d.ceConf]={...choices[d.ceConf],margin:Number(el.value)};renderResults();}
    });
    host.addEventListener('input',e=>{if(e.target.dataset.ceMargin!==undefined){const i=CONFS.indexOf(e.target.dataset.ceConf);host.querySelector('#ce-margin-'+i).textContent=e.target.value;}});
    draw();
  }
  const api={prepare,evaluate,selectField,bands,position,mount,key,CONFS};
  root.ChampionshipExplorer=api;if(typeof module!=='undefined')module.exports=api;
})(typeof window!=='undefined'?window:globalThis);
