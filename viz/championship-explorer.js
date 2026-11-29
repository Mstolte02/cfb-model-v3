/* Championship scenarios use the shared weekly committee transition model. */
(function(root){
  'use strict';
  const P4=['SEC','ACC','Big 12','Big Ten'];
  const G6=['American Athletic','Conference USA','Mid-American','Mountain West','Pac-12','Sun Belt'];
  const CONFS=[...P4,...G6];
  const MATCHUPS=[{conf:'SEC',h:'Georgia',a:'Texas'},{conf:'ACC',h:'Miami',a:'Wake Forest'},{conf:'Big 12',h:'Utah',a:'Texas Tech'},{conf:'Big Ten',h:'Indiana',a:'UCLA'}];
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
  function selectField(order,teams,titles,g6Qualifier=null){
    const conf=new Map(teams.map(t=>[t.team,t.conference]));
    const automatic=new Map();
    for(const c of P4) {
      const t=titles.find(g=>g.conf===c);
      if(!t||!conf.has(t.winner))throw new Error('All four Power 4 champions are required.');
      automatic.set(t.winner,c+' champion');
    }
    if(g6Qualifier && (!order.includes(g6Qualifier)||!G6.includes(conf.get(g6Qualifier))))throw new Error('Choose a Group of 6 team for the automatic bid.');
    const g6=g6Qualifier||order.find(t=>G6.includes(conf.get(t)));
    if(!g6)throw new Error('No Group of 6 team is available.');
    automatic.set(g6,'G6 qualifier');
    const selected=new Set(automatic.keys());
    if(order.slice(0,12).includes('Notre Dame'))selected.add('Notre Dame');
    for(const t of order){if(selected.size>=12)break;selected.add(t);}
    const field=order.filter(t=>selected.has(t)).map((team,i)=>({team,seed:i+1,rank:order.indexOf(team)+1,bid:automatic.get(team)||'At-large'}));
    return {field,out:order.filter(t=>!selected.has(t)).slice(0,5),g6};
  }
  function evaluate({prepared,teams,model,titles,g6Qualifier=null}){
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
    if(g6Qualifier){
      if(confs.size!==P4.length || !P4.every(c=>confs.has(c)))throw new Error('Choose all four Power 4 championship winners.');
    }else if(confs.size!==CONFS.length)throw new Error('Choose a G6 qualifier and all four championship winners.');
    const games=[...prepared.games,...titles.map(g=>result({h:g.h,a:g.a,d:'2026-12-05',w:15,n:1,game_type:'CONF_CHAMP'},g))];
    const projection=root.CommitteeWatch.scenarioTimeline({schedule:games,teams,poll:prepared.baseline.poll,model});
    return {...projection,...selectField(projection.order,teams,titles,g6Qualifier)};
  }
  const position=(r,team)=>{const row=r.field.find(x=>x.team===team);return row?'Seed '+row.seed+' · '+(row.seed<=4?'Bye':row.seed<=8?'Hosts':'Away'):'Out · ranked '+(r.order.indexOf(team)+1);};
  function bands({prepared,teams,model,titles,conference,team,winner,g6Qualifier=null}){
    const list=[];let last=null;
    for(let m=1;m<=35;m++){
      const r=evaluate({prepared,teams,model,g6Qualifier,titles:titles.map(g=>g.conf===conference?{...g,winner,margin:m}:g)});
      const label=position(r,team);
      if(last?.label===label)last.to=m;else {last={from:m,to:m,label};list.push(last);}
    }
    return list;
  }
  function mount(host,ctx){
    if(!ctx.committee||!ctx.model){host.innerHTML='<p class="ce-notice">Committee rankings and model are not available.</p>';return;}
    const teams=ctx.ratings.map(r=>({team:r.team,conference:ctx.meta[r.team]?.conference,rating:r.power??0}));
    const regular={},forecast=[];
    for(const g of ctx.schedule.filter(g=>g.st!=='postseason'&&!isTitle(g)&&day(g)<='2026-12-06'&&!final(g))){
      const p=ctx.predict(g.h,g.a,g.n?'N':'A');
      if(p){const pick={winner:p.pA>=.5?g.h:g.a,margin:Math.max(1,Math.min(70,Math.round(Math.abs(p.margin))))};regular[key(g)]=pick;forecast.push({...g,...pick});}
    }
    const prepared=prepare({schedule:ctx.schedule,teams,poll:ctx.committee,model:ctx.model,regular});
    if(prepared.missing.length){host.innerHTML='<p class="ce-notice">Waiting for saved results or model predictions for '+prepared.missing.length+' remaining regular-season games.</p>';return;}
    let choices={},g6Qualifier='',focus='Texas',branch='SEC';
    const defaults=()=>Object.fromEntries(MATCHUPS.map(g=>{const p=ctx.predict(g.h,g.a,'N');return [g.conf,{...g,winner:null,margin:Math.max(1,Math.min(70,Math.round(Math.abs(p?.margin||1))))}];}));
    choices=defaults();
    const options=(values,v,placeholder='Choose a team')=>'<option value="">'+placeholder+'</option>'+values.map(t=>'<option '+(t===v?'selected ':'')+'value="'+esc(t)+'">'+esc(t)+'</option>').join('');
    const emblem=t=>ctx.crestOf?'<img class="ce-logo" src="'+esc(ctx.crestOf(t).mark)+'" alt="">':'';
    const titles=()=>P4.map(c=>({...choices[c]}));
    const input=()=>({prepared,teams,model:ctx.model,titles:titles(),g6Qualifier});
    function titleCard(g){
      return '<article class="ce-card"><h3>'+esc(g.conf)+'</h3><p class="ce-matchup-label">'+esc(g.h)+' vs '+esc(g.a)+'</p><svg class="ce-fork" viewBox="0 0 320 40" aria-hidden="true"><path d="M160 0 V12 M80 40 V26 Q80 16 90 16 H230 Q240 16 240 26 V40" /></svg><div class="ce-winners" role="group" aria-label="'+esc(g.conf)+' winner">'+[g.h,g.a].map(t=>'<button type="button" data-ce-conf="'+esc(g.conf)+'" data-ce-winner="'+esc(t)+'" aria-pressed="'+(g.winner===t)+'">'+emblem(t)+esc(t)+'</button>').join('')+'</div><label class="ce-margin">Winning margin <output id="ce-margin-'+P4.indexOf(g.conf)+'">'+g.margin+'</output><input type="range" min="1" max="70" step="1" value="'+g.margin+'" data-ce-conf="'+esc(g.conf)+'" data-ce-margin aria-label="'+esc(g.conf)+' winning margin"></label></article>';
    }
    function seedList(r){return '<ol class="ce-seeds">'+r.field.map(x=>'<li class="'+(x.seed<=4?'ce-bye':'')+'"><b>'+x.seed+'</b>'+emblem(x.team)+'<span>'+esc(x.team)+'<small>Committee #'+x.rank+' · '+esc(x.bid)+'</small></span><strong>'+(x.seed<=4?'BYE':x.seed<=8?'HOSTS':'AWAY')+'</strong></li>').join('')+'</ol>';}
    function draw(){
      const g6Teams=prepared.baseline.order.filter(t=>G6.includes(ctx.meta[t]?.conference));
      host.innerHTML='<div class="ce-head"><span class="eyebrow">The championship decision tree</span><h2>Four games. Twelve seeds.</h2><p>Pick the four championship winners, adjust their margins and choose the G6 qualifier. The model decides the remaining bids and seeding.</p></div><div class="ce-toolbar"><label>G6 qualifier<select data-ce-g6 aria-label="G6 qualifier">'+options(g6Teams,g6Qualifier,'Choose G6 qualifier')+'</select></label><button type="button" data-ce-action="model">Use model picks</button><button type="button" data-ce-action="reset">Reset picks</button></div><div class="ce-cards">'+P4.map(c=>titleCard(choices[c])).join('')+'</div><p class="ce-notice">No protected teams or seeds. Margins start at the matchup model’s projection; adjust them freely. The G6 choice sets the automatic qualifier, not its seed, and does not invent a championship score.</p><details class="ce-panel"><summary>Starting results and model inputs</summary><p>Starting poll: '+esc(ctx.committee.released)+'. Saved finals are locked. '+forecast.length+' unfinished regular-season games use model predictions. Other conference championship results are not simulated in this simplified scenario.</p>'+forecast.map(g=>'<p>'+esc(g.winner)+' by '+g.margin+' · '+esc(g.a)+' at '+esc(g.h)+'</p>').join('')+'</details><div data-ce-results aria-live="polite"></div><section class="ce-panel"><h3>Where does a seed change?</h3><p>Compare both winners and every margin, holding your other picks fixed. The margin effect caps at 35 points.</p><div class="ce-participants"><label>Follow a team<select data-ce-focus>'+options(teams.map(t=>t.team).sort(),focus)+'</select></label><label>Branch game<select data-ce-branch>'+options(P4,branch,'Choose conference')+'</select></label></div><button type="button" data-ce-action="thresholds">Calculate both branches</button><div data-ce-thresholds></div></section>';
      renderResults();
    }
    function renderResults(){
      const node=host.querySelector('[data-ce-results]');
      host.querySelector('[data-ce-thresholds]').innerHTML='';
      const remaining=P4.filter(c=>!choices[c].winner).length;
      if(!g6Qualifier||remaining){node.innerHTML='<p class="ce-notice">'+(g6Qualifier?'':'Choose a G6 qualifier. ')+(remaining?'Pick '+remaining+' more championship winner'+(remaining===1?'':'s')+'.':'')+'</p>';return;}
      try{
        const r=evaluate(input());
        node.innerHTML='<div class="ce-result-grid"><section><h3>Selected field</h3>'+seedList(r)+'</section><section><h3>First round</h3><div class="ce-matchups">'+[[5,12],[6,11],[7,10],[8,9]].map(([h,a])=>'<article><span>'+a+' '+esc(r.field[a-1].team)+'</span><small>at</small><b>'+h+' '+esc(r.field[h-1].team)+'</b></article>').join('')+'</div><h3>First five out</h3><p>'+r.out.map(t=>'#'+(r.order.indexOf(t)+1)+' '+esc(t)).join(' · ')+'</p></section></div>';
      }catch(e){node.innerHTML='<p role="alert">'+esc(e.message)+'</p>';}
    }
    host.addEventListener('click',e=>{
      const b=e.target.closest('button');if(!b)return;
      if(b.dataset.ceWinner){choices[b.dataset.ceConf].winner=b.dataset.ceWinner;draw();return;}
      if(b.dataset.ceAction==='reset'){choices=defaults();g6Qualifier='';draw();}
      if(b.dataset.ceAction==='model'){
        for(const g of Object.values(choices)){const p=ctx.predict(g.h,g.a,'N');if(p){g.winner=p.pA>=.5?g.h:g.a;g.margin=Math.max(1,Math.min(70,Math.round(Math.abs(p.margin))));}}
        g6Qualifier=prepared.baseline.order.find(t=>G6.includes(ctx.meta[t]?.conference));draw();
      }
      if(b.dataset.ceAction==='thresholds'){
        const target=host.querySelector('[data-ce-thresholds]');
        try{
          if(!g6Qualifier)throw new Error('Choose a G6 qualifier first.');
          evaluate(input());const g=choices[branch];
          target.innerHTML='<p><b>'+esc(focus)+'</b> · '+esc(branch)+' · all other picks fixed</p><svg class="ce-fork" viewBox="0 0 320 40" aria-hidden="true"><path d="M160 0 V12 M80 40 V26 Q80 16 90 16 H230 Q240 16 240 26 V40" /></svg><div class="ce-branches">'+[g.h,g.a].map(winner=>'<article><h4>'+esc(winner)+' wins</h4>'+bands({...input(),conference:branch,team:focus,winner}).map(b=>'<p><b>'+(b.to===35?(b.from===35?'35+':b.from+'–35+'):(b.from===b.to?b.from:b.from+'–'+b.to))+' points</b><span>'+esc(b.label)+'</span></p>').join('')+'</article>').join('')+'</div>';
        }catch(err){target.innerHTML='<p role="alert">'+esc(err.message)+'</p>';}
      }
    });
    host.addEventListener('change',e=>{
      const el=e.target,d=el.dataset;
      if(d.ceG6!==undefined){g6Qualifier=el.value;renderResults();}
      if(d.ceFocus!==undefined){focus=el.value;host.querySelector('[data-ce-thresholds]').innerHTML='';}
      if(d.ceBranch!==undefined){branch=el.value;host.querySelector('[data-ce-thresholds]').innerHTML='';}
      if(d.ceMargin!==undefined){choices[d.ceConf].margin=Number(el.value);renderResults();}
    });
    host.addEventListener('input',e=>{if(e.target.dataset.ceMargin!==undefined)host.querySelector('#ce-margin-'+P4.indexOf(e.target.dataset.ceConf)).textContent=e.target.value;});
    draw();
  }
  const api={prepare,evaluate,selectField,bands,position,mount,key,CONFS,MATCHUPS};
  root.ChampionshipExplorer=api;if(typeof module!=='undefined')module.exports=api;
})(typeof window!=='undefined'?window:globalThis);
