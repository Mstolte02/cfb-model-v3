/* Frozen preseason futures, graded against confirmed 2026 results. */
(function(root) {
  'use strict';
  const labels={national_title:'National title',make_cfp:'Make CFP',conference_title:'Conference title',win_totals:'Win totals',heisman:'Heisman'};
  const sourceKeys={national_title:{BetMGM:'betmgm_title',FanDuel:'fanduel_title'},make_cfp:{FanDuel:'fanduel_cfp'},conference_title:{DraftKings:'draftkings_conference'},win_totals:{BetMGM:'betmgm_wins'},heisman:{BetMGM:'betmgm_heisman'}};
  const implied=odds=>odds<0?-odds/(-odds+100):100/(odds+100);
  const profit=odds=>odds>0?odds/100:100/-odds;
  const priced=odds=>`${odds>0?'+':''}${odds}`;
  const pct=(n,d=1)=>`${(n*100).toFixed(d)}%`;
  const money=n=>`${n<0?'−':''}$${Math.abs(n).toFixed(2)}`;
  const sigmoid=z=>1/(1+Math.exp(-z));

  function winDistribution(team,schedule,model) {
    const rating=model.dynamic?.preseason_ratings||{},hfa=model.logistic?.hfa||0;
    let dist=[1];
    for(const g of schedule) {
      if(g.h!==team&&g.a!==team)continue;
      const rh=rating[g.h],ra=rating[g.a];
      const homeP=Number.isFinite(rh)&&Number.isFinite(ra)?sigmoid(rh-ra+(g.n?0:hfa)):null;
      const p=homeP==null?(Number.isFinite(rating[team]) ? .95 : .05):g.h===team?homeP:1-homeP;
      const next=Array(dist.length+1).fill(0);
      dist.forEach((v,i)=>{next[i]+=v*(1-p);next[i+1]+=v*p;});
      dist=next;
    }
    return dist;
  }

  function evaluate(input) {
    const {odds,preseason,model,schedule,championshipWeekend,bracket,futuresPreseason,players}=input;
    const sim=new Map((preseason?.teams||[]).map(t=>[t.team,t]));
    const winners=new Map();
    if(championshipWeekend?.season===odds.season)for(const g of championshipWeekend.games||[]) {
      if(Number.isFinite(g.result)&&g.result!==0)winners.set(g.conference,g.result>0?g.home_team:g.away_team);
    }
    const field=bracket?.season===odds.season&&bracket?.released?new Set(bracket.seeds):null;
    const results=new Map();
    for(const g of schedule)for(const t of [g.h,g.a]) {
      if(!results.has(t))results.set(t,{wins:0,total:0,completed:0});
      const r=results.get(t);r.total++;
      if(g.f&&Number.isFinite(g.hp)&&Number.isFinite(g.ap)) {
        r.completed++;
        if((t===g.h?g.hp>g.ap:g.ap>g.hp))r.wins++;
      }
    }
    const output={};
    for(const [market,books] of Object.entries(odds.markets||{})) {
      output[market]={};
      for(const [book,quotes] of Object.entries(books)) {
        const evaluated=quotes.map(row=>{
          const r={...row,market,book,selection:null,modelP:null,marketP:null,edge:null,flag:false,result:'Pending',profitUnits:null};
          if(market==='heisman') {
            const frozen=futuresPreseason?.heisman_war||{};
            const roster=players?.[row.team]?.players||[];
            const player=roster.find(p=>p.n===row.player);
            const war=frozen[`${row.team}|${row.player}`]??player?.raw??0;
            const s=sim.get(row.team)||{};
            r.index=1.65*war+.75*((s.avg_wins||6)/12)+.55*(s.playoff||0)+.35*(s.champ||0)+({QB:.55,WR:.20,RB:.12,TE:-.08}[row.position]||0);
            return r;
          }
          if(market==='win_totals') {
            const dist=winDistribution(row.team,schedule,model);
            const overP=dist.reduce((sum,p,w)=>sum+(w>row.line?p:0),0);
            const expected=dist.reduce((sum,p,w)=>sum+w*p,0);
            const overMarket=implied(row.over)/(implied(row.over)+implied(row.under));
            const over=overP>=overMarket;
            r.selection=`${over?'Over':'Under'} ${row.line}`;
            r.odds=over?row.over:row.under;
            r.modelP=over?overP:1-overP;
            r.marketP=over?overMarket:1-overMarket;
            r.edge=r.modelP-r.marketP;
            r.expectedWins=expected;
            r.flag=r.modelP>.5&&r.edge>=.20&&Math.abs(expected-row.line)>=.5;
            const actual=results.get(row.team);
            if(actual&&actual.total===actual.completed&&actual.total>0) {
              r.actualWins=actual.wins;
              r.result=actual.wins===row.line?'Push':(over?actual.wins>row.line:actual.wins<row.line)?'Won':'Lost';
            }
          } else {
            const key={national_title:'champ',make_cfp:'playoff',conference_title:'conf_champ'}[market];
            r.selection=row.team;
            r.modelP=sim.get(row.team)?.[key]??null;
            r.marketP=implied(row.odds);
            r.edge=r.modelP==null?null:r.modelP-r.marketP;
            // The original preseason board did not flag title longshots.
            r.flag=market!=='national_title'&&r.modelP>.5&&r.edge>=.05;
            if(market==='make_cfp'&&field)r.result=field.has(row.team)?'Won':'Lost';
            if(market==='conference_title'&&winners.has(row.conference))
              r.result=winners.get(row.conference)===row.team?'Won':'Lost';
          }
          if(r.flag&&r.result!=='Pending')r.profitUnits=r.result==='Push'?0:r.result==='Won'?profit(r.odds):-1;
          return r;
        });
        if(market==='heisman') {
          const scores=evaluated.map(r=>r.index),lo=Math.min(...scores),hi=Math.max(...scores);
          evaluated.forEach(r=>{r.index=hi===lo?50:20+80*(r.index-lo)/(hi-lo);});
        }
        output[market][book]=evaluated;
      }
    }
    return output;
  }

  function summary(rows) {
    const bets=rows.filter(r=>r.flag),settled=bets.filter(r=>r.profitUnits!==null);
    const won=settled.filter(r=>r.result==='Won').length,lost=settled.filter(r=>r.result==='Lost').length;
    const pushes=settled.length-won-lost,units=settled.reduce((s,r)=>s+r.profitUnits,0);
    const risked=(won+lost)*50;
    return {flagged:bets.length,settled:settled.length,pending:bets.length-settled.length,won,lost,pushes,
      profit:units*50,roi:risked?units*50/risked:null,risked};
  }

  function mount(input) {
    const {host,odds,esc,logoURL,wireTeamLinks}=input;
    const data=evaluate(input),markets=Object.keys(labels).filter(k=>data[k]);
    let market=markets[0],book=Object.keys(data[market])[0];
    const defaults=markets.flatMap(k=>data[k][Object.keys(data[k])[0]]||[]);
    function tiles(s) {return `<div class="futures-tiles"><div><small>Flagged picks</small><b>${s.flagged}</b><span>${s.settled} settled · ${s.pending} pending</span></div><div><small>Settled record</small><b>${s.won}–${s.lost}${s.pushes?`–${s.pushes}`:''}</b><span>W–L${s.pushes?'–push':''}</span></div><div><small>Profit · $50 per pick</small><b class="${s.profit<0?'futures-negative':'futures-positive'}">${money(s.profit)}</b><span>${money(s.risked)} risked</span></div><div><small>ROI · settled picks</small><b>${s.roi==null?'—':pct(s.roi)}</b><span>Pushes return stake</span></div></div>`;}
    function draw() {
      const books=Object.keys(data[market]);
      if(!books.includes(book))book=books[0];
      const rows=data[market][book]||[],source=odds.sources?.[sourceKeys[market]?.[book]];
      host.innerHTML=`<div class="futures-summary"><h3>2026 futures · all flagged picks</h3>${tiles(summary(defaults))}<p>Each market uses its first listed sportsbook; duplicate title quotes are excluded from this total. Open a market below for its own record. Pending awards are excluded from ROI.</p></div>
        <div class="futures-controls"><div class="seg" role="group" aria-label="Futures market">${markets.map(k=>`<button type="button" class="seg-btn${k===market?' active':''}" data-futures-market="${k}">${labels[k]}</button>`).join('')}</div><label>Sportsbook <select id="futures-book">${books.map(b=>`<option${b===book?' selected':''}>${esc(b)}</option>`).join('')}</select></label></div>
        <article class="futures-panel"><header><div><span class="eyebrow">Preseason prices · graded results</span><h3>${labels[market]}</h3></div>${source?`<a href="${esc(source.url)}" target="_blank" rel="noopener noreferrer">${esc(book)} · ${esc(source.as_of)}</a>`:''}</header>
        ${tiles(summary(rows))}<p class="futures-note">${market==='heisman'?'Heisman index ranks the quoted candidates, but does not assign a win probability or flag bets. Award pending.':market==='national_title'?'Title outcome pending. The original board did not flag national-title longshots as bets.':market==='win_totals'?'Only completed regular-season games count. A team with an unplayed game stays pending.': 'Results use confirmed conference champions or the released CFP field.'} “BET” marks the original preseason selection rule; unflagged rows do not enter profit or ROI.</p>
        <div class="futures-list">${rows.map(r=>`<div class="futures-row"><div class="futures-name">${r.team?`<img src="${esc(logoURL(r.team))}" alt="" loading="lazy"><button class="team-link" data-team="${esc(r.team)}">${esc(r.team)}</button>`:''}${r.player?`<strong>${esc(r.player)}</strong>`:''}${r.flag?'<em>BET</em>':''}<small>${r.selection?`${esc(r.selection)} · `:''}${priced(r.odds)}${r.actualWins!=null?` · ${r.actualWins} wins`:''}</small></div><div><small>${r.index!=null?'Heisman index':'Model chance'}</small><b>${r.index!=null?r.index.toFixed(1):r.modelP==null?'—':pct(r.modelP)}</b></div><div><small>${r.edge==null?'Quoted price':'Model gap'}</small><b>${r.edge==null?priced(r.odds):`${r.edge>=0?'+':''}${pct(r.edge)}`}</b></div><div><small>Result</small><b class="${r.result==='Won'?'futures-positive':r.result==='Lost'?'futures-negative':''}">${r.result}</b>${r.flag&&r.profitUnits!=null?`<small>${money(r.profitUnits*50)}</small>`:''}</div></div>`).join('')}</div></article>`;
      host.querySelectorAll('[data-futures-market]').forEach(b=>b.addEventListener('click',()=>{market=b.dataset.futuresMarket;draw();}));
      host.querySelector('#futures-book').addEventListener('change',e=>{book=e.target.value;draw();});
      wireTeamLinks();
    }
    draw();
  }
  root.Futures={evaluate,summary,winDistribution,mount};
})(typeof window!=='undefined'?window:globalThis);
if(typeof module!=='undefined')module.exports=globalThis.Futures;
