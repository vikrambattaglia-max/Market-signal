const $=id=>document.getElementById(id),
esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])),
pc=(v,d=1)=>(v*100).toFixed(d)+"%",
api=async u=>{const r=await fetch(u),j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.detail?.error||j.detail||r.status);return j},
LBL={BUY:"COMPRA","SHORT":"VENDI ALLO SCOPERTO","STAY OUT":"STAI FUORI"},CLS={BUY:"BUY",SHORT:"SHORT","STAY OUT":"OUT"};
let M="logistic";

function line(el,dates,series,fmt=v=>v.toFixed(2)){
  const W=640,H=210,L=44,n=dates.length,all=series.flatMap(s=>s.v.filter(v=>v!=null)),lo=Math.min(...all),hi=Math.max(...all);
  const x=i=>L+i/(n-1)*(W-L-6),y=v=>H-22-(v-lo)/((hi-lo)||1)*(H-34);
  const path=s=>{let d="",g=true;s.v.forEach((v,i)=>{if(v==null){g=true;return}d+=(g?"M":"L")+x(i).toFixed(1)+","+y(v).toFixed(1);g=false});return d};
  const ticks=[lo,(lo+hi)/2,hi].map(v=>`<text x="2" y="${y(v)+4}" font-size="11" fill="var(--mut)">${fmt(v)}</text><line x1="${L}" x2="${W}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/>`).join("");
  el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img">${ticks}${series.map(s=>`<path d="${path(s)}" fill="none" stroke="${s.c}" stroke-width="2"/>`).join("")}
  <text x="${L}" y="${H-5}" font-size="11" fill="var(--mut)">${dates[0]}</text><text x="${W-6}" y="${H-5}" font-size="11" text-anchor="end" fill="var(--mut)">${dates[n-1]}</text></svg>
  <div class="mut">${series.map(s=>`<span style="color:${s.c}">&#9632;</span> ${s.n}`).join(" &nbsp; ")}</div>`;
}

function render(sig,ch,bt,nw,mv){
  const p=sig.prob_up,k=sig.signal;
  $("sig").innerHTML=`<div class="big ${CLS[k]}">${LBL[k]}</div><div>Probabilità di rialzo il prossimo mese: <b>${pc(p)}</b></div>
  <div class="bar"><i style="left:calc(${p*100}% - 2px)"></i></div>
  <div class="mut">L'S&amp;P 500 è salito nel ${pc(sig.base_rate,0)} dei mesi: questa è la base. Il modello dice ${sig.edge>=0?"+":""}${(sig.edge*100).toFixed(1)} punti rispetto alla base. Compra sopra ${pc(sig.buy_above,0)}, vendi allo scoperto sotto ${pc(sig.short_below,0)}, altrimenti stai fuori. Dati aggiornati a ${sig.as_of}.</div>
  <div class="scroll"><table><tr>${Object.entries(sig.factors).map(([a,b])=>`<th>${esc(a)}</th>`).join("")}</tr><tr>${Object.entries(sig.factors).map(([a,b])=>`<td>${b}</td>`).join("")}</tr></table></div>`;
  line($("ch1"),ch.dates,[{v:ch.close,c:"var(--acc)",n:"Prezzo SPY"}]);
  line($("ch2"),ch.dates,[{v:ch.prob.logistic,c:"var(--good)",n:"Logistica"},{v:ch.prob.forest,c:"var(--warn)",n:"Random forest"}],v=>pc(v,0));
  const s=bt.strategy,b=bt.buy_hold,row=(t,f)=>`<tr><td>${t}</td><td>${f(s)}</td><td>${f(b)}</td></tr>`;
  line($("bt"),bt.series.dates,[{v:bt.series.strategy,c:"var(--acc)",n:"Strategia"},{v:bt.series.buy_hold,c:"var(--mut)",n:"Buy and hold"}]);
  $("btt").innerHTML=`<table><tr><th></th><th>Strategia</th><th>Buy and hold</th></tr>${row("Rendimento totale",x=>pc(x.total_return,0))}${row("Rendimento annuo",x=>pc(x.annual_return))}${row("Drawdown massimo",x=>pc(x.max_drawdown,0))}${row("Sharpe",x=>x.sharpe)}</table>
  <p class="mut">Mesi in posizione: ${bt.months_in_market}/${bt.months}. Mesi azzeccati: ${bt.hit_rate==null?"n/d":pc(bt.hit_rate,0)}. Quota di strategie casuali migliori: ${pc(bt.luck_check,0)}.</p><p><b>${esc(bt.verdict)}</b></p>`;
  $("acc").innerHTML=`<table><tr><th>Modello</th><th>Accuratezza</th><th>Base "sale sempre"</th><th>Brier</th></tr>${Object.entries(sig.reports).map(([m,r])=>`<tr><td>${m}</td><td>${pc(r.accuracy)}</td><td>${pc(r.baseline_always_up)}</td><td>${r.brier}</td></tr>`).join("")}</table><p class="mut">Brier 0,25 = tirare una moneta. Più basso è meglio.</p>`;
  $("news").innerHTML=nw.alerts.length?nw.alerts.map(a=>`<div class="alert"><span class="tag">${esc(a.event.toUpperCase())}</span> <a href="${esc(a.link)}" target="_blank" rel="noopener">${esc(a.title)}</a><br><span class="mut">${esc(a.note)}</span><br>${a.macro_check?`<b>${esc(a.macro_check.status)}</b>: ${esc(a.macro_check.text)}`:""}</div>`).join(""):'<span class="mut">Nessun titolo di shock al momento.</span>';
  const tb=(t,r)=>`<b>${t}</b><table><tr><th>Titolo</th><th>Volatilità</th><th>% medio nei giorni di ribasso</th></tr>${r.map(x=>`<tr><td>${esc(x.ticker)}</td><td>${x.vol}</td><td>${x.stress_ret_pct}</td></tr>`).join("")}</table>`;
  $("mov").innerHTML=tb("Saliti di più",mv.rise)+"<br>"+tb("Scesi di più",mv.fall);
}

async function load(){
  const [sig,ch,bt]=await Promise.all([api("/api/signal?model="+M),api("/api/chart"),api("/api/backtest?model="+M)]);
  const [nw,mv]=await Promise.all([api("/api/news").catch(()=>({alerts:[]})),api("/api/movers").catch(()=>({rise:[],fall:[]}))]);
  $("wait").hidden=true;$("app").hidden=false;render(sig,ch,bt,nw,mv);
}
async function boot(){
  try{await load()}catch(e){
    $("wait").textContent=e.message&&e.message!=="503"?"Errore: "+e.message:"Sto costruendo il modello (30–60 secondi la prima volta)…";
    setTimeout(boot,5000)}
}
document.querySelectorAll("[data-m]").forEach(b=>b.onclick=()=>{M=b.dataset.m;document.querySelectorAll("[data-m]").forEach(x=>x.classList.toggle("on",x===b));load()});
if($("app"))boot();
setInterval(()=>{if($("app")&&!$("app").hidden)load().catch(()=>{})},300000);
