const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pc = (v, d = 1) => (v * 100).toFixed(d).replace(".", ",") + "%";
const sgn = (v, d = 1) => (v >= 0 ? "+" : "−") + Math.abs(v * 100).toFixed(d).replace(".", ",");
const LBL = {UP: "SU", DOWN: "GIÙ"}, ARW = {UP: "↑", DOWN: "↓"};
const FACT = {mom6: "Momentum 6m", vol_trend: "Volumi", vix: "VIX", curve: "Curva 10a−2a", d_ff: "Δ tassi Fed 6m", infl: "Inflazione", d_unr: "Δ disoccupazione 6m", vrp: "Premio volatilità", baa: "Spread credito Baa", ma10: "Vs media 10 mesi"};
const num = (v, d) => v.toFixed(d).replace(".", ",");
const FFMT = {mom6: v => sgn(v) + "%", vol_trend: v => sgn(v, 0) + "%", vix: v => num(v, 1), curve: v => num(v, 2), d_ff: v => (v >= 0 ? "+" : "") + num(v, 2), infl: v => pc(v), d_unr: v => (v >= 0 ? "+" : "") + num(v, 1), vrp: v => num(v, 1), baa: v => num(v, 2), ma10: v => sgn(v) + "%"};
const RISK = {low: "Rischio basso", medium: "Rischio medio", high: "Rischio alto", extreme: "Rischio molto alto"};
const rrange = k => `da ${sgn(k.low, 0)}% a ${sgn(k.high, 0)}%`;
let M = "logistic";

async function api(u) {
  const r = await fetch(u), j = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(j.detail?.error || r.status); e.status = r.status; e.loading = j.detail?.status === "loading" || r.status === 503 && !j.detail?.error; throw e; }
  if (KEEP.test(u)) try { localStorage.setItem("ms:" + u, JSON.stringify({t: Date.now(), j})); } catch {}
  return j;
}
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});

/* Last results seen, shown at once while the server wakes up */
const KEEP = /^\/api\/(signal\?model=logistic|chart|backtest\?model=logistic|stocks)$/;
function saved(u) {
  try { const x = JSON.parse(localStorage.getItem("ms:" + u)); return x && Date.now() - x.t < 7 * 864e5 ? x : null; } catch { return null; }
}
const waiting = new Map();
function stale(key, t) {
  t ? waiting.set(key, t) : waiting.delete(key);
  let el = $("stale");
  if (!waiting.size) { if (el) el.remove(); return; }
  if (!el) { el = document.createElement("p"); el.id = "stale"; el.className = "mut"; document.querySelector("main").prepend(el); }
  el.innerHTML = `<span class="spin"></span> Dati salvati il ${new Date(Math.min(...waiting.values())).toLocaleString("it-IT", {day: "numeric", month: "long", hour: "2-digit", minute: "2-digit"})}: sto aggiornando…`;
}

/* ---------- charts ---------- */
function line(el, dates, series, fmt = v => v.toFixed(0), opts = {}) {
  const W = opts.W || 640, H = 220, L = 46, R = 8, T = 10, B = 24, n = dates.length;
  const all = series.flatMap(s => s.v.filter(v => v != null)).concat(opts.hline != null ? [opts.hline] : []);
  let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * .06 || 1; lo -= pad; hi += pad;
  const x = i => L + i / (n - 1) * (W - L - R), y = v => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const path = s => { let d = "", g = true; s.v.forEach((v, i) => { if (v == null) { g = true; return; } d += (g ? "M" : "L") + x(i).toFixed(1) + "," + y(v).toFixed(1); g = false; }); return d; };
  const grid = [0, .25, .5, .75, 1].map(f => lo + (hi - lo) * f).map(v => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${L - 8}" y="${y(v) + 4}" font-size="11" text-anchor="end" fill="var(--dim)">${fmt(v)}</text>`).join("");
  const xl = [0, Math.floor((n - 1) / 2), n - 1].map((i, k) => `<text x="${x(i)}" y="${H - 6}" font-size="11" fill="var(--dim)" text-anchor="${["start", "middle", "end"][k]}">${dates[i]}</text>`).join("");
  const area = opts.area ? series.slice(0, 1).map(s => `<path d="${path(s)} L${x(n - 1)},${H - B} L${x(0)},${H - B}Z" fill="url(#g${el.id})"/>`).join("") : "";
  const hl = opts.hline != null ? `<line x1="${L}" x2="${W - R}" y1="${y(opts.hline)}" y2="${y(opts.hline)}" stroke="var(--mut)" stroke-dasharray="4 4"/>` : "";
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img"><defs><linearGradient id="g${el.id}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${series[0].c}" stop-opacity=".28"/><stop offset="1" stop-color="${series[0].c}" stop-opacity="0"/></linearGradient></defs>${grid}${area}${hl}${series.map(s => `<path d="${path(s)}" fill="none" stroke="${s.c}" stroke-width="${s.w || 2}" stroke-linejoin="round" stroke-linecap="round"/>`).join("")}${xl}</svg>
  ${series.length > 1 || opts.hline != null ? `<div class="legend">${series.map(s => `<span><i style="background:${s.c}"></i>${s.n}</span>`).join("")}${opts.hline != null ? `<span><i style="background:var(--mut)"></i>${opts.hlabel}</span>` : ""}</div>` : ""}`;
}

function spark(v, cls) {
  if (!v || v.length < 2) return "";
  const W = 240, H = 46, lo = Math.min(...v), hi = Math.max(...v), n = v.length;
  const pts = v.map((p, i) => `${(i / (n - 1) * W).toFixed(1)},${(H - 3 - (p - lo) / ((hi - lo) || 1) * (H - 6)).toFixed(1)}`);
  const c = cls === "UP" ? "var(--up)" : "var(--down)", id = "s" + Math.random().toString(36).slice(2, 8);
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><defs><linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${c}" stop-opacity=".25"/><stop offset="1" stop-color="${c}" stop-opacity="0"/></linearGradient></defs><path d="M${pts.join("L")}L${W},${H}L0,${H}Z" fill="url(#${id})"/><path d="M${pts.join("L")}" fill="none" stroke="${c}" stroke-width="1.8" vector-effect="non-scaling-stroke"/></svg>`;
}

/* ---------- index ---------- */
function renderIndex(sig) {
  const k = sig.signal, p = sig.prob_up, b = sig.base_rate;
  const pos = Math.max(2, Math.min(98, 50 + (p - b) * 250)); // centred on the base rate, ±20 points fill the bar
  $("idx").innerHTML = `<div class="idxg"><div>
    <div class="eyebrow"><span class="dot"></span>S&amp;P 500 · prossimo mese</div>
    <div class="call ${k}"><div class="arrow">${ARW[k]}</div><div class="word">${LBL[k]}</div></div>
    <p class="lead">Probabilità di rialzo <b>${pc(p)}</b>. Di solito l'indice sale nel <b>${pc(b, 0)}</b> dei mesi: il modello è <b>${sgn(p - b)} punti</b> ${p >= b ? "più ottimista" : "più pessimista"} del normale.</p>
    <div class="gauge"><span class="base" style="left:50%"></span><span class="pin" style="left:${pos}%"></span></div>
    <div class="gauge-l"><span>più pessimista</span><span>base ${pc(b, 0)}</span><span>più ottimista</span></div>
    </div><div>
    <div class="factors">${Object.entries(sig.factors).map(([a, v]) => `<span class="chip">${esc(FACT[a] || a)} <b>${FFMT[a] ? FFMT[a](v) : v}</b></span>`).join("")}</div>
    <div class="tabs">${["logistic", "forest"].map(m => `<button data-m="${m}" class="${m === M ? "on" : ""}">${m === "logistic" ? "Logistica" : "Random forest"}</button>`).join("")}</div>
    <p class="mut" style="margin:10px 0 0">Fattori che il modello sta guardando. Dati aggiornati a ${esc(sig.as_of)}.</p></div></div>`;
  document.querySelectorAll("[data-m]").forEach(btn => btn.onclick = () => { M = btn.dataset.m; btn.textContent = "Calcolo…"; retry(loadIndex); });
}

const NEWF = {vrp: "premio volatilità", baa: "spread del credito", ma10: "media a 10 mesi"};
function selBoxes(s, box) {
  if (!s) return "";
  const w = s.with.holdout, wo = s.without.holdout;
  const ch = s.chosen_on_2013_2023 || s.added;
  return box("Fattori nuovi tenuti", s.added.length ? s.added.map(k => NEWF[k] || k).join(", ") : "nessuno", ch.length && !s.added.length ? `${ch.map(k => NEWF[k] || k).join(", ")}: scelto, poi bocciato alla verifica` : "su " + s.tried.length + " provati") +
    box("Verifica 2024–oggi · Brier", num(w.brier, 3), `senza: ${num(wo.brier, 3)} (più basso è meglio)`);
}
function selText(s) {
  if (!s) return "";
  const w = s.with.holdout, wo = s.without.holdout;
  return `<p class="mut" style="margin:10px 0 0">Abbiamo provato ${s.tried.map(k => NEWF[k] || k).join(", ")}. Sugli anni fino al 2023 ha aiutato solo lo spread del credito, ma sul 2024–oggi ha peggiorato le previsioni (Brier ${num(w.brier, 3)} contro ${num(wo.brier, 3)}). Per questo il modello usa i sette fattori di prima. ${w.months} mesi di verifica sono pochi, ma un fattore che non regge la verifica non va tenuto.</p>`;
}
function renderAcc(sig, st) {
  const r = sig.reports[M], box = (k, v, sub, cls = "") => `<div class="stat"><div class="k">${k}</div><div class="v ${cls}">${v}</div><div class="s">${sub}</div></div>`;
  const ev = st && st.evaluation, h = ev && ev.holdout, y = ev && ev.holdout_yours, before = st && st.before;
  const stockBoxes = h ? [
    box("Azioni · prima", before && before.balanced_accuracy ? pc(before.balanced_accuracy, 1) : "n/d", "vecchio modello, bilanciata"),
    box("Azioni · adesso", pc(h.balanced_accuracy, 1), `bilanciata su ${h.tests.toLocaleString("it-IT")} prove`, h.balanced_accuracy > .53 ? "pos" : ""),
    box("SU meno GIÙ", (h.spread_pct >= 0 ? "+" : "") + num(h.spread_pct, 2) + "%", "differenza media al mese", h.spread_pct > 0 ? "pos" : "neg"),
    box("Solo le tue 12", y ? pc(y.balanced_accuracy, 1) : "n/d", y ? `bilanciata su ${y.tests} prove` : "troppe poche prove")
  ].join("") : [1, 2, 3, 4].map(() => box("Azioni", "…", "in calcolo")).join("");
  const weak = r.accuracy <= r.baseline_always_up || h && h.accuracy <= h.baseline;
  $("acc").innerHTML = `${weak ? `<p style="margin:0 0 14px"><b>Per ora i segnali SU e GIÙ non battono una regola semplice.</b> ${r.accuracy <= r.baseline_always_up ? `Dire sempre SU sull'indice avrebbe azzeccato più mesi (${pc(r.baseline_always_up, 0)} contro ${pc(r.accuracy, 0)}). ` : ""}${h && h.accuracy <= h.baseline ? `Sulle azioni il modello azzecca il ${pc(h.accuracy, 1)}, dare a tutte la risposta più frequente il ${pc(h.baseline, 1)}. ` : ""}Usa i segnali per studiare, non per investire.</p>` : ""}<div class="eyebrow">S&amp;P 500</div><div class="stats">
      ${box("Indice · accuratezza", pc(r.accuracy, 0), `se dicesse sempre SU: ${pc(r.baseline_always_up, 0)}`)}
      ${box("Indice · bilanciata", pc(r.balanced_accuracy, 0), `su ${r.months} mesi; 50% = a caso`)}
      ${box("Indice · Brier", num(r.brier, 3), `dicendo sempre la media: ${num(r.brier_base, 3)} (più basso è meglio)`)}
      ${selBoxes(sig.selection, box)}
    </div>${selText(sig.selection)}
    <div class="eyebrow" style="margin-top:18px">Azioni · verificato su ${ev && ev.holdout_years ? ev.holdout_years : "…"}, anni mai usati per costruire il modello</div>
    <div class="stats">${stockBoxes}</div>
    ${st && st.risk_check ? (k => `<div class="eyebrow" style="margin-top:18px">Rischio · quanto si muoveranno (2024–oggi)</div><div class="stats">
      ${box("Errore medio", num(k.all.error_pts, 1), "punti di volatilità annua", k.all.error_pts < k.all.naive_error_pts ? "pos" : "")}
      ${box("Previsione semplice", num(k.all.naive_error_pts, 1), "\"come il mese scorso\": errore più alto = peggio")}
      ${box("Dentro l'intervallo", pc(k.all.inside, 0), "tutte le azioni; obiettivo 80%")}
      ${box("Solo le tue 12", `${num(k.yours.error_pts, 1)} / ${num(k.yours.naive_error_pts, 1)}`, `modello / semplice; dentro ${pc(k.yours.inside, 0)}`)}</div>`)(st.risk_check) : ""}
    <p class="mut" style="margin:12px 0 0">Bilanciata: 50% = a caso. "SU meno GIÙ" è quanto in media le azioni date SU hanno fatto meglio di quelle date GIÙ nel mese dopo: è il numero che conta per guadagnare. ${ev ? `Modello scelto: ${esc(ev.chosen_label)} (scelto solo sugli anni 2016–2023).` : ""}</p>`;
}

function renderCharts(ch, bt, sig) {
  line($("ch1"), ch.dates, [{v: ch.close, c: "var(--acc)", n: "SPY"}], v => "$" + v.toFixed(0), {area: true});
  line($("ch2"), ch.dates, [{v: ch.prob.logistic, c: "var(--up)", n: "Logistica"}, ...(ch.prob.forest ? [{v: ch.prob.forest, c: "var(--gold)", n: "Random forest", w: 1.5}] : [])], v => pc(v, 0), {hline: sig.base_rate, hlabel: "Base"});
  line($("bt"), bt.series.dates, [{v: bt.series.strategy, c: "var(--acc)", n: "Segnale SU/GIÙ"}, {v: bt.series.buy_hold, c: "var(--mut)", n: "Buy and hold", w: 1.5}], v => v.toFixed(1) + "×", {W: 1000});
  const s = bt.strategy, b = bt.buy_hold, row = (t, f) => `<tr><td>${t}</td><td>${f(s)}</td><td>${f(b)}</td></tr>`;
  $("btt").innerHTML = `<div class="scroll" style="margin-top:12px"><table><tr><th></th><th>Segnale</th><th>Buy and hold</th></tr>
    ${row("Rendimento totale", x => pc(x.total_return, 0))}${row("Rendimento annuo", x => pc(x.annual_return))}${row("Drawdown massimo", x => pc(x.max_drawdown, 0))}${row("Sharpe", x => x.sharpe)}</table></div>
    <div class="verdict">Mesi azzeccati: <b>${bt.hit_rate == null ? "n/d" : pc(bt.hit_rate, 0)}</b> · strategie casuali che hanno fatto meglio: <b>${pc(bt.luck_check, 0)}</b><br><span class="mut">${esc(bt.verdict)}</span></div>`;
}

/* ---------- stocks ---------- */
function renderStocks(st) {
  const ups = st.stocks.filter(x => x.signal === "UP").length, downs = st.stocks.length - ups;
  $("stk-sum").innerHTML = `<span class="pill UP">↑ ${ups} SU</span><span class="pill DOWN">↓ ${downs} GIÙ</span>`;
  const maxC = Math.max(.02, ...st.stocks.map(x => x.confidence));
  $("stk").innerHTML = st.stocks.map((x, i) => `
    <a class="stocklink" href="titolo.html?t=${encodeURIComponent(x.ticker)}"><div class="stock ${x.signal}">
      <div class="top"><span class="tk">#${i + 1} · ${esc(x.ticker)}</span><span class="pill sm ${x.signal}">${ARW[x.signal]} ${LBL[x.signal]}</span></div>
      <div class="nm">${esc(x.name)}</div>
      <div class="px"><b>${x.price.toLocaleString("it-IT", {maximumFractionDigits: 2})}${x.ticker.endsWith(".DE") ? " €" : " $"}</b><span class="chg ${x.r20 >= 0 ? "pos" : "neg"}">${sgn(x.r20)}% in 20 gg</span></div>
      <div class="spark">${spark(x.spark, x.signal)}</div>
      <div class="conf"><span>Batte l’indice <b>${pc(x.prob_up, 0)}</b></span><span>${sgn(x.edge)} pt</span></div>
      <div class="cbar"><i style="width:${Math.max(6, x.confidence / maxC * 100)}%"></i></div>
      ${x.risk ? `<div class="risk ${x.risk.level}"><b>${RISK[x.risk.level]}</b><span>${rrange(x.risk)}</span></div>` : ""}
      ${x.few_data ? `<span class="tag">Nuova · ${x.days_of_data} gg di dati</span>` : ""}
    </div></a>`).join("");
  $("stk-sub").textContent = `SU = farà meglio dell'S&P 500 nei prossimi ${st.horizon_days} giorni di borsa (circa un mese), GIÙ = farà peggio. Sotto, il rischio: quanto potrebbe muoversi il prezzo nello stesso periodo. Dalla più ottimista alla più pessimista. Il modello ha imparato da ${st.universe_size} azioni. Prezzi del ${new Date(st.as_of).toLocaleDateString("it-IT", {day: "numeric", month: "long"})}.`;
  $("stk-note").innerHTML = (st.missing.length ? `Nessun dato per: ${st.missing.map(esc).join(", ")}. ` : "") + "Rheinmetall è in euro (Borsa di Francoforte), le altre in dollari. Il numero +/− è di quanti punti la probabilità supera o manca la media: nelle prove, però, i segnali più forti non hanno azzeccato più degli altri. Un'azione GIÙ può anche salire, ma meno dell'indice." + (st.risk_check ? ` L'intervallo del rischio dice quanto può muoversi il prezzo, non in che direzione: nelle prove 2024–oggi il mese è finito dentro circa ${Math.round(st.risk_check.yours.inside * 100)} volte su 100 per le tue azioni. Le altre volte il movimento è stato più grande.` : "");
}

function renderNews(nw) {
  $("news").innerHTML = nw.alerts.length ? nw.alerts.slice(0, 6).map(a => `<div class="alert"><span class="ev">${esc(a.event.toUpperCase())}</span><a href="${esc(a.link)}" target="_blank" rel="noopener">${esc(a.title)}</a><div class="mut">${esc(a.note)}</div>${a.macro_check ? `<div class="mut"><b>${esc(a.macro_check.status)}</b> · ${esc(a.macro_check.text)}</div>` : ""}</div>`).join("") : '<span class="mut">Nessun titolo di shock al momento.</span>';
}
function renderMovers(mv) {
  const tb = (t, r) => `<p class="mut" style="margin:0 0 6px"><b>${t}</b></p><table><tr><th>Titolo</th><th>Volatilità</th><th>Media nei ribassi</th></tr>${r.map(x => `<tr><td>${esc(x.ticker)}</td><td>${pc(x.vol, 0)}</td><td>${x.stress_ret_pct.toFixed(2).replace(".", ",")}%</td></tr>`).join("")}</table>`;
  $("mov").innerHTML = mv.rise.length ? tb("Hanno retto meglio", mv.rise) + "<div style='height:14px'></div>" + tb("Sono scesi di più", mv.fall) : '<span class="mut">Dati non disponibili.</span>';
}

/* ---------- loading ---------- */
let STOCKS = null, SIG = null;
async function loadIndex() {
  const [sig, ch, bt] = await Promise.all([api("/api/signal?model=" + M), api("/api/chart"), api("/api/backtest?model=" + M)]);
  if (sig.model !== M) return;
  SIG = sig; stale("index"); renderIndex(sig); renderAcc(sig, STOCKS); renderCharts(ch, bt, sig);
}
async function retry(fn, el, msg, key) {
  try { await fn(); }
  catch (e) {
    if (el && !waiting.has(key)) el.innerHTML = e.loading ? `<div class="loading"><span class="spin"></span>${msg}</div>` : `<div class="loading">Errore: ${esc(e.message)} · riprovo…</div>`;
    setTimeout(() => retry(fn, el, msg, key), 6000);
  }
}
async function loadStocks() {
  STOCKS = await api("/api/stocks"); stale("stocks"); renderStocks(STOCKS); if (SIG) renderAcc(SIG, STOCKS);
}

function showSaved() {
  const [s, c, b, k] = ["/api/signal?model=logistic", "/api/chart", "/api/backtest?model=logistic", "/api/stocks"].map(saved);
  try { if (k) { renderStocks(k.j); STOCKS = k.j; stale("stocks", k.t); } } catch { STOCKS = null; }
  try { if (s && c && b) { renderIndex(s.j); renderAcc(s.j, STOCKS); renderCharts(c.j, b.j, s.j); SIG = s.j; stale("index", s.t); } } catch { SIG = null; }
}

if ($("idx")) {
  showSaved();
  retry(loadIndex, $("idx"), "Sto costruendo il modello dell'indice (può volerci un minuto)…", "index");
  retry(loadStocks, $("stk-note"), "Scarico i prezzi e alleno il modello delle azioni (può volerci un minuto o due)…", "stocks");
  api("/api/news").then(renderNews).catch(() => $("news").innerHTML = '<span class="mut">Feed non disponibile.</span>');
  api("/api/movers").then(renderMovers).catch(() => $("mov").innerHTML = '<span class="mut">Dati non disponibili.</span>');
  setInterval(() => { loadIndex().catch(() => {}); loadStocks().catch(() => {}); }, 300000);
}
