/* Stock page: live quote, interactive chart, statistics. Uses $, esc, pc, sgn, num, api, LBL, ARW from app.js. */
const T = (new URLSearchParams(location.search).get("t") || "").toUpperCase();
const RANGES = ["1G", "5G", "1M", "6M", "YTD", "1A", "5A", "MAX"];
let R = "1G", Q = null, H = null;

const cur = c => c === "EUR" ? "€" : c === "USD" || !c ? "$" : c;
const fmt = (v, d = 2) => v == null ? "—" : v.toLocaleString("it-IT", {minimumFractionDigits: d, maximumFractionDigits: d});
const big = v => {
  if (v == null) return "—";
  const a = Math.abs(v);
  return a >= 1e12 ? fmt(v / 1e12, 2) + " T" : a >= 1e9 ? fmt(v / 1e9, 2) + " Mld" : a >= 1e6 ? fmt(v / 1e6, 2) + " Mln" : fmt(v, 0);
};
const STATE = {REGULAR: "Mercato aperto", PRE: "Pre-mercato", POST: "After-hours", POSTPOST: "Mercato chiuso", PREPRE: "Mercato chiuso", CLOSED: "Mercato chiuso"};
const REC = {strong_buy: "Acquisto forte", buy: "Acquisto", hold: "Mantenere", underperform: "Sotto la media", sell: "Vendita", none: "—"};

function header(price, base, label) {
  const c = Q.currency, ch = price - base, chp = base ? price / base - 1 : 0, cls = ch >= 0 ? "pos" : "neg";
  $("qp").textContent = fmt(price) + " " + cur(c);
  $("qc").innerHTML = `<span class="${cls}">${ch >= 0 ? "+" : "−"}${fmt(Math.abs(ch))} (${sgn(chp, 2)}%)</span> <span class="mut" style="font-size:13px;font-weight:400;font-family:inherit">${label}</span>`;
}

function renderQuote(q) {
  Q = q;
  document.title = `${q.label} (${q.ticker}) · Market Signal`;
  $("qn").textContent = q.label;
  $("qs").textContent = [q.ticker, q.exchange, q.currency].filter(Boolean).join(" · ");
  if (!H && q.price != null && q.prev_close != null) header(q.price, q.prev_close, "oggi");
  const ext = q.market_state === "POST" || q.market_state === "POSTPOST" ? q.post_price : q.market_state === "PRE" || q.market_state === "PREPRE" ? q.pre_price : null;
  const when = new Date(q.time * 1000).toLocaleTimeString("it-IT", {hour: "2-digit", minute: "2-digit"});
  $("qm").innerHTML = `${esc(STATE[q.market_state] || "")}${ext ? ` · fuori orario <b>${fmt(ext)} ${cur(q.currency)}</b> (${sgn(ext / q.price - 1, 2)}%)` : ""} · aggiornato alle ${when}`;

  const rng = (lo, hi, v) => lo == null || hi == null ? "—" : `${fmt(lo)} – ${fmt(hi)}<span class="rng"><i style="left:${Math.max(0, Math.min(100, (v - lo) / ((hi - lo) || 1) * 100))}%"></i></span>`;
  const rows = [
    ["Chiusura precedente", fmt(q.prev_close)], ["Apertura", fmt(q.open)],
    ["Denaro / Lettera", q.bid || q.ask ? `${fmt(q.bid)} / ${fmt(q.ask)}` : "—"],
    ["Min – max giorno", rng(q.day_low, q.day_high, q.price)],
    ["Min – max 52 sett.", rng(q.year_low, q.year_high, q.price)],
    ["Volume", big(q.volume)], ["Volume medio (3 mesi)", big(q.avg_volume)],
    ["Capitalizzazione", big(q.market_cap)], ["Beta (5 anni)", fmt(q.beta)],
    ["P/E (ultimi 12 mesi)", fmt(q.pe)], ["P/E atteso", fmt(q.forward_pe)], ["EPS (ultimi 12 mesi)", fmt(q.eps)],
    ["Prossimi utili", q.earnings_date ? new Date(q.earnings_date).toLocaleDateString("it-IT", {day: "numeric", month: "short", year: "numeric"}) : "—"],
    ["Dividendo (rendimento)", q.dividend_yield ? pc(q.dividend_yield, 2) : "—"],
    ["Media 50 / 200 giorni", `${fmt(q.ma50)} / ${fmt(q.ma200)}`],
    ["Target analisti 1 anno", fmt(q.target)], ["Parere analisti", REC[q.recommendation] || "—"],
  ];
  $("kv").innerHTML = rows.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("");

  const m = q.model;
  $("sig").innerHTML = m ? `<div class="eyebrow">Il segnale del modello · prossimi ${q.model_horizon} giorni di borsa</div>
      <div class="call ${m.signal}" style="gap:12px"><div class="arrow" style="width:46px;height:46px;font-size:24px">${ARW[m.signal]}</div><div class="word" style="font-size:44px">${LBL[m.signal]}</div></div>
      <p class="lead">${m.signal === "UP" ? "Il modello si aspetta che faccia <b>meglio</b>" : "Il modello si aspetta che faccia <b>peggio</b>"} dell'S&amp;P 500. Probabilità di battere l'indice <b>${pc(m.prob_up, 0)}</b> (${sgn(m.edge)} punti rispetto alla media).</p>
      ${m.few_data ? '<span class="tag">Quotata da poco: segnale poco affidabile</span>' : ""}
      <p class="mut" style="margin:10px 0 0">Nelle prove il segnale non ha battuto una regola semplice: è uno spunto, non un consiglio.</p>
      ${m.risk ? `<div class="eyebrow" style="margin-top:20px">Rischio · quanto potrebbe muoversi</div>
      <div class="risk ${m.risk.level}"><b>${RISK[m.risk.level]}</b><span>${rrange(m.risk)}</span></div>
      <p class="lead" style="margin-top:10px">Nei prossimi ${q.model_horizon} giorni di borsa il prezzo potrebbe finire tra <b>${fmt(m.price * (1 + m.risk.low))}</b> e <b>${fmt(m.price * (1 + m.risk.high))} ${cur(q.currency)}</b>.</p>
      <p class="mut" style="margin:6px 0 0">Volatilità prevista ${pc(m.risk.vol, 0)} all'anno, nell'ultimo anno è stata ${pc(m.risk.usual, 0)}. Nelle prove circa una volta su quattro il prezzo è uscito dall'intervallo. Non dice se salirà o scenderà.</p>` : ""}`
    : `<div class="eyebrow">Il segnale del modello</div><p class="mut">Il modello delle azioni si sta ancora calcolando. Riprova tra un minuto.</p>`;

  const bits = [q.sector && `<b>Settore:</b> ${esc(q.sector)}`, q.industry && `<b>Industria:</b> ${esc(q.industry)}`,
    q.employees && `<b>Dipendenti:</b> ${q.employees.toLocaleString("it-IT")}`,
    q.website && `<a href="${esc(q.website)}" target="_blank" rel="noopener">${esc(q.website.replace(/^https?:\/\//, ""))}</a>`].filter(Boolean);
  $("prof").innerHTML = (bits.length ? `<p>${bits.join(" · ")}</p>` : "") + (q.summary ? `<p>${esc(q.summary)}${q.summary.length >= 900 ? "…" : ""}</p>` : (bits.length ? "" : "Nessun profilo disponibile."));
}

/* ---------- interactive chart ---------- */
function drawChart(h) {
  H = h;
  const W = Math.max(300, Math.round($("qchart").clientWidth || 600)), HT = Math.round(Math.max(260, Math.min(400, W * .55))), L = 4, Rr = 58, T0 = 10, PB = HT - 78, VB = HT - 20, n = h.c.length;
  if (n < 2) { $("qchart").innerHTML = '<p class="mut">Pochi dati per questo periodo.</p>'; return; }
  const base = R === "1G" && Q && Q.prev_close ? Q.prev_close : h.c[0];
  const lo0 = Math.min(...h.l.filter(x => x > 0), base), hi0 = Math.max(...h.h, base), pad = (hi0 - lo0) * .06 || 1;
  const lo = lo0 - pad, hi = hi0 + pad, vmax = Math.max(...h.v) || 1;
  const x = i => L + i / (n - 1) * (W - L - Rr), y = v => T0 + (1 - (v - lo) / (hi - lo)) * (PB - T0);
  const up = h.c[n - 1] >= base, col = up ? "var(--up)" : "var(--down)";
  const pts = h.c.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("L");
  const ticks = [0, .25, .5, .75, 1].map(f => lo + pad + (hi0 - lo0) * f);
  const bw = Math.max(1, (W - L - Rr) / n * .7);
  const lab = i => h.intraday && R === "1G" ? h.t[i].slice(11) : h.intraday ? h.t[i].slice(8, 10) + "/" + h.t[i].slice(5, 7) + " " + h.t[i].slice(11) : new Date(h.t[i]).toLocaleDateString("it-IT", R === "5A" || R === "MAX" ? {month: "short", year: "numeric"} : {day: "numeric", month: "short"});
  const xt = [0, Math.round((n - 1) / 3), Math.round(2 * (n - 1) / 3), n - 1];
  $("qchart").innerHTML = `<svg viewBox="0 0 ${W} ${HT}" id="qsvg">
    <defs><linearGradient id="qg" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${col}" stop-opacity=".28"/><stop offset="1" stop-color="${col}" stop-opacity="0"/></linearGradient></defs>
    ${ticks.map(v => `<line x1="${L}" x2="${W - Rr}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${W - Rr + 8}" y="${y(v) + 4}" font-size="12" fill="var(--dim)" font-family="var(--mono)">${fmt(v)}</text>`).join("")}
    ${h.v.map((v, i) => `<rect x="${x(i) - bw / 2}" y="${VB - v / vmax * 50}" width="${bw}" height="${v / vmax * 50}" fill="var(--line2)"/>`).join("")}
    ${R === "1G" ? `<line x1="${L}" x2="${W - Rr}" y1="${y(base)}" y2="${y(base)}" stroke="var(--mut)" stroke-dasharray="3 4"/><text x="${W - Rr + 8}" y="${y(base) - 6}" font-size="11" fill="var(--mut)">prec.</text>` : ""}
    <path d="M${pts}L${x(n - 1)},${PB}L${x(0)},${PB}Z" fill="url(#qg)"/>
    <path d="M${pts}" fill="none" stroke="${col}" stroke-width="2.2" stroke-linejoin="round"/>
    ${xt.map((i, k) => `<text x="${x(i)}" y="${HT - 1}" font-size="12" fill="var(--dim)" text-anchor="${["start", "middle", "middle", "end"][k]}">${esc(lab(i))}</text>`).join("")}
    <g id="xh" style="display:none"><line id="xl" y1="${T0}" y2="${VB}" stroke="var(--fg)" stroke-opacity=".5" stroke-dasharray="3 3"/><circle id="xc" r="5" fill="${col}" stroke="var(--bg)" stroke-width="2"/></g>
    <rect x="0" y="0" width="${W}" height="${HT}" fill="transparent" id="hit"/>
  </svg>`;
  const svg = $("qsvg"), defLabel = R === "1G" ? "oggi" : "nel periodo";
  header(h.c[n - 1], base, defLabel);
  const move = ev => {
    const p = ev.touches ? ev.touches[0] : ev, r = svg.getBoundingClientRect();
    const i = Math.max(0, Math.min(n - 1, Math.round(((p.clientX - r.left) / r.width * W - L) / (W - L - Rr) * (n - 1))));
    $("xh").style.display = ""; $("xl").setAttribute("x1", x(i)); $("xl").setAttribute("x2", x(i));
    $("xc").setAttribute("cx", x(i)); $("xc").setAttribute("cy", y(h.c[i]));
    header(h.c[i], base, "");
    $("qtip").innerHTML = `${esc(h.t[i])} · Ap ${fmt(h.o[i])} · Max ${fmt(h.h[i])} · Min ${fmt(h.l[i])} · Ch ${fmt(h.c[i])} · Vol ${big(h.v[i])}`;
  };
  const leave = () => { $("xh").style.display = "none"; header(h.c[n - 1], base, defLabel); $("qtip").textContent = "Tocca o passa sopra il grafico per vedere i prezzi."; };
  svg.addEventListener("mousemove", move); svg.addEventListener("mouseleave", leave);
  svg.addEventListener("touchstart", move, {passive: true}); svg.addEventListener("touchmove", move, {passive: true}); svg.addEventListener("touchend", leave);
}

function tabs() {
  $("rt").innerHTML = RANGES.map(r => `<button data-r="${r}" class="${r === R ? "on" : ""}">${r}</button>`).join("");
  document.querySelectorAll("[data-r]").forEach(b => b.onclick = () => { R = b.dataset.r; tabs(); loadChart(); });
}

async function loadQuote() {
  try { renderQuote(await api("/api/quote?t=" + encodeURIComponent(T))); }
  catch (e) { if (!Q) $("qn").textContent = e.status === 404 ? "Titolo non disponibile" : "Errore nel caricare il titolo"; }
}
async function loadChart() {
  $("qchart").innerHTML = '<div class="loading"><span class="spin"></span>Carico il grafico…</div>';
  try { drawChart(await api(`/api/history?t=${encodeURIComponent(T)}&r=${R}`)); }
  catch (e) { $("qchart").innerHTML = `<p class="mut">Grafico non disponibile: ${esc(e.message)}</p>`; }
}

/* ---------- report card ---------- */
const ita = (v, d = 1) => v.toLocaleString("it-IT", {maximumFractionDigits: d});
const SUBJ = [
  ["value", "Valore", "10 = la più economica rispetto agli utili", f => f.loss ? "È in perdita: non ha un P/E" : f.pe ? `P/E ${ita(f.pe)}: costa ${ita(f.pe)} volte gli utili di un anno` : ""],
  ["momentum", "Momentum", "10 = il prezzo è salito di più", f => f.ret12 != null ? `Nell'anno fino a un mese fa: ${sgn(f.ret12, 0)}%` : ""],
  ["quality", "Qualità degli utili", "10 = utili che crescono di più e in modo regolare", f => [f.eps_growth != null ? `utili ${sgn(f.eps_growth, 0)}% in un anno` : "", f.reports ? `sopra le attese ${f.beats} volte su ${f.reports}` : ""].filter(Boolean).join(" · ")],
  ["calm", "Stabilità del prezzo", "10 = la più calma, quindi meno rischio", f => f.beta != null ? `Beta ${ita(f.beta, 2)}: quando la borsa si muove dell'1%, in media lei si muove del ${ita(f.beta, 2)}%` : ""],
];
async function loadCard() {
  let d;
  try { d = await api("/api/scorecard?t=" + encodeURIComponent(T)); }
  catch { $("pg").innerHTML = '<span class="mut">Pagella non disponibile in questo momento.</span>'; return; }
  if (!d.card) { $("pg").innerHTML = '<span class="mut">Ancora nessuna pagella per questa azione.</span>'; return; }
  $("pgs").textContent = `Voti da 1 a 10 rispetto a ${d.universe} azioni, quasi tutte dell'S&P 500 · dati del ${new Date(d.as_of).toLocaleDateString("it-IT", {day: "numeric", month: "long"})}`;
  $("pg").innerHTML = `<div class="pgrid">${SUBJ.map(([k, name, hint, fact]) => {
    const g = d.card.grades[k], f = fact(d.card.facts);
    return `<div class="subj"><div class="sh"><b>${name}</b><span class="gr">${g ? g.grade : "—"}</span></div>
      <div class="cbar"><i style="width:${g ? g.grade * 10 : 0}%;background:var(--acc)"></i></div>
      <div class="mut">${g ? hint : "Troppo pochi dati per dare un voto"}</div>${f ? `<div class="fc">${esc(f)}</div>` : ""}</div>`;
  }).join("")}</div>
  <p class="mut" style="margin:14px 0 0">La pagella descrive l'azione com'è oggi, non prevede se salirà: nelle nostre prove questi voti non hanno indovinato i mesi dopo. Un voto basso in Valore vuol dire "cara", non "cattiva". Il P/E usa gli utili totali: un trimestre con guadagni eccezionali può far sembrare un'azione più economica di com'è.</p>`;
}
loadCard();

tabs();
loadQuote().then(loadChart);
setInterval(() => {
  loadQuote();
  const scrubbing = $("xh") && $("xh").style.display !== "none";
  if (R === "1G" && !scrubbing) api(`/api/history?t=${encodeURIComponent(T)}&r=1G`).then(drawChart).catch(() => {});
}, 30000);

let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => H && drawChart(H), 200); });
