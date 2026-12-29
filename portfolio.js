/* Portafoglio di prova: uses helpers from app.js ($, esc, pc, sgn, api, line). */
const usd = v => v.toLocaleString("it-IT", {maximumFractionDigits: 0, useGrouping: "always"}) + " $";
const dd = d => new Date(d).toLocaleDateString("it-IT", {day: "numeric", month: "long", year: "numeric"});
const dm = d => new Date(d).toLocaleDateString("it-IT", {month: "short", year: "2-digit"});
const cc = v => v > 0 ? "pos" : v < 0 ? "neg" : "";
const stat = (k, v, cls, sub) => `<div class="stat"><div class="k">${k}</div><div class="v ${cls}">${v}</div><div class="s">${sub}</div></div>`;

function nums(a) {
  const n = a.strat.length - 1, ts = a.strat[n] / a.strat[0] - 1, tb = a.bench[n] / a.bench[0] - 1;
  return stat("Seguendo il modello", sgn(ts) + "%", cc(ts), `${usd(a.strat[n])} da ${usd(a.strat[0])}`) +
         stat("Compra e tieni", sgn(tb) + "%", cc(tb), `${usd(a.bench[n])} da ${usd(a.bench[0])}`);
}

function positions(list) {
  if (!list.length) return '<p class="mut">Nessuna posizione aperta.</p>';
  return `<table><tr><th>Titolo</th><th>Mossa</th><th class="hm">Entrata</th><th>Ora</th><th>Risultato</th></tr>${list.map(q => {
    const c = q.currency === "EUR" ? " €" : " $";
    return `<tr><td><a href="titolo.html?t=${encodeURIComponent(q.ticker)}">${esc(q.name)}</a></td><td><span class="side ${q.side > 0 ? "L" : "S"}">${q.side > 0 ? "Compra" : "Short"}</span></td><td class="hm">${q.entry.toLocaleString("it-IT")}${c}</td><td>${q.now.toLocaleString("it-IT")}${c}</td><td class="${cc(q.pnl)}">${sgn(q.pnl)}%</td></tr>`;
  }).join("")}</table>`;
}

function render(d) {
  const f = d.forward, p = d.past;
  if (f && f.periods.length) {
    const last = new Date(f.periods[f.periods.length - 1].from); last.setMonth(last.getMonth() + 1, 1);
    $("fsub").textContent = `Partito il ${dd(f.start)}, con i dati disponibili quel giorno. Ultimo prezzo: ${dd(d.as_of)}. Si ribilancia il primo giorno di borsa di ogni mese, il prossimo a ${last.toLocaleDateString("it-IT", {month: "long"})}. Il risultato di uno short è positivo se il titolo scende.`;
    const L = f.open.filter(x => x.side > 0).length;
    $("fnum").innerHTML = nums(f) + stat("Posizioni", `${L} / ${f.open.length - L}`, "", "comprate / allo scoperto");
    $("fpos").innerHTML = positions(f.open);
  } else { $("fsub").textContent = "Il portafoglio parte al prossimo ribilanciamento."; $("fnum").innerHTML = ""; }

  if (p && p.periods.length) {
    line($("pc"), p.dates.map(x => x.slice(0, 7)), [{v: p.strat, c: "var(--acc)", n: "Seguendo il modello"}, {v: p.bench, c: "var(--mut)", n: "Compra e tieni", w: 1.5}], v => (v / 1000).toFixed(1).replace(".", ",") + "k $");
    const n = p.strat.length - 1, ts = p.strat[n] / p.strat[0] - 1, tb = p.bench[n] / p.bench[0] - 1;
    const win = p.periods.filter(x => x.strat > x.bench).length;
    $("pnum").innerHTML = nums(p) + stat("Mesi vinti", `${win} su ${p.periods.length}`, "", ts > tb ? "ha reso di più, ma un anno è poco per dire che funziona" : "ha reso meno di compra e tieni");
    $("pmon").innerHTML = `<table><tr><th>Mese</th><th>Compra / short</th><th>Modello</th><th>Compra e tieni</th></tr>${p.periods.map(x => `<tr><td>${dm(x.from)}</td><td>${x.longs} / ${x.shorts}</td><td class="${cc(x.strat)}">${sgn(x.strat)}%</td><td class="${cc(x.bench)}">${sgn(x.bench)}%</td></tr>`).join("")}</table>`;
  }
  $("limits").innerHTML = `<p><b>Costi.</b> Tolgo lo ${pc(d.cost, 1)} del portafoglio a ogni ribilanciamento. Interessi per lo scoperto e tasse non ci sono: nella realtà costerebbe di più.</p>
    <p><b>Valute.</b> Rheinmetall è in euro e non lo converto: conta solo quanto sale o scende il titolo.</p>
    <p><b>Titoli nuovi.</b> Anthropic e SpaceX entrano solo quando hanno abbastanza giorni di prezzi.</p>
    <p><b>Pochi mesi.</b> Dodici mesi sono pochi: un buon risultato può essere fortuna e uno cattivo sfortuna.</p>`;
}

async function loadPaper() {
  try { render(await api("/api/paper")); }
  catch (e) {
    $("fsub").innerHTML = e.loading ? '<span class="loading" style="padding:0"><span class="spin"></span>Scarico i prezzi e ricostruisco il portafoglio (circa un minuto)…</span>' : "Errore: " + esc(e.message) + " · riprovo…";
    setTimeout(loadPaper, 6000);
  }
}
loadPaper();

/* ---------- the challenge between the two models ---------- */
const MODEL = {site: "Modello del sito", goldman: "Replica Goldman"};
const move = v => `<span class="side ${v >= 0 ? "L" : "S"}">${v >= 0 ? "SU" : "GIÙ"}</span>`;

function signalTable(r, names) {
  const a = r.scores.site, b = r.scores.goldman, res = r.result ? r.result.ret : null;
  return `<div class="scroll" style="margin-top:14px"><table><tr><th>Titolo</th><th>Sito</th><th>Goldman</th>${res ? "<th>Prezzo da allora</th>" : ""}</tr>${Object.keys(names).filter(t => t in a).map(t =>
    `<tr><td><a href="titolo.html?t=${encodeURIComponent(t)}">${esc(names[t])}</a></td><td>${move(a[t])}</td><td>${move(b[t])}</td>${res ? `<td class="${cc(res[t])}">${res[t] == null ? "—" : sgn(res[t]) + "%"}</td>` : ""}</tr>`).join("")}</table></div>`;
}

function renderChallenge(d) {
  const k = d.standing, open = d.rounds.find(r => !r.closed), done = d.rounds.filter(r => r.closed);
  let h = "";
  if (!d.rounds.length) {
    h = `<p><b>Si parte il primo giorno di borsa di gennaio.</b> Quelli sotto sono i segnali di prova del ${dd(d.preview.date)}: non contano nella sfida.</p>${signalTable(d.preview, d.names)}`;
  } else {
    const m = k.models, now = open && open.result;
    const cash = n => m[n].cash * (1 + (now ? now.models[n].port : 0)), bench = k.bench * (1 + (now ? now.bench : 0));
    h = `<div class="pfnum">${["site", "goldman"].map(n => stat(MODEL[n], usd(cash(n)), cc(cash(n) - 10000), m[n].hit == null ? "azioni indovinate: dal primo mese chiuso" : `azioni indovinate ${pc(m[n].hit, 1)} (50% = a caso)`)).join("")}${stat("Compra e tieni", usd(bench), cc(bench - 10000), "le stesse azioni, senza modello")}</div>
      <p style="margin:14px 0 0"><b>${!k.decided ? `Nessun vincitore ancora: ${k.months === 1 ? "1 mese chiuso" : k.months + " mesi chiusi"} su almeno ${k.need}.` : k.use === "goldman" ? "La replica Goldman è avanti su tutte e due le misure: è lei il modello da usare." : "La replica Goldman non è avanti su tutte e due le misure: resta il modello del sito."}</b></p>
      ${open ? `<p class="mut" style="margin:6px 0 0">Mese in corso, segnali del ${dd(open.date)}. Prezzi del ${dd(d.as_of)}.</p>${signalTable(open, d.names)}` : ""}
      ${done.length ? `<div class="scroll" style="margin-top:14px"><table><tr><th>Mese</th><th>Sito</th><th>Goldman</th><th>Compra e tieni</th></tr>${done.map(r => `<tr><td>${dm(r.date)}</td>${["site", "goldman"].map(n => `<td class="${cc(r.result.models[n].port)}">${sgn(r.result.models[n].port)}%</td>`).join("")}<td class="${cc(r.result.bench)}">${sgn(r.result.bench)}%</td></tr>`).join("")}</table></div>` : ""}`;
  }
  $("sf").innerHTML = h + `<p class="mut" style="margin:14px 0 0"><b>Regola, fissata il 29 dicembre 2026:</b> la replica Goldman sostituisce il modello del sito solo se, dopo almeno ${k.need} mesi chiusi, è avanti sia nelle azioni indovinate (su tutte e 89) sia nei soldi (sulle tue 12). Anche allora può essere fortuna: sei mesi sono pochi. SU nella replica vuol dire "meglio della metà delle altre azioni". Anthropic entra nella sfida quando avrà almeno 60 giorni di prezzi. Per SpaceX, Tempus AI e Rheinmetall la replica ha meno dati, quindi è meno affidabile.</p>`;
}

(async () => {
  try { renderChallenge(await api("/api/sfida")); }
  catch { $("sf").innerHTML = '<span class="mut">I dati della sfida non sono disponibili in questo momento.</span>'; }
})();
