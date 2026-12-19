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
