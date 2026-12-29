/* Ranking page: uses helpers from app.js ($, esc, pc, sgn, num, api, saved, rrange, RISK, ARW). */
const page = t => `titolo.html?t=${encodeURIComponent(t)}`;
const risk = k => k ? `<div class="risk ${k.level}"><b>${RISK[k.level]}</b><span>${rrange(k)}</span></div>` : "";

function pick(x, up) {
  return `<a class="stocklink" href="${page(x.ticker)}"><div class="card ${up ? "UP" : "DOWN"}">
    <div class="eyebrow">${up ? "Salirà di più" : "Scenderà di più"}</div>
    <div class="call ${up ? "UP" : "DOWN"}" style="gap:14px"><div class="arrow" style="width:46px;height:46px;font-size:24px">${ARW[up ? "UP" : "DOWN"]}</div><div class="word" style="font-size:32px;line-height:1.1">${esc(x.name)}</div></div>
    <p class="lead">${x.price.toLocaleString("it-IT", {maximumFractionDigits: 2})}${x.ticker.endsWith(".DE") ? " €" : " $"} · probabilità di battere l'indice <b>${pc(x.prob_up, 0)}</b> (${sgn(x.edge)} punti rispetto alla media)</p>
    ${risk(x.risk)}
    ${x.few_data ? `<span class="tag">Nuova · solo ${x.days_of_data} gg di dati: poco affidabile</span>` : ""}
  </div></a>`;
}

function table(list) {
  return `<table><tr><th>Azione</th><th>Batte l'indice</th><th>Quanto può muoversi</th></tr>${list.map(x =>
    `<tr><td>${x.mine ? `<a href="${page(x.ticker)}">${esc(x.name)}</a>` : esc(x.name)}</td><td>${pc(x.prob_up, 0)} <span class="mut">(${sgn(x.edge)})</span></td><td>${x.risk ? rrange(x.risk) : "—"}</td></tr>`).join("")}</table>`;
}

function check(k, who) {
  if (!k) return "";
  const p = v => (v >= 0 ? "+" : "−") + num(Math.abs(v), 2) + "%", c = v => v > 0 ? "pos" : "neg", one = k.n === 1;
  const box = (a, v, s, cls = "") => `<div class="stat"><div class="k">${a}</div><div class="v ${cls}">${v}</div><div class="s">${s}</div></div>`;
  const gap = k.top_pct - k.low_pct;
  const verdict = gap <= 0 ? `Finora la classifica ha sbagliato verso: ${one ? "la prima ha" : "le prime hanno"} fatto in media peggio ${one ? "dell'ultima" : "delle ultime"}.`
    : k.gap_t < 2 ? `${one ? "La prima ha" : "Le prime hanno"} fatto in media meglio ${one ? "dell'ultima" : "delle ultime"}, ma la differenza è così piccola che può essere fortuna.`
    : `${one ? "La prima ha" : "Le prime hanno"} fatto meglio ${one ? "dell'ultima" : "delle ultime"} e la differenza difficilmente è solo fortuna.`;
  return `<div class="eyebrow" style="margin-top:18px">${who}</div><div class="stats">
    ${box(one ? "La prima" : `Le prime ${k.n}`, p(k.top_pct), "media al mese contro l'indice", c(k.top_pct))}
    ${box(one ? "L'ultima" : `Le ultime ${k.n}`, p(k.low_pct), "media al mese contro l'indice", c(k.low_pct))}
    ${box(one ? "Prima meglio dell'ultima" : "Prime meglio delle ultime", pc(k.top_beats_low, 0), `dei ${k.months} mesi; 50% = a caso`)}
    ${box("Ha trovato la migliore", pc(k.best_found, 0), `dei mesi; a caso ${pc(k.chance, 0)}`)}
    ${box("Ha trovato la peggiore", pc(k.worst_found, 0), `dei mesi; a caso ${pc(k.chance, 0)}`)}
  </div><p style="margin:12px 0 0"><b>${verdict}</b></p>`;
}

function renderRank(st) {
  const s = st.stocks, r = st.ranking, k = st.evaluation && st.evaluation.picks || {};
  if (!r) return false;                                   // saved copy from before this page existed
  $("rk-date").textContent = `Prezzi del ${new Date(st.as_of).toLocaleDateString("it-IT", {day: "numeric", month: "long", year: "numeric"})}.`;
  $("rk-mine").innerHTML = pick(s[0], true) + pick(s[s.length - 1], false);
  $("rk-note").textContent = "\"Salirà\" e \"scenderà\" vogliono dire meglio o peggio dell'S&P 500: se tutta la borsa scende può scendere anche la prima, se sale può salire anche l'ultima. L'intervallo dice quanto può muoversi il prezzo, non in che direzione.";
  $("rk-allh").textContent = `Tra tutte le ${r.total} azioni che il modello conosce`;
  $("rk-top").innerHTML = table(r.top); $("rk-low").innerHTML = table(r.low);
  $("rk-check").innerHTML = check(k.yours, "Solo le tue azioni") + check(k.all, "Tutte le azioni") +
    '<p class="mut" style="margin:12px 0 0">Costi, tasse e interessi per lo scoperto non sono inclusi. Le azioni sono grandi aziende di oggi, quindi il passato sembra un po\' migliore di com\'era.</p>';
  return true;
}

async function loadRank() {
  const old = saved("/api/stocks");
  if (old && renderRank(old.j)) stale("rank", old.t);
  try { renderRank(await api("/api/stocks")); stale("rank"); }
  catch (e) {
    if (!old || !old.j.ranking) $("rk-note").innerHTML = e.loading ? '<span class="spin"></span> Il server si sta svegliando e ricalcola il modello (qualche minuto)…' : "Errore: " + esc(e.message) + " · riprovo…";
    setTimeout(loadRank, 6000);
  }
}
loadRank();
