/* Keeps a copy of the pages in the browser, so they open at once even while the free
   server is waking up. The copy is refreshed in the background at every visit. */
const CACHE = "market-signal-v4";
const SHELL = ["/", "/app.js", "/style.css", "/titolo.html", "/titolo.js", "/portafoglio.html", "/portfolio.js", "/how.html", "/classifica.html", "/classifica.js"];
const ours = r => r.ok && r.headers.get("X-Market-Signal");
self.addEventListener("install", e => {
  self.skipWaiting();
  e.waitUntil(caches.open(CACHE).then(c => Promise.all(SHELL.map(async p => {
    const r = await fetch(p);
    if (ours(r)) await c.put(self.location.origin + p, r);
  }))));
});
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin || u.pathname.startsWith("/api/")) return;
  const key = u.origin + u.pathname;   // titolo.html?t=... is always the same page
  const fresh = fetch(e.request).then(async r => {
    if (ours(r)) await (await caches.open(CACHE)).put(key, r.clone());
    return r;
  });
  e.waitUntil(fresh.catch(() => {}));
  e.respondWith(caches.open(CACHE).then(c => c.match(key)).then(hit => hit || fresh));
});
