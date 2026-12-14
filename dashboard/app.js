// Token Launch Radar dashboard. Static page, no network, no framework:
// everything renders from window.RADAR (data.js), which main.ts computed
// from the sealed snapshot in the same run that wrote board.json.
//
// The three model pieces, stated where a reader can check them:
//   impliedValue  — TVL x sector mcap/TVL multiple (shrunk p25/p50/p75),
//                   momentum- and age-adjusted; the interval is the point.
//   launchProbability — cross-validated logistic model of "records a token"
//                   on the snapshot cross-section; a propensity proxy.
//   farmEvPerHour — P x FDV x pool share x user share, minus gas and
//                   capital opportunity cost, over the hours it takes.
// The calculator below re-runs farmEvPerHour in the browser with the
// reader's own capital, hours, horizon and risk appetite.

'use strict';
const R = window.RADAR;
const $ = (sel, el) => (el || document).querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function fmtUsd(n) {
  const sign = n < 0 ? '-' : '';
  const a = Math.abs(n);
  if (a >= 1e9) return `${sign}$${(a / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${sign}$${(a / 1e6).toFixed(a >= 1e8 ? 0 : 1)}M`;
  if (a >= 1e3) return `${sign}$${(a / 1e3).toFixed(a >= 1e5 ? 0 : 1)}K`;
  return `${sign}$${a.toFixed(a < 10 ? 2 : 0)}`;
}
const fmtPct = (p, dp = 0) => `${(p * 100).toFixed(dp)}%`;
const fmtSigned = (n, dp = 1) => `${n >= 0 ? '+' : ''}${n.toFixed(dp)}`;

// ------------------------------------------------------------- farm economics
// Same formula as lib/model.ts farmEconomics; keep the two in step.
const RISK = {
  cautious: { poolShare: 0.05, activityBoost: 2, label: 'Cautious · 5% pool · 2x' },
  balanced: { poolShare: 0.1, activityBoost: 4, label: 'Balanced · 10% pool · 4x' },
  aggressive: { poolShare: 0.15, activityBoost: 7, label: 'Aggressive · 15% pool · 7x' },
};
function farmEv(row, p) {
  const risk = RISK[p.risk] || RISK.balanced;
  const share = Math.min((risk.activityBoost * p.capital) / Math.max(row.tvl, 1), 0.002);
  const gross = row.prob * row.fdv * risk.poolShare * share;
  const costs = row.farm.gasUsd + p.capital * R.assumptions.oppCostAnnual * (p.horizon / 12);
  const hours = row.farm.minutes / 60 + p.hours * p.horizon * 4.345;
  const net = gross - costs;
  return { share, gross, costs, net, hours, perHour: net / hours };
}

// ------------------------------------------------------------------- routing
function route() {
  const hash = location.hash.replace(/^#\/?/, '');
  const [path, query] = hash.split('?');
  const params = new URLSearchParams(query || '');
  const parts = path.split('/').filter(Boolean);
  if (parts[0] === 'p' && parts[1]) return { view: 'detail', slug: decodeURIComponent(parts[1]), params };
  if (parts[0] === 'model') return { view: 'model', params };
  if (parts[0] === 'universe') return { view: 'universe', params };
  return { view: 'board', params };
}

function header(view) {
  const m = R.meta;
  const tab = (href, label, key) => `<a href="${href}" class="${view === key ? 'on' : ''}">${label}</a>`;
  return `<header class="top"><div class="top-in">
    <svg class="mark" width="44" height="44" viewBox="0 0 44 44" aria-hidden="true">
      <circle cx="22" cy="22" r="20" fill="none" stroke="#1d2a36" stroke-width="2"/>
      <circle cx="22" cy="22" r="13" fill="none" stroke="#27394a" stroke-width="1.5"/>
      <circle cx="22" cy="22" r="6" fill="none" stroke="#27394a" stroke-width="1.5"/>
      <path d="M22 22 L38 8 A20 20 0 0 1 42 22 Z" fill="#2dd4bf" opacity="0.25"/>
      <line x1="22" y1="22" x2="38" y2="8" stroke="#2dd4bf" stroke-width="2"/>
      <circle cx="30" cy="15" r="2.6" fill="#fbbf24"/>
      <circle cx="16" cy="30" r="2" fill="#2dd4bf"/>
      <circle cx="22" cy="22" r="2" fill="#e6edf3"/>
    </svg>
    <div>
      <h1>Token Launch <span class="thin">Radar</span></h1>
      <p class="tagline">Every protocol in the sealed DefiLlama snapshot of ${esc(m.asOf)}, accounted for:
      ${m.counts.live} already record a token, ${m.counts.ranked} record none and are ranked by implied value,
      ${m.counts.aside} are set aside as wrapped, bridged, versioned or exchange products. Watchlist coverage
      ${m.watchlist}/${m.watchlist}.</p>
    </div>
    <nav class="tabs">${tab('#/board', 'Board', 'board')}${tab('#/model', 'Model', 'model')}${tab('#/universe', 'Universe', 'universe')}</nav>
  </div></header>`;
}

function footer() {
  return `<footer>Snapshot: ${esc(R.meta.source)}. “Records no token” means the snapshot carries no
  gecko_id or symbol for the protocol — it may still have a token DefiLlama does not record.
  Implied values, probabilities and expected values are this entry's model claims, not promises;
  farming any protocol risks the deposit itself. Method and validation on the Model page.</footer>`;
}

// --------------------------------------------------------------------- board
const boardState = {
  q: '', category: 'all', watchOnly: false, minProb: 0,
  sort: 'rank', dir: 1,
  capital: R.assumptions.capitalUsd, hours: R.assumptions.upkeepHoursPerWeek,
  horizon: R.assumptions.horizonMonths, risk: 'balanced', calcOn: false,
};

function boardRows() {
  const s = boardState;
  let rows = R.rows.filter((r) =>
    (s.category === 'all' || r.category === s.category) &&
    (!s.watchOnly || r.watch) &&
    r.prob >= s.minProb &&
    (s.q === '' || `${r.name} ${r.slug} ${r.category}`.toLowerCase().includes(s.q)));
  const evOf = (r) => farmEv(r, s).perHour;
  const key = {
    rank: (r) => r.rank, tvl: (r) => r.tvl, fdv: (r) => r.fdv,
    prob: (r) => r.prob, ev: evOf, farm: (r) => r.farm.depositUsd,
  }[s.sort] || ((r) => r.rank);
  rows = [...rows].sort((a, b) => (key(a) - key(b)) * s.dir || a.rank - b.rank);
  return rows;
}

function probBar(p) {
  return `<div class="num">${fmtPct(p)}</div><div class="bar prob"><i style="width:${Math.round(p * 100)}%"></i></div>`;
}

function boardTable() {
  const s = boardState;
  const rows = boardRows();
  const arrow = (k) => (s.sort === k ? ` <span class="arr">${s.dir > 0 ? '▲' : '▼'}</span>` : '');
  const th = (k, label, cls = '') => `<th class="${cls}" data-sort="${k}">${label}${arrow(k)}</th>`;
  const body = rows.map((r) => {
    const ev = farmEv(r, s);
    return `<tr data-slug="${esc(r.slug)}">
      <td class="l rank">${r.rank}</td>
      <td class="l"><span class="pname">${esc(r.name)}</span> ${r.watch ? '<span class="chip watch">WATCHLIST</span>' : ''}
        <div class="psub"><span class="chip">${esc(r.category)}</span> ${r.chains.length} chain${r.chains.length === 1 ? '' : 's'} · ${r.ageYears === null ? 'age unreported' : `${r.ageYears.toFixed(1)}y tracked`} · 7d ${r.change7d === null ? 'n/a' : `${fmtSigned(r.change7d)}%`}</div></td>
      <td class="num">${fmtUsd(r.tvl)}</td>
      <td><div class="fdv">${fmtUsd(r.fdv)}</div><div class="interval">${fmtUsd(r.fdvLo)} – ${fmtUsd(r.fdvHi)}</div></td>
      <td>${probBar(r.prob)}</td>
      <td><div class="ev ${ev.perHour >= 0 ? 'pos' : 'neg'}">${fmtUsd(ev.perHour)}/h</div>
        <div class="interval">net ${fmtUsd(ev.net)}</div></td>
      <td class="num">${fmtUsd(r.farm.depositUsd)}<div class="interval">gas ${fmtUsd(r.farm.gasUsd)} · ${r.farm.minutes} min</div></td>
    </tr>`;
  }).join('');
  const positive = R.rows.filter((r) => farmEv(r, s).perHour > 0).length;
  return `<p class="showing">Showing ${rows.length} of ${R.rows.length} ranked pre-token protocols ·
    EV at ${fmtUsd(s.capital)} capital, ${s.hours} h/week upkeep, ${s.horizon}-month horizon, ${esc(RISK[s.risk].label.toLowerCase())} ·
    ${positive} of ${R.rows.length} clear a positive EV/hour under these assumptions. Click a row for its farm plan.</p>
  <table class="board"><thead><tr>
    ${th('rank', '#', 'l')}${th('rank', 'Protocol', 'l')}${th('tvl', 'TVL')}${th('fdv', 'Implied FDV (p25–p75)')}
    ${th('prob', 'P(launch)')}${th('ev', 'Farm EV/hour')}${th('farm', 'Deposit · cost')}
  </tr></thead><tbody>${body || '<tr><td colspan="7" class="l muted">No protocol matches these filters.</td></tr>'}</tbody></table>`;
}

function renderBoard(params) {
  const s = boardState;
  // Deep-linkable state (also how the calculator screenshot is taken).
  if (params.has('capital')) { s.capital = Number(params.get('capital')) || s.capital; s.calcOn = true; }
  if (params.has('hours')) s.hours = Number(params.get('hours')) || s.hours;
  if (params.has('horizon')) s.horizon = Number(params.get('horizon')) || s.horizon;
  if (params.has('risk') && RISK[params.get('risk')]) s.risk = params.get('risk');
  if (params.has('sort')) { s.sort = params.get('sort'); s.dir = s.sort === 'rank' ? 1 : -1; }
  if (params.has('cat')) s.category = params.get('cat');
  if (params.has('q')) s.q = params.get('q').toLowerCase();
  if (params.has('watch')) s.watchOnly = params.get('watch') === '1';

  const m = R.meta;
  const categories = [...new Set(R.rows.map((r) => r.category))].sort();
  const top = R.rows[0];
  const bestEv = [...R.rows].sort((a, b) => farmEv(b, s).perHour - farmEv(a, s).perHour)[0];
  $('#app').innerHTML = `${header('board')}<div class="wrap">
    <div class="stats">
      <div class="stat"><div class="v">${m.total}</div><div class="k">protocols scanned</div></div>
      <div class="stat"><div class="v">${m.counts.live}</div><div class="k">token already trades</div></div>
      <div class="stat hl"><div class="v">${m.counts.ranked}</div><div class="k">pre-token ranked</div></div>
      <div class="stat"><div class="v">${m.counts.aside}</div><div class="k">set aside, reasons shown</div></div>
      <div class="stat"><div class="v">${m.watchlist}/${m.watchlist}</div><div class="k">watchlist covered</div></div>
      <div class="stat"><div class="v">${fmtUsd(top.fdv)}</div><div class="k">largest implied FDV · ${esc(top.name)}</div></div>
    </div>

    <div class="panel"><div class="calc">
      <div><h3>Farm calculator</h3>
        <p>Re-prices every row for your capital and time. EV = P(launch) × FDV × pool share × your share
        of TVL, minus gas and ${fmtPct(R.assumptions.oppCostAnnual)} capital cost. Best right now:
        <a href="#/p/${esc(bestEv.slug)}">${esc(bestEv.name)}</a> at ${fmtUsd(farmEv(bestEv, s).perHour)}/h.</p></div>
      <div class="field"><label>Capital (USD)</label><input id="c-capital" type="number" min="100" step="500" value="${s.capital}"></div>
      <div class="field"><label>Upkeep (h/week)</label><input id="c-hours" type="number" min="0" step="0.25" value="${s.hours}"></div>
      <div class="field"><label>Horizon (months)</label><input id="c-horizon" type="number" min="1" max="36" step="1" value="${s.horizon}"></div>
      <div class="field"><label>Risk appetite</label><select id="c-risk">
        ${Object.entries(RISK).map(([k, v]) => `<option value="${k}" ${s.risk === k ? 'selected' : ''}>${v.label}</option>`).join('')}
      </select></div>
      <button id="c-apply">Re-rank by my EV/hour</button>
    </div></div>

    <div class="panel"><div class="controls">
      <label>Search <input id="f-q" type="search" placeholder="name, slug, category" value="${esc(s.q)}"></label>
      <label>Category <select id="f-cat"><option value="all">All categories</option>
        ${categories.map((c) => `<option ${s.category === c ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></label>
      <label><input id="f-watch" type="checkbox" ${s.watchOnly ? 'checked' : ''}> Watchlist only</label>
      <label>Min P(launch) <input id="f-prob" type="range" min="0" max="90" step="5" value="${Math.round(s.minProb * 100)}">
        <span class="num" id="f-prob-v">${fmtPct(s.minProb)}</span></label>
      <button class="ghost" id="f-reset">Reset filters</button>
    </div></div>

    <div id="board-table">${boardTable()}</div>
    ${footer()}
  </div>`;

  const refresh = () => { $('#board-table').innerHTML = boardTable(); wireBoardTable(); };
  const wireBoardTable = () => {
    document.querySelectorAll('table.board th[data-sort]').forEach((el) => {
      el.addEventListener('click', () => {
        const k = el.getAttribute('data-sort');
        if (s.sort === k) s.dir *= -1;
        else { s.sort = k; s.dir = k === 'rank' ? 1 : -1; }
        refresh();
      });
    });
    document.querySelectorAll('table.board tbody tr[data-slug]').forEach((el) => {
      el.addEventListener('click', () => { location.hash = `#/p/${el.getAttribute('data-slug')}`; });
    });
  };
  wireBoardTable();
  $('#f-q').addEventListener('input', (e) => { s.q = e.target.value.toLowerCase(); refresh(); });
  $('#f-cat').addEventListener('change', (e) => { s.category = e.target.value; refresh(); });
  $('#f-watch').addEventListener('change', (e) => { s.watchOnly = e.target.checked; refresh(); });
  $('#f-prob').addEventListener('input', (e) => {
    s.minProb = Number(e.target.value) / 100;
    $('#f-prob-v').textContent = fmtPct(s.minProb);
    refresh();
  });
  $('#f-reset').addEventListener('click', () => {
    Object.assign(s, { q: '', category: 'all', watchOnly: false, minProb: 0, sort: 'rank', dir: 1 });
    renderBoard(new URLSearchParams());
  });
  $('#c-apply').addEventListener('click', () => {
    s.capital = Math.max(100, Number($('#c-capital').value) || s.capital);
    s.hours = Math.max(0, Number($('#c-hours').value) || 0);
    s.horizon = Math.min(36, Math.max(1, Number($('#c-horizon').value) || 12));
    s.risk = $('#c-risk').value;
    s.sort = 'ev'; s.dir = -1; s.calcOn = true;
    renderBoard(new URLSearchParams());
    window.scrollTo(0, 0);
  });
}

// -------------------------------------------------------------------- detail
function intervalChart(r) {
  const lo = Math.log10(r.fdvLo) - 0.35;
  const hi = Math.log10(r.fdvHi) + 0.35;
  const pos = (v) => `${(((Math.log10(v) - lo) / (hi - lo)) * 100).toFixed(1)}%`;
  return `<div class="ichart">
    <div class="axis"></div>
    <div class="range" style="left:${pos(r.fdvLo)};width:calc(${pos(r.fdvHi)} - ${pos(r.fdvLo)})"></div>
    <div class="point" style="left:${pos(r.fdv)}"></div>
    <div class="lab top" style="left:${pos(r.fdv)}">${fmtUsd(r.fdv)}</div>
    <div class="lab" style="left:${pos(r.fdvLo)}">p25 ${fmtUsd(r.fdvLo)}</div>
    <div class="lab" style="left:${pos(r.fdvHi)}">p75 ${fmtUsd(r.fdvHi)}</div>
  </div>`;
}

function renderDetail(slug) {
  const r = R.rows.find((x) => x.slug === slug);
  if (!r) {
    $('#app').innerHTML = `${header('board')}<div class="wrap"><a class="back" href="#/board">← Board</a>
      <p>No ranked protocol with slug <span class="num">${esc(slug)}</span>. It may record a token already,
      or sit in the set-aside bucket — see the <a href="#/universe">Universe</a> page.</p>${footer()}</div>`;
    return;
  }
  const s = boardState;
  const ev = farmEv(r, s);
  const factorRows = r.factors.map((f) =>
    `<div class="factor"><span>${esc(f.label)}</span><span class="c ${f.contribution >= 0 ? 'pos' : 'neg'}">${fmtSigned(f.contribution, 2)}</span></div>`).join('');
  $('#app').innerHTML = `${header('board')}<div class="wrap">
    <a class="back" href="#/board">← Board</a>
    <div class="detail-head"><h2>${esc(r.name)}</h2>
      <span class="chip">rank #${r.rank} of ${R.rows.length}</span>
      <span class="chip">${esc(r.category)}</span>
      ${r.watch ? '<span class="chip watch">WATCHLIST</span>' : ''}
      <span class="muted">records no token in the ${esc(R.meta.asOf)} snapshot</span>
    </div>
    <div class="cards">
      <div class="card"><div class="k">TVL</div><div class="v">${fmtUsd(r.tvl)}</div>
        <div class="s">${r.chains.length} chain${r.chains.length === 1 ? '' : 's'} · 7d ${r.change7d === null ? 'unreported' : `${fmtSigned(r.change7d)}%`} (universe median ${fmtSigned(R.meta.medianChange7d)}%)</div></div>
      <div class="card"><div class="k">Implied FDV</div><div class="v">${fmtUsd(r.fdv)}</div>
        <div class="s">interval ${fmtUsd(r.fdvLo)} – ${fmtUsd(r.fdvHi)} · multiple ${r.multiple.toFixed(3)}x TVL</div></div>
      <div class="card"><div class="k">P(launch) propensity</div><div class="v">${fmtPct(r.prob)}</div>
        <div class="s">logistic model, cross-validated AUC ${R.model.probability.auc.toFixed(3)}</div></div>
      <div class="card"><div class="k">Farm EV/hour</div><div class="v ${ev.perHour >= 0 ? 'pos' : 'neg'}">${fmtUsd(ev.perHour)}</div>
        <div class="s">at ${fmtUsd(s.capital)} capital · net EV ${fmtUsd(ev.net)} over ${ev.hours.toFixed(0)} h</div></div>
    </div>
    <div class="cols">
      <div>
        <div class="panel"><h3>Farm plan</h3>
          <p class="muted" style="margin-top:0">Suggested deposit <span class="num">${fmtUsd(r.farm.depositUsd)}</span> on
          ${esc(r.farm.chain)} (cheapest of its chains) · total gas/fees about <span class="num">${fmtUsd(r.farm.gasUsd)}</span> ·
          <span class="num">${r.farm.minutes} min</span> hands-on in the first month. The deposit is principal at risk, not a cost.</p>
          <ol class="steps">${r.farm.steps.map((step) => `<li>${esc(step)}</li>`).join('')}</ol>
        </div>
        <div class="panel"><h3>Implied value interval</h3>
          ${intervalChart(r)}
          <p class="muted">Sector multiple from ${r.sectorRefN} live-token ${esc(r.category)} protocol${r.sectorRefN === 1 ? '' : 's'}
          with a market cap, shrunk toward the global distribution (median ${R.model.globalMultiple.p50.toFixed(3)}x over
          ${R.model.globalMultiple.refN} protocols). Momentum adjustment x${r.momentum.toFixed(2)},
          age adjustment x${r.ageAdj.toFixed(2)}. The interval is wide because observed multiples are wide:
          that is the honest uncertainty, not a formatting choice.</p>
        </div>
      </div>
      <div>
        <div class="panel"><h3>Why this probability</h3>
          <p class="muted" style="margin-top:0">Largest log-odds contributions for ${esc(r.name)} in the launch model:</p>
          ${factorRows || '<p class="muted">No single feature dominates; the base rate carries it.</p>'}
          <p class="muted">Cross-section propensity, not a launch date. See the <a href="#/model">Model</a> page for validation and caveats.</p>
        </div>
        <div class="panel"><h3>Expected value breakdown</h3>
          <div class="kv"><span class="k">P(launch)</span><span class="v">${fmtPct(r.prob, 1)}</span></div>
          <div class="kv"><span class="k">Implied FDV</span><span class="v">${fmtUsd(r.fdv)}</span></div>
          <div class="kv"><span class="k">Airdrop pool (${esc(RISK[s.risk].label.split(' ·')[0].toLowerCase())})</span><span class="v">${fmtUsd(r.fdv * (RISK[s.risk] || RISK.balanced).poolShare)}</span></div>
          <div class="kv"><span class="k">Your pool share</span><span class="v">${(ev.share * 100).toFixed(4)}%</span></div>
          <div class="kv"><span class="k">Gross expected value</span><span class="v">${fmtUsd(ev.gross)}</span></div>
          <div class="kv"><span class="k">Gas + capital cost</span><span class="v">-${fmtUsd(ev.costs).slice(0)}</span></div>
          <div class="kv"><span class="k">Net EV (point)</span><span class="v ${ev.net >= 0 ? 'pos' : 'neg'}">${fmtUsd(ev.net)}</span></div>
          <div class="kv"><span class="k">Net EV Monte Carlo p10–p90</span><span class="v">${fmtUsd(r.ev.p10)} … ${fmtUsd(r.ev.p90)}</span></div>
          <div class="kv"><span class="k">Hours over ${s.horizon} months</span><span class="v">${ev.hours.toFixed(1)} h</span></div>
          <p class="muted">Monte Carlo varies FDV across its interval, probability, pool share (4–14%) and
          activity boost; the median draw is ${fmtUsd(r.ev.p50)}. Change capital and risk on the board calculator.</p>
        </div>
        <div class="panel"><h3>Snapshot facts</h3>
          <div class="kv"><span class="k">Slug</span><span class="v">${esc(r.slug)}</span></div>
          <div class="kv"><span class="k">Category</span><span class="v">${esc(r.category)}</span></div>
          <div class="kv"><span class="k">Chains</span><span class="v">${esc(r.chains.slice(0, 8).join(', '))}${r.chains.length > 8 ? ` +${r.chains.length - 8} more` : ''}</span></div>
          <div class="kv"><span class="k">Tracked since</span><span class="v">${r.listedAt || 'unreported'}${r.ageYears === null ? '' : ` (${r.ageYears.toFixed(1)}y)`}</span></div>
          <div class="kv"><span class="k">Token record</span><span class="v">none recorded</span></div>
        </div>
      </div>
    </div>
    ${footer()}
  </div>`;
  window.scrollTo(0, 0);
}

// --------------------------------------------------------------------- model
function renderModel() {
  const m = R.model;
  const p = m.probability;
  const sectorRows = m.sectors.map((s) => `<tr>
    <td class="l">${esc(s.category)}</td><td>${s.refN}</td>
    <td>${s.rawP50 === null ? '—' : s.rawP50.toFixed(3)}</td>
    <td>${s.p25.toFixed(3)}</td><td><strong>${s.p50.toFixed(3)}</strong></td><td>${s.p75.toFixed(3)}</td></tr>`).join('');
  const coefRows = [...p.coefficients].sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).map((c) =>
    `<tr><td class="l">${esc(c.label)}</td><td class="${c.weight >= 0 ? 'pos' : 'neg'}">${fmtSigned(c.weight, 3)}</td></tr>`).join('');
  const calRows = p.calibration.map((b) => `<tr>
    <td>${b.lo.toFixed(1)}–${b.hi.toFixed(1)}</td><td>${b.n}</td>
    <td>${fmtPct(b.predicted)}</td><td>${fmtPct(b.observed)}</td></tr>`).join('');
  $('#app').innerHTML = `${header('model')}<div class="wrap"><div class="prose">
    <h3 style="margin-top:20px">How the radar values a token that does not exist yet</h3>
    <p>Three pieces, each derived from the snapshot's own figures. Nothing is a hand-kept list of
    names: classification reads category and name shape, valuation reads observed market caps,
    probability reads the cross-section.</p>

    <h3>1 · Universe accounting</h3>
    <p>All ${R.meta.total} protocols land in exactly one bucket. ${R.meta.counts.live} record a token
    (gecko_id or symbol present) and are separated out — their launch already happened.
    ${R.meta.counts.ranked} record no token and are ranked. ${R.meta.counts.aside} record no token but are
    set aside by rule: bridge and canonical-bridge products, liquid staking/restaking and restaked-BTC
    products, CEX venues, names carrying wrapped/staked/staking, versioned deployments (a space then
    V2, v3, 2.0…), and exchange-branded products. The <a href="#/universe">Universe</a> page lists every
    protocol with its bucket and reason. The house watchlist (${R.meta.watchlist} protocols at or above
    ${fmtUsd(R.meta.floorUsd)} TVL) is covered in full and flagged on the board; it is a floor, not a ceiling.</p>

    <h3>2 · Implied value from observed multiples</h3>
    <p class="formula">implied FDV = TVL × sector multiple × momentum × age</p>
    <p>Of the ${R.meta.counts.live} live-token protocols, ${m.globalMultiple.refN} carry a market cap.
    Their mcap/TVL multiples (winsorized to 0.002–10x) have global p25/p50/p75 of
    ${m.globalMultiple.p25.toFixed(3)} / ${m.globalMultiple.p50.toFixed(3)} / ${m.globalMultiple.p75.toFixed(3)}.
    Each category's quantiles are shrunk toward the global ones in log space with weight n/(n+6), so a
    sector with one observation borrows the global distribution instead of shouting. Momentum scales by
    seven-day TVL growth relative to the universe median (${fmtSigned(R.meta.medianChange7d)}% this snapshot),
    clamped to 0.80–1.30. Age rewards durability mildly, 0.92–1.12 by years tracked recording no token.
    The board's interval is the shrunk p25–p75: wide, because observed multiples span orders of magnitude.</p>
    <div class="panel"><h4>Sector multiples (mcap / TVL), shrunk</h4>
      <table class="plain"><thead><tr><th class="l">Category</th><th>Ref n</th><th>Raw median</th><th>p25</th><th>p50 used</th><th>p75</th></tr></thead>
      <tbody>${sectorRows}</tbody></table></div>

    <h3>3 · Launch probability, validated</h3>
    <p class="formula">logit P = b0 + w·[log TVL, age, 7d change, chain count, category, peer odds, category standing]</p>
    <p>A ridge-regularized logistic regression (λ=2 on standardized features) is fit on all
    ${R.meta.total} protocols with the label “records a token”. Beyond the base features it reads
    <strong>peer odds</strong>: the smoothed token rate among protocols whose primary chain matches,
    the best such rate across the protocol's chains, and its standing inside its category (TVL
    percentile, log TVL vs the category median, category size), plus deployment on Ethereum, Solana,
    Bitcoin or Base. Peer rates carry a base-rate prior of 10 pseudo-observations and are computed
    from the training reference set only, leave-one-out for reference rows themselves, with
    standardization moments also taken from the reference set — no label leaks into its own features,
    in cross-validation or in the walk-forward below.</p>
    <p>Stratified ${p.folds}-fold cross-validation, out-of-fold (the same protocol and seed as the
    previous version of this entry, which scored AUC 0.786 / Brier 0.188):
    <strong>AUC ${p.auc.toFixed(3)}</strong>
    (per fold ${p.perFoldAuc.map((v) => v.toFixed(3)).join(', ')}), Brier ${p.brier.toFixed(3)}
    against a base-rate Brier of ${(p.baseRate * (1 - p.baseRate)).toFixed(3)}, log-loss ${p.logLoss.toFixed(3)}.
    Repeated over ${p.repeated.seeds} seeds the same protocol gives AUC
    ${p.repeated.aucMean.toFixed(3)} ± ${p.repeated.aucSd.toFixed(3)} and Brier
    ${p.repeated.brierMean.toFixed(3)} ± ${p.repeated.brierSd.toFixed(3)}, so the headline is not a
    seed fluke. Base rate ${fmtPct(p.baseRate)} record a token. Applied to the pre-token set, the
    probability is a propensity proxy: protocols that look like ones that already launched.</p>
    <div class="panel"><h4>Walk-forward by listing cohort (train on earlier cohorts, test on the next year)</h4>
      <table class="plain"><thead><tr><th class="l">Test cohort</th><th>Train n</th><th>Test n</th><th>Test base rate</th><th>AUC</th><th>Brier</th></tr></thead>
      <tbody>${p.walkForward.map((w) => `<tr><td class="l">${w.testYear}</td><td>${w.trainN}</td><td>${w.testN}</td><td>${fmtPct(w.baseRate)}</td><td>${w.auc.toFixed(3)}</td><td>${w.brier.toFixed(3)}</td></tr>`).join('')}</tbody></table>
      <p class="muted">Cohort generalization is far weaker than the cross-section: token rates fall
      steeply by listing year (about 79% for 2021–23 cohorts, 31% for 2026), so a model trained on
      older cohorts is miscalibrated for newer ones and ranking power drops with it. Protocols with no
      listing date sit out this test. The label is current token status, not a launch event, so this
      measures drift, not a launch hazard — it is shown because it is the honest bound on how far the
      cross-sectional probability should be trusted for young protocols.</p></div>
    <div class="cols">
      <div class="panel"><h4>Coefficients (standardized)</h4>
        <table class="plain"><thead><tr><th class="l">Feature</th><th>Weight</th></tr></thead><tbody>${coefRows}</tbody></table>
        <p class="muted">Intercept ${fmtSigned(p.intercept, 3)}. Category and age carry the most weight:
        lending and DEX protocols usually have tokens, risk curators and capital allocators usually do
        not yet, and the longer a protocol has run the more likely a token exists — which is also why
        old tokenless protocols score low.</p></div>
      <div class="panel"><h4>Calibration (out-of-fold)</h4>
        <table class="plain"><thead><tr><th>Predicted bin</th><th>n</th><th>Mean predicted</th><th>Observed</th></tr></thead>
        <tbody>${calRows}</tbody></table>
        <p class="muted">Predicted and observed track each other across bins; the model is not
        systematically over- or under-confident on held-out folds.</p></div>
    </div>

    <h3>4 · Farm expected value</h3>
    <p class="formula">EV = P(launch) × FDV × pool share × user share − gas − capital cost</p>
    <p>Defaults: ${fmtUsd(R.assumptions.capitalUsd)} capital, ${fmtPct(R.assumptions.poolShare)} of FDV assumed to reach
    users as an airdrop, user share = activity-boosted (${R.assumptions.activityBoost}x) capital share of TVL capped at
    0.2% of the pool, gas from the farm plan's steps at the cheapest chain's typical transaction cost,
    capital cost ${fmtPct(R.assumptions.oppCostAnnual)} a year, ${R.assumptions.upkeepHoursPerWeek} h/week upkeep over
    ${R.assumptions.horizonMonths} months. A seeded 500-draw Monte Carlo per protocol varies FDV across its
    interval, probability (logit noise), pool share (4–14%) and activity boost, giving the p10–p90 net-EV
    interval on each detail page. Most rows are EV-negative at small capital: that is the arithmetic of
    sharing a pool with billions in TVL, and the calculator exists to find where it turns.</p>

    <div class="caveat"><strong>Caveats, plainly.</strong> The cross-section is not a launch hazard:
    “records a token” mixes protocols that launched years ago with ones that never will, and survivorship
    biases age upward. Only ${m.globalMultiple.refN} of ${R.meta.counts.live} live-token protocols carry a
    market cap, so sector multiples rest on a minority sample. “Records no token” is DefiLlama's record,
    not proof — a ranked protocol may already have a token the snapshot does not carry. Farm plans assume
    points-style programs reward balance, volume and tenure; a protocol may reward none of these, or
    never launch. Expected values are decision aids with wide intervals, not income forecasts.</div>
    ${footer()}
  </div></div>`;
  window.scrollTo(0, 0);
}

// ------------------------------------------------------------------ universe
const universeState = { bucket: 'all', q: '' };
function renderUniverse(params) {
  if (params.has('bucket')) universeState.bucket = params.get('bucket');
  const m = R.meta;
  const asideRows = R.aside.map((a) => `<tr><td class="l">${esc(a.label)}</td><td>${a.n}</td><td>${fmtUsd(a.tvl)}</td></tr>`).join('');
  $('#app').innerHTML = `${header('universe')}<div class="wrap">
    <div class="stats" style="grid-template-columns:repeat(4,1fr)">
      <div class="stat"><div class="v">${m.total}</div><div class="k">in snapshot</div></div>
      <div class="stat"><div class="v">${m.counts.live}</div><div class="k">live-token, separated</div></div>
      <div class="stat hl"><div class="v">${m.counts.ranked}</div><div class="k">ranked pre-token</div></div>
      <div class="stat"><div class="v">${m.counts.aside}</div><div class="k">set aside by rule</div></div>
    </div>
    <div class="panel"><h3>Why protocols are set aside</h3>
      <table class="plain"><thead><tr><th class="l">Reason</th><th>Protocols</th><th>Combined TVL</th></tr></thead>
      <tbody>${asideRows}</tbody></table>
      <p class="muted">Set aside does not mean worthless — a bridge or staking product can be excellent
      business. It means the token that matters already trades, so there is no launch to radar.
      Rules read category and name shape only; no protocol is excluded by name from a hand-kept list.</p>
    </div>
    <div class="bucketbtns" id="bucket-btns">
      ${[['all', `All ${m.total}`], ['ranked', `Ranked ${m.counts.ranked}`], ['live', `Live-token ${m.counts.live}`], ['aside', `Set aside ${m.counts.aside}`]]
        .map(([k, label]) => `<button data-bucket="${k}" class="${universeState.bucket === k ? 'on' : ''}">${label}</button>`).join('')}
      <label style="align-self:center">Search <input id="u-q" type="search" placeholder="name or category" value="${esc(universeState.q)}"></label>
    </div>
    <div id="universe-table"></div>
    ${footer()}
  </div>`;
  const draw = () => {
    const { bucket, q } = universeState;
    const rows = R.universe
      .filter((u) => (bucket === 'all' || u.bucket === bucket) &&
        (q === '' || `${u.name} ${u.category} ${u.slug}`.toLowerCase().includes(q)))
      .sort((a, b) => b.tvl - a.tvl);
    const shown = rows.slice(0, 200);
    const chip = (u) => u.bucket === 'live'
      ? `<span class="chip live">LIVE${u.symbol ? ` · ${esc(u.symbol)}` : ''}</span>`
      : u.bucket === 'ranked'
        ? `<span class="chip">RANKED #${u.rank}</span>${u.watch ? ' <span class="chip watch">WATCHLIST</span>' : ''}`
        : `<span class="chip aside">SET ASIDE</span>`;
    $('#universe-table').innerHTML = `<p class="showing">Showing ${shown.length} of ${rows.length} by TVL.</p>
      <table class="board"><thead><tr><th class="l">Protocol</th><th class="l">Category</th><th>TVL</th><th class="l">Bucket</th></tr></thead>
      <tbody>${shown.map((u) => `<tr ${u.bucket === 'ranked' ? `data-slug="${esc(u.slug)}"` : ''}>
        <td class="l"><span class="pname">${esc(u.name)}</span><div class="psub num">${esc(u.slug)}</div></td>
        <td class="l">${esc(u.category)}</td><td class="num">${fmtUsd(u.tvl)}</td><td class="l">${chip(u)}</td></tr>`).join('')}
      </tbody></table>`;
    document.querySelectorAll('#universe-table tr[data-slug]').forEach((el) => {
      el.addEventListener('click', () => { location.hash = `#/p/${el.getAttribute('data-slug')}`; });
    });
  };
  draw();
  document.querySelectorAll('#bucket-btns button[data-bucket]').forEach((el) => {
    el.addEventListener('click', () => {
      universeState.bucket = el.getAttribute('data-bucket');
      document.querySelectorAll('#bucket-btns button').forEach((b) => b.classList.toggle('on', b === el));
      draw();
    });
  });
  $('#u-q').addEventListener('input', (e) => { universeState.q = e.target.value.toLowerCase(); draw(); });
}

// ---------------------------------------------------------------------- main
function render() {
  const r = route();
  if (r.view === 'detail') renderDetail(r.slug);
  else if (r.view === 'model') renderModel();
  else if (r.view === 'universe') renderUniverse(r.params);
  else renderBoard(r.params);
  $('#app').setAttribute('aria-busy', 'false');
}
window.addEventListener('hashchange', render);
render();
