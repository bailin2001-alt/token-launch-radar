# Token Launch Radar

[![make.fun competition](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/bailin2001-alt/token-launch-radar/rank.svg)](https://make.fun/bounty/token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/bailin2001-alt/token-launch-radar/reward.svg)](https://make.fun/bounty/token-radar-01)

An entry for make.fun's **token-radar-01** bounty ("Build the best token launch radar"),
built for the competition on make.fun. It reads the sealed DefiLlama snapshot
(758 protocols, fetched 2026-11-14), accounts for every protocol in it, ranks the
pre-token ones by implied value, estimates each one's launch propensity, prices
farming it in expected-value terms, and renders a static dashboard with a board,
a per-protocol detail view with a concrete farm plan, a model page with
validation metrics, a universe-accounting page, and an interactive farm
calculator. No framework, no network, Node 22 standard library only.

## The model

**Universe accounting.** Every protocol lands in exactly one bucket by rule —
416 record a token and are separated out (their launch already happened), 197
record no token and are ranked, 145 record no token but are set aside as bridge
products, liquid staking/restaking products, CEX venues, wrapped/staked-named
products, versioned deployments, or exchange-branded products. Rules read
category and name shape only; there is no hand-kept name list. The house
watchlist (40 protocols) is covered in full and flagged. "Records no token"
means the snapshot carries no `gecko_id`/`symbol` — never a claim that a
protocol has none.

**Implied value.** Of the live-token protocols, 144 carry a market cap; their
mcap/TVL multiples (winsorized 0.002–10x) give a global p25/p50/p75 of roughly
0.03 / 0.17 / 1.00. Each category's quantiles are shrunk toward the global ones
in log space with weight n/(n+6), so thin sectors borrow the global
distribution. Implied FDV = TVL × shrunk sector median × momentum adjustment
(7-day growth vs the universe median, clamped 0.80–1.30) × age adjustment
(0.92–1.12 by years tracked). The p25–p75 multiples give the interval shown
everywhere the point estimate appears.

**Launch probability.** A ridge-regularized logistic regression (λ=2,
standardized features: log TVL, age, 7-day change, chain count, category
one-hots) on the snapshot cross-section, label "records a token", extended
with peer-odds features: the smoothed token rate on the protocol's primary
chain, the best such rate across its chains, its TVL standing inside its
category (percentile, log ratio to the category median, category size), and
deployment on Ethereum/Solana/Bitcoin/Base. Peer rates use a base-rate prior
of 10 pseudo-observations and are computed from the training reference set
only, leave-one-out for reference rows, so no label leaks into its own
features. Stratified 5-fold cross-validation out-of-fold (same protocol and
seed as the previous version, which scored AUC 0.786 / Brier 0.188):
AUC 0.800, Brier 0.182 vs 0.248 base-rate, log-loss 0.545; repeated over five
seeds AUC 0.798 ± 0.002, Brier 0.182 ± 0.001. A walk-forward by DefiLlama
listing cohort (train on earlier cohorts, test on 2024/2025/2026) is much
weaker — AUC 0.60 / 0.55 / 0.77 — because token rates fall steeply by cohort;
the Model page shows it as the honest bound on trusting the cross-sectional
probability for young protocols. It is a propensity proxy, not a launch
forecast; the caveats are stated in the dashboard.

**Farm economics.** EV = P(launch) × FDV × pool share × user share − gas −
capital opportunity cost, per hour of upkeep. Defaults: $10,000 capital, 10% of
FDV to users, 4x activity-boosted capital share of TVL capped at 0.2% of the
pool, 3%/yr capital cost, 12-month horizon. A seeded 500-draw Monte Carlo gives
a p10–p90 net-EV interval per protocol. Farm plans are category-aware (DEX,
lending, perps, vaults/curators, restaking, RWA, stablecoins, chains,
prediction markets, …) with a dollar cost and minutes on every step, gas priced
at the cheapest of the protocol's chains. The dashboard calculator re-prices
every row client-side for the reader's capital, hours, horizon and risk
appetite.

## Run it

```sh
mkdir -p out
MAKEFUN_OUTPUT_DIR=out node main.ts --input <path-to-snapshot.json>
# then open out/dashboard/index.html
```

In the grader, the snapshot is `/input/snapshot.json` and output is `/output`;
`--input`/`--output` and `MAKEFUN_OUTPUT_DIR` override for local runs. The
program writes `board.json`, `data.js`, copies `dashboard/` and `screenshots/`,
and writes `dossier.json` last via `buildDossier` from `vendor/makefun-board.ts`.
It is deterministic: seeded RNG only, no clock, no network; two runs write the
same bytes, in well under a second.

## Layout

- `main.ts` — entry wiring: read snapshot, build, self-check, write outputs.
- `lib/model.ts` — classification, sector multiples, implied value, peer-odds logistic
  launch model with repeated-CV and walk-forward validation, farm EV + Monte Carlo, board/data emission, gate self-check.
- `lib/stats.ts` — seeded RNG, quantiles, IRLS logistic regression, AUC/Brier/
  log-loss, calibration, stratified folds.
- `lib/farm.ts` — category-aware farm plans with per-step cost and time.
- `dashboard/` — `index.html`, `app.css`, `app.js` (41 KB total, renders from
  `../data.js`; board, detail, model and universe views; sortable, filterable,
  searchable; calculator re-ranks by personalized EV/hour).
- `screenshots/` — board, protocol detail, and calculator views rendered from
  the snapshot run.
- `vendor/makefun-board.ts` — the kit's dossier library, byte-for-byte.

## License

MIT — see `LICENSE`.
