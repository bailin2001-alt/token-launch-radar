// The radar model. Three stated pieces, all derived from the snapshot's own
// figures and nothing else:
//
// 1. Universe accounting. Every one of the snapshot's protocols lands in
//    exactly one bucket by rule: live-token (the snapshot records a token),
//    ranked pre-token (records no token and is not a wrapped, staked,
//    bridged or versioned product or an exchange venue), or set aside with
//    the reason named. No hand-kept name lists: the rules read category and
//    name shape only, the same shapes the house watchlist rule uses.
//
// 2. Implied value. For live-token protocols with a market cap, the multiple
//    mcap/TVL is observed. Per category, the p25/p50/p75 of that multiple is
//    shrunk toward the global quantiles in log space by n/(n+6), so a thin
//    sector borrows the global distribution instead of shouting. A ranked
//    protocol's implied FDV is TVL x shrunk median multiple, adjusted for
//    seven-day momentum relative to the universe median and for how long it
//    has run recording no token; the p25/p75 multiples give the interval.
//
// 3. Launch probability and farm economics. A regularized logistic
//    regression on the snapshot cross-section (records a token vs records
//    none) with log TVL, age, momentum, chain count and category features,
//    plus peer-odds features (smoothed token rates on the protocol's chains
//    and its standing inside its category), all computed fold-internally
//    with leave-one-out so no label leaks into its own features. Validated
//    by stratified 5-fold cross-validation (same protocol as v2), that
//    protocol repeated over five seeds, and a walk-forward by listing
//    cohort. Its probability for a pre-token protocol is a propensity
//    proxy, not a promise. Expected farm value combines that probability,
//    the implied FDV interval, an assumed airdrop pool share and a capital
//    share of TVL, minus gas and capital opportunity cost, with a seeded
//    Monte Carlo interval. Every assumption is exported for the dashboard
//    calculator to vary.

import { farmPlan } from './farm.ts';
import {
  auc,
  brier,
  calibration,
  clamp,
  fitLogistic,
  gaussian,
  logLoss,
  median,
  quantile,
  rng,
  sigmoid,
  stratifiedFolds,
} from './stats.ts';

export interface Protocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: Protocol[];
  watchlist: string[];
}

export function parseSnapshot(text: string): Snapshot {
  const raw = JSON.parse(text) as Snapshot;
  if (!Array.isArray(raw.protocols) || !Array.isArray(raw.watchlist)) {
    throw new Error('snapshot is missing protocols/watchlist arrays');
  }
  return raw;
}

export type Bucket = 'live' | 'ranked' | 'aside';

export interface Classified {
  protocol: Protocol;
  bucket: Bucket;
  reason: string | null; // set-aside reason code, null otherwise
}

const ASIDE_CATEGORIES: Record<string, string> = {
  Bridge: 'bridge-product',
  'Canonical Bridge': 'bridge-product',
  'Cross Chain Bridge': 'bridge-product',
  'Liquid Staking': 'staked-product',
  'Liquid Restaking': 'staked-product',
  'Restaked BTC': 'staked-product',
  CEX: 'exchange-venue',
};
const EXCHANGE_NAME = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/;
const VERSIONED_NAME = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_NAME = /\b(wrapped|staked|staking)\b/i;

export const REASON_LABELS: Record<string, string> = {
  'bridge-product': 'Bridge product: the token that matters already trades elsewhere',
  'staked-product': 'Staked/wrapped product of an asset that already trades',
  'exchange-venue': 'Exchange venue, not a protocol awaiting its own launch',
  'wrapped-name': 'Name marks it as a wrapped or staked product',
  versioned: 'Versioned deployment (V2/V3 pool) of an existing protocol',
  'exchange-name': 'Exchange-branded product',
};

export function recordsToken(p: Protocol): boolean {
  return p.gecko_id !== null || p.symbol !== null;
}

export function classify(snapshot: Snapshot): Classified[] {
  const watch = new Set(snapshot.watchlist);
  return snapshot.protocols.map((p) => {
    if (recordsToken(p)) return { protocol: p, bucket: 'live' as Bucket, reason: null };
    // The house watchlist already applied the product exclusions; its members
    // are ranked by definition (the board must cover every one).
    if (watch.has(p.slug)) return { protocol: p, bucket: 'ranked' as Bucket, reason: null };
    const catReason = p.category !== null ? ASIDE_CATEGORIES[p.category] : undefined;
    if (catReason) return { protocol: p, bucket: 'aside' as Bucket, reason: catReason };
    if (WRAPPED_NAME.test(p.name)) return { protocol: p, bucket: 'aside' as Bucket, reason: 'wrapped-name' };
    if (VERSIONED_NAME.test(p.name)) return { protocol: p, bucket: 'aside' as Bucket, reason: 'versioned' };
    if (EXCHANGE_NAME.test(p.name)) return { protocol: p, bucket: 'aside' as Bucket, reason: 'exchange-name' };
    return { protocol: p, bucket: 'ranked' as Bucket, reason: null };
  });
}

// ---------------------------------------------------------------- multiples

export interface SectorMultiple {
  category: string;
  refN: number; // live-token protocols with a market cap in this category
  rawP50: number | null;
  p25: number; // shrunk quantiles actually applied
  p50: number;
  p75: number;
}

const MULT_FLOOR = 0.002; // winsorize observed multiples: the tail is noise
const MULT_CAP = 10;
const SHRINK_K = 6; // pseudo-observations of global prior per sector

function shrunkQuantile(sectorSorted: number[], globalQ: number, q: number): number {
  const n = sectorSorted.length;
  if (n === 0) return globalQ;
  const sectorQ = quantile(sectorSorted, q);
  return Math.exp((n * Math.log(sectorQ) + SHRINK_K * Math.log(globalQ)) / (n + SHRINK_K));
}

export function sectorMultiples(snapshot: Snapshot): {
  sectors: Map<string, SectorMultiple>;
  global: { p25: number; p50: number; p75: number; refN: number };
} {
  const reference = snapshot.protocols.filter(
    (p) => recordsToken(p) && p.mcap_usd !== null && p.tvl_usd > 0,
  );
  const byCategory = new Map<string, number[]>();
  const all: number[] = [];
  for (const p of reference) {
    const m = clamp(p.mcap_usd! / p.tvl_usd, MULT_FLOOR, MULT_CAP);
    all.push(m);
    const key = p.category ?? 'Uncategorized';
    const list = byCategory.get(key) ?? [];
    list.push(m);
    byCategory.set(key, list);
  }
  all.sort((a, b) => a - b);
  const global = {
    p25: quantile(all, 0.25),
    p50: quantile(all, 0.5),
    p75: quantile(all, 0.75),
    refN: reference.length,
  };
  const sectors = new Map<string, SectorMultiple>();
  const categories = new Set(snapshot.protocols.map((p) => p.category ?? 'Uncategorized'));
  for (const category of categories) {
    const list = (byCategory.get(category) ?? []).sort((a, b) => a - b);
    sectors.set(category, {
      category,
      refN: list.length,
      rawP50: list.length > 0 ? quantile(list, 0.5) : null,
      p25: shrunkQuantile(list, global.p25, 0.25),
      p50: shrunkQuantile(list, global.p50, 0.5),
      p75: shrunkQuantile(list, global.p75, 0.75),
    });
  }
  return { sectors, global };
}

// ------------------------------------------------------------------- values

export function ageYears(p: Protocol, asOf: string): number | null {
  if (p.listed_at === null) return null;
  const days = (Date.parse(asOf) - Date.parse(p.listed_at)) / 86_400_000;
  return Math.max(0, days / 365.25);
}

/** Momentum vs the universe median week: +20pp of relative growth is +13%. */
export function momentumFactor(change7d: number | null, universeMedian: number): number {
  if (change7d === null) return 1;
  return clamp(Math.exp(0.006 * (change7d - universeMedian)), 0.8, 1.3);
}

/** Durability: surviving years with no token is worth a little, capped. */
export function ageFactor(age: number | null): number {
  if (age === null) return 1;
  return clamp(0.92 + 0.08 * Math.log2(1 + age), 0.92, 1.12);
}

export interface ImpliedValue {
  fdv: number;
  lo: number;
  hi: number;
  multiple: number;
  momentum: number;
  ageAdj: number;
}

export function impliedValue(
  p: Protocol,
  sector: SectorMultiple,
  universeMedianChange: number,
  asOf: string,
): ImpliedValue {
  const momentum = momentumFactor(p.change_7d, universeMedianChange);
  const ageAdj = ageFactor(ageYears(p, asOf));
  const base = p.tvl_usd * momentum * ageAdj;
  return {
    fdv: base * sector.p50,
    lo: base * sector.p25,
    hi: base * sector.p75,
    multiple: sector.p50,
    momentum,
    ageAdj,
  };
}

// ------------------------------------------------------- launch probability

export interface ProbabilityModel {
  featureLabels: string[];
  weights: number[]; // intercept first, on standardized features
  cv: {
    folds: number;
    auc: number;
    brier: number;
    logLoss: number;
    baseRate: number;
    perFoldAuc: number[];
  };
  repeated: { seeds: number; aucMean: number; aucSd: number; brierMean: number; brierSd: number };
  walkForward: {
    testYear: string;
    trainN: number;
    testN: number;
    baseRate: number;
    auc: number;
    brier: number;
  }[];
  calibration: { lo: number; hi: number; n: number; predicted: number; observed: number }[];
  predict: (p: Protocol) => { prob: number; factors: { label: string; contribution: number }[] };
}

const CATEGORY_MIN = 20; // one-hot only categories with at least this many members
const LAMBDA = 2.0; // L2 strength on standardized features (unchanged from v2)
const PEER_PRIOR = 10; // pseudo-observations of base-rate prior in peer-odds rates
const PEER_CHAINS = ['Ethereum', 'Solana', 'Bitcoin', 'Base'];

/**
 * Peer-odds launch model. On top of the v2 features (log TVL, age, 7-day
 * change, chain count, category one-hots) it adds peer features that ask how
 * often comparable protocols record a token:
 *   - primary-chain peer odds: smoothed token rate among protocols whose
 *     first-listed chain matches;
 *   - best-chain peer odds: the highest such rate across the protocol's chains;
 *   - standing inside its category: TVL percentile, log TVL vs the category
 *     median, category size;
 *   - presence on the four largest chains.
 * Every peer statistic is computed from the training reference set only, with
 * leave-one-out for reference rows themselves, and standardization moments
 * also come from the reference set — so cross-validation folds and the
 * walk-forward cohorts never see their own labels. Category one-hot selection
 * and the age/change medians use no labels. Validation is threefold: the same
 * stratified 5-fold protocol as v2 (seed 20261114), that protocol repeated
 * over five seeds, and a walk-forward by DefiLlama listing cohort (train on
 * earlier cohorts, test on the next year; protocols with no listing date sit
 * out the walk-forward). The label is still current token status, so the
 * walk-forward measures cohort generalization under drift, not a true
 * launch hazard.
 */
export function launchProbabilityModel(snapshot: Snapshot): ProbabilityModel {
  const protocols = snapshot.protocols;
  const y = protocols.map((p) => (recordsToken(p) ? 1 : 0));
  const ages = protocols.map((p) => ageYears(p, snapshot.as_of));
  const medianAge = median(ages.filter((a): a is number => a !== null));
  const changes = protocols.map((p) => p.change_7d);
  const medianChange = median(changes.filter((c): c is number => c !== null));

  const catCounts = new Map<string, number>();
  for (const p of protocols) {
    const key = p.category ?? 'Uncategorized';
    catCounts.set(key, (catCounts.get(key) ?? 0) + 1);
  }
  const hotCategories = [...catCounts.entries()]
    .filter(([, n]) => n >= CATEGORY_MIN)
    .map(([c]) => c)
    .sort();

  const continuousLabels = [
    'log10 TVL',
    'age in years (since DefiLlama listing)',
    'age unreported',
    '7-day TVL change (pp, clipped)',
    '7-day change unreported',
    'log chain count',
  ];
  const peerLabels = [
    'peer odds: token rate on primary chain',
    'peer odds: best token rate across its chains',
    'TVL percentile within category',
    'log10 TVL vs category median',
    'log category size',
    ...PEER_CHAINS.map((c) => `deployed on ${c}`),
  ];
  const featureLabels = [
    ...continuousLabels,
    ...hotCategories.map((c) => `category: ${c}`),
    ...peerLabels,
  ];

  const rawBase = (p: Protocol): number[] => {
    const age = ageYears(p, snapshot.as_of);
    return [
      Math.log10(Math.max(p.tvl_usd, 1)),
      age ?? medianAge,
      age === null ? 1 : 0,
      clamp(p.change_7d ?? medianChange, -50, 50),
      p.change_7d === null ? 1 : 0,
      Math.log1p(p.chains.length),
    ];
  };

  /**
   * Build the design matrix for every protocol against a reference set
   * (indices into protocols). Peer rates and category standings use reference
   * rows only; a reference row's own label is left out of its peer rates.
   * Standardization moments come from the reference rows.
   */
  const design = (reference: number[]): number[][] => {
    const inRef = new Set(reference);
    const refBaseRate = reference.reduce((a, i) => a + y[i]!, 0) / reference.length;

    // Chain peer-odds tallies over the reference set.
    const chainSum = new Map<string, number>();
    const chainCnt = new Map<string, number>();
    for (const i of reference) {
      for (const c of protocols[i]!.chains) {
        chainSum.set(c, (chainSum.get(c) ?? 0) + y[i]!);
        chainCnt.set(c, (chainCnt.get(c) ?? 0) + 1);
      }
    }
    const chainRate = (chain: string, selfIdx: number): number => {
      let s = chainSum.get(chain) ?? 0;
      let cnt = chainCnt.get(chain) ?? 0;
      if (inRef.has(selfIdx) && protocols[selfIdx]!.chains.includes(chain)) {
        s -= y[selfIdx]!;
        cnt -= 1;
      }
      return (s + PEER_PRIOR * refBaseRate) / (cnt + PEER_PRIOR);
    };

    // Category standings over the reference set.
    const catTvls = new Map<string, number[]>();
    for (const i of reference) {
      const key = protocols[i]!.category ?? 'Uncategorized';
      const list = catTvls.get(key) ?? [];
      list.push(protocols[i]!.tvl_usd);
      catTvls.set(key, list);
    }
    const refMedianTvl = median(reference.map((i) => protocols[i]!.tvl_usd));

    const rawAll = protocols.map((p, i) => {
      const key = p.category ?? 'Uncategorized';
      const peers = catTvls.get(key) ?? [];
      const below = peers.filter((v) => v < p.tvl_usd).length;
      const equal = peers.filter((v) => v === p.tvl_usd).length;
      const pctile = peers.length > 0 ? (below + 0.5 * equal) / peers.length : 0.5;
      const catMedian = peers.length > 0 ? median(peers) : refMedianTvl;
      const primary = p.chains[0] ?? 'none';
      const bestRate = Math.max(
        ...(p.chains.length > 0 ? p.chains : ['none']).map((c) => chainRate(c, i)),
      );
      return [
        ...rawBase(p),
        chainRate(primary, i),
        bestRate,
        pctile,
        Math.log10(Math.max(p.tvl_usd, 1) / catMedian),
        Math.log1p(peers.length),
        ...PEER_CHAINS.map((c) => (p.chains.includes(c) ? 1 : 0)),
      ];
    });

    // Standardize the continuous + peer block (not the category one-hots,
    // which are inserted raw between the two blocks) on reference moments.
    const contCount = continuousLabels.length;
    const peerCount = peerLabels.length;
    const moments = (col: number): { mean: number; sd: number } => {
      const vals = reference.map((i) => rawAll[i]![col]!);
      const mean = vals.reduce((a, v) => a + v, 0) / vals.length;
      const sd = Math.sqrt(vals.reduce((a, v) => a + (v - mean) ** 2, 0) / vals.length);
      return { mean, sd: sd > 0 ? sd : 1 };
    };
    const contMoments = Array.from({ length: contCount }, (_, j) => moments(j));
    const peerMoments = Array.from({ length: peerCount }, (_, j) => moments(contCount + j));

    return protocols.map((p, i) => {
      const raw = rawAll[i]!;
      const z: number[] = [];
      for (let j = 0; j < contCount; j++) {
        z.push((raw[j]! - contMoments[j]!.mean) / contMoments[j]!.sd);
      }
      const key = p.category ?? 'Uncategorized';
      for (const c of hotCategories) z.push(key === c ? 1 : 0);
      for (let j = 0; j < peerCount; j++) {
        z.push((raw[contCount + j]! - peerMoments[j]!.mean) / peerMoments[j]!.sd);
      }
      return z;
    });
  };

  const fitOn = (reference: number[]): { weights: number[]; X: number[][] } => {
    const X = design(reference);
    const fit = fitLogistic(
      reference.map((i) => X[i]!),
      reference.map((i) => y[i]!),
      LAMBDA,
    );
    return { weights: fit.weights, X };
  };
  const scoreWith = (weights: number[], x: number[]): number => {
    let z = weights[0]!;
    for (let j = 0; j < x.length; j++) z += weights[j + 1]! * x[j]!;
    return sigmoid(z);
  };

  // Stratified 5-fold cross-validation (same seed/protocol as v2).
  const folds = 5;
  const crossValidate = (seed: number): { oof: number[]; perFoldAuc: number[] } => {
    const foldOf = stratifiedFolds(y, folds, seed);
    const oof = new Array<number>(protocols.length).fill(0);
    const perFoldAuc: number[] = [];
    for (let f = 0; f < folds; f++) {
      const train = protocols.map((_, i) => i).filter((i) => foldOf[i] !== f);
      const { weights, X } = fitOn(train);
      const foldScores: number[] = [];
      const foldY: number[] = [];
      for (let i = 0; i < protocols.length; i++) {
        if (foldOf[i] !== f) continue;
        oof[i] = scoreWith(weights, X[i]!);
        foldScores.push(oof[i]!);
        foldY.push(y[i]!);
      }
      perFoldAuc.push(auc(foldScores, foldY));
    }
    return { oof, perFoldAuc };
  };
  const main = crossValidate(20261114);
  const oof = main.oof;

  // The same protocol repeated over five seeds: is the headline a seed fluke?
  const repeatSeeds = [20261114, 7, 12345, 999, 31337];
  const repeatAucs: number[] = [];
  const repeatBriers: number[] = [];
  for (const seed of repeatSeeds) {
    const r = seed === 20261114 ? main : crossValidate(seed);
    repeatAucs.push(auc(r.oof, y));
    repeatBriers.push(brier(r.oof, y));
  }
  const meanSd = (vals: number[]): { mean: number; sd: number } => {
    const mean = vals.reduce((a, v) => a + v, 0) / vals.length;
    const sd = Math.sqrt(vals.reduce((a, v) => a + (v - mean) ** 2, 0) / vals.length);
    return { mean, sd };
  };
  const repAuc = meanSd(repeatAucs);
  const repBrier = meanSd(repeatBriers);

  // Walk-forward by listing cohort: train on earlier cohorts, test next year.
  const cohortOf = (p: Protocol): string | null => (p.listed_at ? p.listed_at.slice(0, 4) : null);
  const walkForward: ProbabilityModel['walkForward'] = [];
  for (const testYear of ['2024', '2025', '2026']) {
    const train = protocols
      .map((p, i) => ({ p, i }))
      .filter(({ p }) => cohortOf(p) !== null && cohortOf(p)! < testYear)
      .map(({ i }) => i);
    const test = protocols
      .map((p, i) => ({ p, i }))
      .filter(({ p }) => cohortOf(p) === testYear)
      .map(({ i }) => i);
    if (train.length === 0 || test.length === 0) continue;
    const { weights, X } = fitOn(train);
    const scores = test.map((i) => scoreWith(weights, X[i]!));
    const testY = test.map((i) => y[i]!);
    walkForward.push({
      testYear,
      trainN: train.length,
      testN: test.length,
      baseRate: testY.reduce((a, b) => a + b, 0) / testY.length,
      auc: auc(scores, testY),
      brier: brier(scores, testY),
    });
  }

  const all = protocols.map((_, i) => i);
  const full = fitOn(all);
  const indexOfSlug = new Map(protocols.map((p, i) => [p.slug, i]));

  return {
    featureLabels,
    weights: full.weights,
    cv: {
      folds,
      auc: auc(oof, y),
      brier: brier(oof, y),
      logLoss: logLoss(oof, y),
      baseRate: y.reduce((a, b) => a + b, 0) / y.length,
      perFoldAuc: main.perFoldAuc,
    },
    repeated: {
      seeds: repeatSeeds.length,
      aucMean: repAuc.mean,
      aucSd: repAuc.sd,
      brierMean: repBrier.mean,
      brierSd: repBrier.sd,
    },
    walkForward,
    calibration: calibration(oof, y, 10),
    predict: (p: Protocol) => {
      const idx = indexOfSlug.get(p.slug);
      const x = idx !== undefined ? full.X[idx]! : design(all)[0]!;
      const contributions = x.map((v, j) => ({
        label: featureLabels[j]!,
        contribution: full.weights[j + 1]! * v,
      }));
      // An "unreported" indicator that is off still has a standardized value;
      // listing it as a factor would confuse, so only show it when it is on.
      const indicatorOff = (label: string): boolean =>
        (label === 'age unreported' && p.listed_at !== null) ||
        (label === '7-day change unreported' && p.change_7d !== null);
      const factors = contributions
        .filter((c) => Math.abs(c.contribution) > 0.02 && !indicatorOff(c.label))
        .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
        .slice(0, 3);
      return { prob: scoreWith(full.weights, x), factors };
    },
  };
}

// ------------------------------------------------------------ farm economics

export interface Assumptions {
  capitalUsd: number;
  horizonMonths: number;
  poolShare: number; // share of FDV assumed to reach users as airdrop
  activityBoost: number; // consistent-user share vs raw capital share
  oppCostAnnual: number; // capital opportunity cost per year
  upkeepHoursPerWeek: number;
}

export const DEFAULT_ASSUMPTIONS: Assumptions = {
  capitalUsd: 10_000,
  horizonMonths: 12,
  poolShare: 0.1,
  activityBoost: 4,
  oppCostAnnual: 0.03,
  upkeepHoursPerWeek: 0.25,
};

export interface FarmEconomics {
  grossEv: number;
  costs: number;
  netEv: number;
  hours: number;
  evPerHour: number;
  share: number; // user's assumed share of the airdrop pool
}

/**
 * EV = P(launch) x FDV x pool share x user share - gas - opportunity cost.
 * User share is activity-boosted capital share of TVL, capped at 0.2% of the
 * pool so a whale in a puddle cannot claim the whole airdrop.
 */
export function farmEconomics(
  prob: number,
  fdv: number,
  tvlUsd: number,
  gasUsd: number,
  planMinutes: number,
  a: Assumptions,
): FarmEconomics {
  const share = Math.min((a.activityBoost * a.capitalUsd) / Math.max(tvlUsd, 1), 0.002);
  const grossEv = prob * fdv * a.poolShare * share;
  const costs = gasUsd + a.capitalUsd * a.oppCostAnnual * (a.horizonMonths / 12);
  const hours = planMinutes / 60 + a.upkeepHoursPerWeek * (a.horizonMonths * 4.345);
  const netEv = grossEv - costs;
  return { grossEv, costs, netEv, hours, evPerHour: netEv / hours, share };
}

function slugSeed(slug: string): number {
  let h = 2166136261;
  for (let i = 0; i < slug.length; i++) {
    h ^= slug.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/** Seeded Monte Carlo net-EV interval: FDV, probability, pool, boost vary. */
export function evInterval(
  slug: string,
  prob: number,
  value: ImpliedValue,
  tvlUsd: number,
  gasUsd: number,
  planMinutes: number,
  a: Assumptions,
  draws = 500,
): { p10: number; p50: number; p90: number } {
  const rand = rng(slugSeed(slug));
  const sigmaFdv = Math.max((Math.log(value.hi) - Math.log(value.lo)) / (2 * 0.6745), 0.05);
  const logitP = Math.log(clamp(prob, 0.001, 0.999) / (1 - clamp(prob, 0.001, 0.999)));
  const nets: number[] = [];
  for (let i = 0; i < draws; i++) {
    const fdv = Math.exp(Math.log(value.fdv) + sigmaFdv * gaussian(rand));
    const p = sigmoid(logitP + 0.5 * gaussian(rand));
    const pool = 0.04 + 0.1 * rand(); // 4%-14% of FDV to users
    const boost = a.activityBoost * Math.exp(0.6 * gaussian(rand));
    const econ = farmEconomics(p, fdv, tvlUsd, gasUsd, planMinutes, {
      ...a,
      poolShare: pool,
      activityBoost: boost,
    });
    nets.push(econ.netEv);
  }
  nets.sort((x, y) => x - y);
  return { p10: quantile(nets, 0.1), p50: quantile(nets, 0.5), p90: quantile(nets, 0.9) };
}

// ------------------------------------------------------------------- radar

export interface BoardRow {
  slug: string;
  name: string;
  rank: number;
  implied_value_usd: number;
  farm_steps: string[];
}

const round = (n: number, dp: number): number => {
  const f = 10 ** dp;
  return Math.round(n * f) / f;
};

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: unknown } {
  const classified = classify(snapshot);
  const watch = new Set(snapshot.watchlist);
  const { sectors, global } = sectorMultiples(snapshot);
  const probModel = launchProbabilityModel(snapshot);
  const medianChange = median(
    snapshot.protocols.map((p) => p.change_7d).filter((c): c is number => c !== null),
  );
  const a = DEFAULT_ASSUMPTIONS;

  const ranked = classified
    .filter((c) => c.bucket === 'ranked')
    .map((c) => {
      const p = c.protocol;
      const sector = sectors.get(p.category ?? 'Uncategorized')!;
      const value = impliedValue(p, sector, medianChange, snapshot.as_of);
      const { prob, factors } = probModel.predict(p);
      const plan = farmPlan({
        name: p.name,
        category: p.category,
        chains: p.chains,
        tvlUsd: p.tvl_usd,
      });
      const econ = farmEconomics(prob, value.fdv, p.tvl_usd, plan.gasUsd, plan.minutes, a);
      const interval = evInterval(p.slug, prob, value, p.tvl_usd, plan.gasUsd, plan.minutes, a);
      return { p, sector, value, prob, factors, plan, econ, interval };
    })
    .sort((x, y) => y.value.fdv - x.value.fdv || (x.p.slug < y.p.slug ? -1 : 1));

  const board: BoardRow[] = ranked.map((r, i) => ({
    slug: r.p.slug,
    name: r.p.name,
    rank: i + 1,
    implied_value_usd: Math.max(1, Math.round(r.value.fdv)),
    farm_steps: r.plan.steps,
  }));
  const rankOf = new Map(board.map((row) => [row.slug, row.rank]));

  const counts = { live: 0, ranked: 0, aside: 0 };
  const asideByReason = new Map<string, { n: number; tvl: number }>();
  for (const c of classified) {
    counts[c.bucket]++;
    if (c.bucket === 'aside' && c.reason) {
      const entry = asideByReason.get(c.reason) ?? { n: 0, tvl: 0 };
      entry.n++;
      entry.tvl += c.protocol.tvl_usd;
      asideByReason.set(c.reason, entry);
    }
  }

  const radar = {
    meta: {
      asOf: snapshot.as_of,
      source: snapshot.source,
      floorUsd: snapshot.floor_usd,
      total: snapshot.protocols.length,
      watchlist: snapshot.watchlist.length,
      counts,
      medianChange7d: round(medianChange, 2),
    },
    assumptions: a,
    model: {
      globalMultiple: {
        refN: global.refN,
        p25: round(global.p25, 4),
        p50: round(global.p50, 4),
        p75: round(global.p75, 4),
      },
      sectors: [...sectors.values()]
        .filter((s) => s.refN > 0 || ranked.some((r) => (r.p.category ?? 'Uncategorized') === s.category))
        .sort((x, y) => y.refN - x.refN || (x.category < y.category ? -1 : 1))
        .map((s) => ({
          category: s.category,
          refN: s.refN,
          rawP50: s.rawP50 === null ? null : round(s.rawP50, 4),
          p25: round(s.p25, 4),
          p50: round(s.p50, 4),
          p75: round(s.p75, 4),
        })),
      probability: {
        folds: probModel.cv.folds,
        auc: round(probModel.cv.auc, 4),
        brier: round(probModel.cv.brier, 4),
        logLoss: round(probModel.cv.logLoss, 4),
        baseRate: round(probModel.cv.baseRate, 4),
        perFoldAuc: probModel.cv.perFoldAuc.map((v) => round(v, 3)),
        repeated: {
          seeds: probModel.repeated.seeds,
          aucMean: round(probModel.repeated.aucMean, 4),
          aucSd: round(probModel.repeated.aucSd, 4),
          brierMean: round(probModel.repeated.brierMean, 4),
          brierSd: round(probModel.repeated.brierSd, 4),
        },
        walkForward: probModel.walkForward.map((w) => ({
          testYear: w.testYear,
          trainN: w.trainN,
          testN: w.testN,
          baseRate: round(w.baseRate, 4),
          auc: round(w.auc, 4),
          brier: round(w.brier, 4),
        })),
        coefficients: probModel.featureLabels.map((label, j) => ({
          label,
          weight: round(probModel.weights[j + 1]!, 3),
        })),
        intercept: round(probModel.weights[0]!, 3),
        calibration: probModel.calibration.map((b) => ({
          lo: b.lo,
          hi: b.hi,
          n: b.n,
          predicted: round(b.predicted, 3),
          observed: round(b.observed, 3),
        })),
      },
    },
    aside: [...asideByReason.entries()].map(([reason, v]) => ({
      reason,
      label: REASON_LABELS[reason] ?? reason,
      n: v.n,
      tvl: v.tvl,
    })),
    rows: ranked.map((r, i) => ({
      slug: r.p.slug,
      name: r.p.name,
      category: r.p.category ?? 'Uncategorized',
      chains: r.p.chains,
      tvl: r.p.tvl_usd,
      change7d: r.p.change_7d,
      listedAt: r.p.listed_at,
      ageYears: (() => {
        const age = ageYears(r.p, snapshot.as_of);
        return age === null ? null : round(age, 2);
      })(),
      rank: i + 1,
      watch: watch.has(r.p.slug),
      fdv: Math.round(r.value.fdv),
      fdvLo: Math.round(r.value.lo),
      fdvHi: Math.round(r.value.hi),
      multiple: round(r.value.multiple, 4),
      sectorRefN: r.sector.refN,
      momentum: round(r.value.momentum, 3),
      ageAdj: round(r.value.ageAdj, 3),
      prob: round(r.prob, 4),
      factors: r.factors.map((f) => ({ label: f.label, contribution: round(f.contribution, 3) })),
      ev: {
        gross: round(r.econ.grossEv, 2),
        costs: round(r.econ.costs, 2),
        net: round(r.econ.netEv, 2),
        hours: round(r.econ.hours, 1),
        perHour: round(r.econ.evPerHour, 2),
        share: r.econ.share,
        p10: round(r.interval.p10, 2),
        p50: round(r.interval.p50, 2),
        p90: round(r.interval.p90, 2),
      },
      farm: {
        steps: r.plan.steps,
        gasUsd: round(r.plan.gasUsd, 2),
        minutes: r.plan.minutes,
        depositUsd: r.plan.depositUsd,
        chain: r.plan.chain,
      },
    })),
    universe: classified.map((c) => ({
      slug: c.protocol.slug,
      name: c.protocol.name,
      category: c.protocol.category ?? 'Uncategorized',
      tvl: c.protocol.tvl_usd,
      bucket: c.bucket,
      reason: c.reason,
      symbol: c.protocol.symbol,
      watch: watch.has(c.protocol.slug),
      rank: rankOf.get(c.protocol.slug) ?? null,
    })),
  };
  return { board, radar };
}

export function dataScript(radar: unknown): string {
  return `window.RADAR = ${JSON.stringify(radar)};\n`;
}

/** Self-check mirroring the gate's board rules; returns the first issue. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `board holds ${board.length} rows`;
  const slugs = new Set(snapshot.protocols.map((p) => p.slug));
  const seen = new Set<string>();
  const ranks = new Set<number>();
  let prev = Infinity;
  const byRank = [...board].sort((a, b) => a.rank - b.rank);
  for (const row of byRank) {
    if (!slugs.has(row.slug)) return `slug ${row.slug} is not in the snapshot`;
    if (seen.has(row.slug)) return `slug ${row.slug} appears twice`;
    seen.add(row.slug);
    if (ranks.has(row.rank)) return `rank ${row.rank} appears twice`;
    ranks.add(row.rank);
    if (!Number.isInteger(row.implied_value_usd) || row.implied_value_usd <= 0) {
      return `${row.slug} implied value is not a positive integer`;
    }
    if (row.implied_value_usd > prev) return `implied value rises at rank ${row.rank}`;
    prev = row.implied_value_usd;
    if (row.farm_steps.length < 3 || row.farm_steps.length > 12) {
      return `${row.slug} has ${row.farm_steps.length} farm steps`;
    }
    for (const step of row.farm_steps) {
      const len = step.trim().length;
      if (len < 20 || len > 600) return `${row.slug} farm step is ${len} chars`;
    }
  }
  for (let r = 1; r <= board.length; r++) if (!ranks.has(r)) return `rank ${r} is missing`;
  for (const slug of snapshot.watchlist) {
    if (!seen.has(slug)) return `watchlist slug ${slug} is missing from the board`;
  }
  if (new Set(board.map((r) => r.implied_value_usd)).size < 2) return 'all implied values equal';
  return null;
}
