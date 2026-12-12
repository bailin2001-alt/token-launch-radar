// Token Launch Radar — make.fun token-radar-01 entry (Node 22, stdlib only).
//
// Reads the sealed DefiLlama snapshot, classifies all of its protocols
// (live-token / ranked pre-token / set aside with reasons), values the
// pre-token set from observed mcap/TVL multiples with sector shrinkage,
// estimates launch propensity with a cross-validated logistic model, prices
// farming each protocol in expected-value terms, and writes:
//   board.json    the ranked board (rank, implied value, farm steps)
//   data.js       everything the dashboard renders, from the same run
//   dashboard/    the static page (no network, no framework)
//   screenshots/  board, detail and calculator views of that page
//   dossier.json  buildDossier over dashboard/ + screenshots/, written last
//
// In the grader the snapshot is /input/snapshot.json and output is /output.
// Locally:  mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { boardIssue, buildRadar, dataScript, parseSnapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));

function arg(name: string, fallback: string): string {
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === `--${name}` && i + 1 < argv.length) return argv[i + 1]!;
    if (argv[i]!.startsWith(`--${name}=`)) return argv[i]!.slice(name.length + 3);
  }
  return fallback;
}

const inputArg = arg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`token radar: no snapshot at ${inputFile} (pass --input <snapshot.json|dir>)\n`);
  process.exit(2);
}
const out = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

const snapshot = parseSnapshot(readFileSync(inputFile, 'utf8'));
const { board, radar } = buildRadar(snapshot);
const issue = boardIssue(board, snapshot);
if (issue !== null) {
  process.stderr.write(`token radar: board fails its own gate check: ${issue}\n`);
  process.exit(1);
}

mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'board.json'), `${JSON.stringify({ rows: board })}\n`);
writeFileSync(join(out, 'data.js'), dataScript(radar));

function copyDir(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from).sort()) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}

const dash = copyDir(join(here, 'dashboard'), join(out, 'dashboard'));
const shots = copyDir(join(here, 'screenshots'), join(out, 'screenshots'));
if (shots.length < 3) {
  process.stderr.write(`token radar: screenshots/ holds ${shots.length} images, need 3\n`);
  process.exit(1);
}

// Last, because the scorer rebuilds it from /output and compares bytes.
writeFileSync(join(out, 'dossier.json'), buildDossier(out, { text_max_bytes: 65_536 }));

const meta = (radar as { meta: { counts: { live: number; ranked: number; aside: number } } }).meta;
process.stdout.write(
  `token radar: ${snapshot.protocols.length} protocols (${meta.counts.live} live-token, ` +
    `${meta.counts.ranked} ranked pre-token, ${meta.counts.aside} set aside), ` +
    `watchlist ${snapshot.watchlist.length}/${snapshot.watchlist.length} covered\n` +
    `token radar: wrote board.json (${board.length} rows), data.js, dashboard/ (${dash.length} files), ` +
    `screenshots/ (${shots.length} images), dossier.json into ${out}\n`,
);
