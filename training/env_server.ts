// Gym-like environment server for Python. Runs many Viria games in parallel and speaks
// JSON lines over stdin/stdout. Bundled with esbuild (npm run build:env).
//
//   -> {"cmd":"init","envs":64,"players":3,"targetVP":8,"seed":1,"learners":"all"|[0]|"zufall1",
//       "stufe":1|2, "variante":"original", "gegner":"regel"|"<modell.json>",
//       "pool":[{"pfad":"regel"|"<modell.json>","gewicht":1}, ...],     (Liga, optional)
//       "lehrer":true, "lehrerModell":"<stufe-1-modell.json>"}            (Lehrer, optional)
//   <- {"obsSize":..,"nActions":..,"actionNames":[..]}  then a "requests" message
//   -> {"cmd":"step","actions":[a_env0, a_env1, ...]}     (one action per pending request)
//   <- {"requests":[{env,pid,obs,mask,vp,lehrer,lehrerArt}...],"ended":[{env,rewards,winner,...}...]}
//   "tzFest":n -> learners may only choose transition number n (specialist test)
//   "privat":true -> each request also carries "priv": hidden information of the opponents (houses, hand
//   cards, secret bids), only for an asymmetric critic in training; the policy never sees it.
//   -> {"cmd":"pool","pool":[...]}                        (new opponent pool for the next games)
//
// Every env always has exactly one pending decision for a learner seat. Finished games are
// reported in "ended" (before that env's new request) and restarted automatically.
//
// Seats: "all" = pure self-play. [0] = seat 0 learns, the others are played by the opponent.
// "zufall1" = in every game ONE random seat learns, every other seat gets an opponent drawn from
// the pool (rule bot, saved networks, frozen earlier generations) – the "league".
//
// Teachers (stage 2): new decisions (cards, Protection, mutation, transition number, Director's
// Bonus, passing) → rule bot (lehrerArt 1); old decisions (phase choice, actions in phases, bids)
// → the stage-1 network if "lehrerModell" is given (lehrerArt 2).
import * as fs from 'node:fs';
import * as readline from 'node:readline';
import { applyAction, newGame, victoryPoints } from '../src/engine/engine';
import { chooseCardPlay } from '../src/engine/bot';
import { ALL_KINDS } from '../src/engine/cards';
import {
  ACTION_NAMES, besteErlaubteMitZustand, forward, legalMask, legalMaskMitZustaenden, nextDecision, nActions, obsSize, observe, ruleMoveFor, toAction,
  stufeOf, type MLPWeights, type Stufe,
} from '../src/engine/rl';
import { neueAufzeichnung, type Aufzeichnung } from '../src/engine/replay';
import type { Action, GameState, PlayerId, Variante } from '../src/engine/types';

Error.stackTraceLimit = 0;   // illegal moves are tested by throwing RuleError: building the stack trace took ~17 % of the time

type Politik = { name: string; netz: MLPWeights | null; zufall?: boolean };   // netz null = rule bot (oder zufall)
interface Env { s: GameState; pid: PlayerId; naechste?: Map<number, GameState>; seed: number; sitze: (Politik | 'lerner')[]; rec: Aufzeichnung }
interface PoolEintrag { pfad: string; gewicht: number }
interface Config {
  envs: number; players: number | number[]; targetVP: number; seed: number; learners: 'all' | 'zufall1' | number[];
  stufe: Stufe; gegner: string; variante: Variante; lehrer: boolean; lehrerModell?: string; pool?: PoolEintrag[];
  privat?: boolean;
  tzFest?: number;     // Spezialisten-Test: Lerner darf nur diese Transitionszahl (1..20) waehlen
}

let cfg: Config;
let envs: Env[] = [];
let seedCounter = 0;
let rngState = 1;
let lehrerNetz: MLPWeights | null = null;
const netzCache = new Map<string, MLPWeights>();
const rnd = () => { rngState = (rngState * 16807) % 2147483647; return rngState / 2147483647; };
const MAX_DECISIONS = 8000;
/** Training and evaluation: longer games end without a winner and count as a loss for everyone
 *  (so that stalling is never better than losing). Normal games take 10-20 rounds. */
const MAX_RUNDEN = 50;
const REGEL: Politik = { name: 'regel', netz: null };
/** Spielt in jeder Lage einen gleichverteilt zufaelligen erlaubten Zug (Messlatte fuer "wie viel ist Glueck", 05.12.2026). */
const ZUFALL: Politik = { name: 'zufall', netz: null, zufall: true };

function ladeNetz(pfad: string): MLPWeights {
  let n = netzCache.get(pfad);
  if (!n) { n = JSON.parse(fs.readFileSync(pfad, 'utf8')) as MLPWeights; netzCache.set(pfad, n); }
  return n;
}
function politik(pfad: string): Politik {
  if (pfad === 'zufall') return ZUFALL;
  return pfad === 'regel' ? REGEL : { name: pfad.split(/[\\/]/).pop()!.replace(/\.json$/, ''), netz: ladeNetz(pfad) };
}

/** Opponent for one seat: drawn from the pool by weight (or the single "gegner"). */
function zieheGegner(): Politik {
  const pool = cfg.pool?.length ? cfg.pool : [{ pfad: cfg.gegner, gewicht: 1 }];
  const summe = pool.reduce((a, p) => a + p.gewicht, 0);
  let r = rnd() * summe;
  for (const p of pool) { r -= p.gewicht; if (r <= 0) return politik(p.pfad); }
  return politik(pool[pool.length - 1].pfad);
}

function freshGame(): Env {
  const seed = cfg.seed * 1_000_003 + seedCounter++;
  const n = Array.isArray(cfg.players) ? cfg.players[seed % cfg.players.length] : cfg.players;
  const start = {
    seed, targetVP: cfg.targetVP, variante: cfg.variante,
    players: Array.from({ length: n }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })),
  };
  const s = newGame(start);
  let sitze: (Politik | 'lerner')[];
  if (cfg.learners === 'all') sitze = Array(n).fill('lerner');
  else if (cfg.learners === 'zufall1') {
    const l = Math.floor(rnd() * n);
    sitze = Array.from({ length: n }, (_, i) => (i === l ? 'lerner' : zieheGegner()));
  } else {
    const ls = cfg.learners;
    sitze = Array.from({ length: n }, (_, i) => (ls.includes(i) ? 'lerner' : zieheGegner()));
  }
  const namen = sitze.map((x) => (x === 'lerner' ? 'lerner' : x.name)).join(', ');
  return { s, seed, pid: -1, sitze, rec: { ...neueAufzeichnung(start, namen), app: 'Viria training' } };
}

// Zeitmessung (04.12.2026): wofuer braucht Node seine Zeit? Alle 120 s eine Zeile auf stderr (steht im Kaggle-Log).
const uhr = { netz: 0, regelbot: 0, regeln: 0, anfragen: 0, json_aus: 0, json_ein: 0, netzZuege: 0, regelZuege: 0 };
let uhrStart = performance.now(), uhrBeschaeftigt = 0;
function uhrBericht() {
  const gesamt = performance.now() - uhrStart;
  const pct = (x: number) => `${(100 * x / gesamt).toFixed(1)}%`;
  console.error(`[node ${process.pid}] ${(gesamt / 1000).toFixed(0)} s: netz ${pct(uhr.netz)} (${uhr.netzZuege} Zuege, `
    + `${(uhr.netz / Math.max(1, uhr.netzZuege)).toFixed(3)} ms/Zug), regelbot ${pct(uhr.regelbot)}, regeln ${pct(uhr.regeln)}, `
    + `anfragen ${pct(uhr.anfragen)}, json_aus ${pct(uhr.json_aus)}, json_ein ${pct(uhr.json_ein)}, `
    + `wartet_auf_python ${pct(gesamt - uhrBeschaeftigt)}`);
  for (const k of Object.keys(uhr) as (keyof typeof uhr)[]) uhr[k] = 0;
  uhrStart = performance.now(); uhrBeschaeftigt = 0;
}
setInterval(uhrBericht, 120_000).unref();

function trim(s: GameState) { if (s.log.length > 4) s.log = s.log.slice(-4); }

/** Move of a non-learner seat. A saved network decides what its own stage covers, the rule bot the rest. */
/** Network move plus the state after it (the legality check already computed it: one copy less). */
function netzZug(w: MLPWeights, s: GameState, pid: PlayerId): [Action, GameState] {
  const stufe = stufeOf(w);
  const [i, naechster] = besteErlaubteMitZustand(s, pid, forward(w, observe(s, pid, stufe)), stufe);
  return [toAction(s, pid, i)!, naechster];
}

/** Opponent move; the second value is the resulting state if it is already known (else null). */
function gegnerZug(s: GameState, pid: PlayerId, p: Politik): [Action, GameState | null] {
  if (p.zufall) {
    const m = legalMask(s, pid, 2);
    const erlaubt: number[] = [];
    m.forEach((x, i) => { if (x) erlaubt.push(i); });
    return [toAction(s, pid, erlaubt[Math.floor(rnd() * erlaubt.length)])!, null];
  }
  if (!p.netz) return [ruleMoveFor(s, pid, rnd), null];
  if (stufeOf(p.netz) === 2) return netzZug(p.netz, s, pid);
  const st = s.step;
  if (st.t === 'cardWindow') {
    const regel = ruleMoveFor(s, pid, rnd);
    if (regel.type === 'playCard' || pid !== s.director) return [regel, null];
    return netzZug(p.netz, s, pid);
  }
  return st.t === 'phaseTurn' || st.t === 'transmission' ? netzZug(p.netz, s, pid) : [ruleMoveFor(s, pid, rnd), null];
}

interface Ended {
  env: number; rewards: number[]; winner: number; vp: number[]; rounds: number; players: number;
  lerner: number[]; gegner: string[];
  /** Set only for aborted games: why, plus a record that nachspielen() can replay. */
  abbruch?: 'runden' | 'endlos'; aufzeichnung?: Aufzeichnung;
}

/** Advance until a learner decision is pending. Restarts finished games. */
function advance(i: number, ended: Ended[]) {
  let e = envs[i];
  for (let guard = 0; ; guard++) {
    let t0 = performance.now();
    const d = nextDecision(e.s, rnd, cfg.stufe);
    uhr.regeln += performance.now() - t0;
    const zuLang = e.s.round > MAX_RUNDEN;
    if (d.kind === 'over' || zuLang || guard > MAX_DECISIONS) {
      if (d.kind !== 'over' && !zuLang) {   // a game in which the opponents never hand over to the learner: report it
        console.error('Fehler: endlose Partie abgebrochen ' + JSON.stringify({
          runde: e.s.round, seed: e.seed, step: e.s.step, log: e.s.log,
          sitze: e.sitze.map((x) => (x === 'lerner' ? 'lerner' : x.name)),
        }));
      }
      const st = e.s.step;
      const winner = st.t === 'gameOver' ? st.winner : -1;
      const n = e.s.players.length;
      ended.push({
        env: i, winner, rounds: e.s.round, players: n,
        vp: e.s.players.map((p) => victoryPoints(e.s, p.id)),
        rewards: e.s.players.map((p) => (p.id === winner ? 1 : -1 / (n - 1))),
        lerner: e.sitze.flatMap((x, k) => (x === 'lerner' ? [k] : [])),
        gegner: e.sitze.map((x) => (x === 'lerner' ? 'lerner' : x.name)),
        ...(d.kind === 'over' ? {} : { abbruch: zuLang ? 'runden' as const : 'endlos' as const, aufzeichnung: e.rec }),
      });
      envs[i] = e = freshGame();
      guard = 0;   // otherwise every following game counts as endless too: infinite loop, "ended" eats all memory
      continue;
    }
    const sitz = d.kind === 'core' ? e.sitze[d.pid] : null;
    if (sitz === 'lerner') { e.pid = d.pid; return; }
    t0 = performance.now();
    const [action, naechster] = d.kind === 'auto' ? [d.action, null] : gegnerZug(e.s, d.pid, sitz as Politik);
    const t1 = performance.now();
    if (d.kind !== 'auto') {
      if ((sitz as Politik).netz) { uhr.netz += t1 - t0; uhr.netzZuege++; } else { uhr.regelbot += t1 - t0; uhr.regelZuege++; }
    }
    e.s = naechster ?? applyAction(e.s, d.pid, action);
    uhr.regeln += performance.now() - t1;
    e.rec.zuege.push({ pid: d.pid, action });
    trim(e.s);
  }
}

const gleich = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/**
 * Rule-bot teacher: which catalogue move corresponds to what the rule bot would do here?
 * Exactly equal engine action preferred, else the closest (same card, similar mutation split).
 */
function regelLehrer(s: GameState, pid: PlayerId, mask: Uint8Array, regel = ruleMoveFor(s, pid, rnd)): number {
  let bester = -1, abstand = Infinity;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const a = toAction(s, pid, i);
    if (!a || a.type !== regel.type) continue;
    if (gleich(a, regel)) return i;
    let d = 50;
    if (a.type === 'placeMutation' && regel.type === 'placeMutation') {
      d = (['attack', 'transition', 'production', 'transmission'] as const)
        .reduce((x, b) => x + Math.abs(a.alloc[b] - regel.alloc[b]), 0);
    } else if (a.type === 'playCard' && regel.type === 'playCard') {
      d = a.cardId === regel.cardId ? (gleich(a.args.targetPlayer, regel.args.targetPlayer) ? 1 : 2) : 50;
    }
    if (d < abstand) { abstand = d; bester = i; }
  }
  return abstand < 50 ? bester : -1;
}

/** Stage-1 network teacher: its best move (indices 0..41 mean the same in stage 2). */
function netzLehrer(s: GameState, pid: PlayerId, mask2: Uint8Array): number {
  const q = forward(lehrerNetz!, observe(s, pid, 1));
  const m = legalMask(s, pid, 1);
  let best = -1;
  for (let i = 0; i < m.length; i++) if (m[i] && mask2[i] && (best < 0 || q[i] > q[best])) best = i;
  return best;
}

/** Teacher move and kind (0 none, 1 rule bot for new decisions, 2 stage-1 net for old decisions). */
function lehrer(s: GameState, pid: PlayerId, mask: Uint8Array): [number, number] {
  const t = s.step.t;
  if (cfg.stufe === 2) {
    if (t === 'cardWindow') {
      const karte = chooseCardPlay(s, pid);
      if (karte) return [regelLehrer(s, pid, mask, karte), 1];
      if (pid !== s.director) return [regelLehrer(s, pid, mask, { type: 'pass' }), 1];
      return lehrerNetz ? [netzLehrer(s, pid, mask), 2] : [regelLehrer(s, pid, mask), 1];
    }
    if (t === 'reaction' || t === 'directorBonusOffer' || t === 'placeMutation' || t === 'chooseTransitionNumber')
      return [regelLehrer(s, pid, mask), 1];
  }
  return lehrerNetz ? [netzLehrer(s, pid, mask), 2] : [-1, 0];
}

// Hidden information of the opponents, seen from `me` (seat order after me, padded to 3 slots):
// house, hand card counts per kind, secret bid. Only for the critic (asymmetric actor-critic).
export const PRIV_SIZE = 3 * (2 + ALL_KINDS.length);
function privat(s: GameState, me: PlayerId): number[] {
  const f: number[] = [];
  const n = s.players.length;
  const st = s.step;
  for (let i = 1; i < 4; i++) {
    if (i >= n) { for (let k = 0; k < 2 + ALL_KINDS.length; k++) f.push(0); continue; }
    const pid = (me + i) % n;
    const p = s.players[pid];
    f.push(p.house / 20);
    for (const k of ALL_KINDS) f.push(p.hand.filter((c) => c.kind === k).length / 2);
    f.push(st.t === 'transmission' && st.stage === 'secretBids' ? (st.bids[pid] ?? 0) / 15 : 0);
  }
  return f;
}

function requests() {
  return envs.map((e, i) => {
    const [mask, naechste] = legalMaskMitZustaenden(e.s, e.pid, cfg.stufe);
    e.naechste = naechste;
    if (cfg.tzFest && mask[99 + cfg.tzFest]) for (let a = 100; a < 120; a++) mask[a] = a === 99 + cfg.tzFest ? 1 : 0;
    const [l, art] = cfg.lehrer ? lehrer(e.s, e.pid, mask) : [-1, 0];
    return {
      env: i, pid: e.pid, obs: observe(e.s, e.pid, cfg.stufe), mask: Array.from(mask),
      vp: victoryPoints(e.s, e.pid), target: e.s.settings.targetVP,
      ...(cfg.privat ? { priv: privat(e.s, e.pid) } : {}),
      ...(cfg.lehrer ? { lehrer: l, lehrerArt: l >= 0 ? art : 0, neu: art === 1 } : {}),
    };
  });
}

function send(o: unknown) {
  const t0 = performance.now();
  process.stdout.write(JSON.stringify(o) + '\n');
  uhr.json_aus += performance.now() - t0;
}

const rl = readline.createInterface({ input: process.stdin });
rl.on('line', (line) => {
  const tStart = performance.now();
  try {
    const msg = JSON.parse(line.replace(/^﻿/, ''));
    uhr.json_ein += performance.now() - tStart;
    if (msg.cmd === 'init') {
      cfg = { envs: 32, players: 3, targetVP: 8, seed: 1, learners: 'all', stufe: 1, gegner: 'regel', variante: 'original', lehrer: false, ...msg };
      lehrerNetz = cfg.lehrerModell ? ladeNetz(cfg.lehrerModell) : null;
      if (lehrerNetz && stufeOf(lehrerNetz) !== 1) throw new Error('lehrerModell muss ein Stufe-1-Netz sein');
      rngState = (cfg.seed % 2147483646) + 1;
      seedCounter = 0;
      envs = [];
      const ended: Ended[] = [];
      for (let i = 0; i < cfg.envs; i++) { envs.push(freshGame()); advance(i, ended); }
      send({ obsSize: obsSize(cfg.stufe), privSize: cfg.privat ? PRIV_SIZE : 0, nActions: nActions(cfg.stufe), actionNames: ACTION_NAMES.slice(0, nActions(cfg.stufe)) });
      send({ requests: requests(), ended: [] });
    } else if (msg.cmd === 'step') {
      const ended: Ended[] = [];
      msg.actions.forEach((a: number, i: number) => {
        const e = envs[i];
        const action = toAction(e.s, e.pid, a);
        if (!action) throw new Error(`illegal action ${a} (${ACTION_NAMES[a]}) for env ${i}`);
        e.s = e.naechste?.get(a) ?? applyAction(e.s, e.pid, action);
        e.naechste = undefined;
        e.rec.zuege.push({ pid: e.pid, action });
        trim(e.s);
        advance(i, ended);
      });
      const tA = performance.now();
      const anfragen = requests();
      uhr.anfragen += performance.now() - tA;
      send({ requests: anfragen, ended });
    } else if (msg.cmd === 'pool') {
      cfg.pool = msg.pool;
      // Speicher: Netze, die nicht mehr im Pool sind (und kein Lehrer), aus dem Cache werfen.
      // Laufende Partien behalten ihre Referenz, bis sie enden. (Ursache des OOM in Lauf ligaA.)
      const behalten = new Set<string>([...(cfg.pool ?? []).map((p) => p.pfad), cfg.gegner, cfg.lehrerModell ?? '']);
      for (const k of [...netzCache.keys()]) if (!behalten.has(k)) netzCache.delete(k);
      send({ ok: true, netze: netzCache.size, heapMB: Math.round(process.memoryUsage().heapUsed / 1e6) });
    } else if (msg.cmd === 'close') {
      process.exit(0);
    } else send({ error: `unknown cmd ${msg.cmd}` });
  } catch (err) {
    send({ error: String((err as Error).stack ?? err) });
  }
  uhrBeschaeftigt += performance.now() - tStart;
});
