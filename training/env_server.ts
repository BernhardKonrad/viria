// Gym-like environment server for Python. Runs many Viria games in parallel and speaks
// JSON lines over stdin/stdout. Bundled with esbuild (npm run build:env).
//
//   -> {"cmd":"init","envs":64,"players":3,"targetVP":8,"seed":1,"learners":"all"|[0],
//       "stufe":1|2, "gegner":"regel"|"<pfad zu einem Modell.json>"}
//   <- {"obsSize":..,"nActions":..,"actionNames":[..]}  then a "requests" message
//   -> {"cmd":"step","actions":[a_env0, a_env1, ...]}     (one action per pending request)
//   <- {"requests":[{env,pid,obs,mask,vp}...],"ended":[{env,rewards,winner,vp,rounds}...]}
//
// Every env always has exactly one pending decision for a learner seat. Finished games are
// reported in "ended" (before that env's new request) and restarted automatically.
// learners = "all": self-play, every seat is the network. learners = [0]: seat 0 is the
// network, all other seats are the opponent ("gegner"): the rule bot, or a saved network.
import * as fs from 'node:fs';
import * as readline from 'node:readline';
import { applyAction, newGame, victoryPoints } from '../src/engine/engine';
import {
  ACTION_NAMES, legalMask, neuralAction, nextDecision, nActions, obsSize, observe, ruleMoveFor, toAction,
  stufeOf, type MLPWeights, type Stufe,
} from '../src/engine/rl';
import type { Action, GameState, PlayerId, Variante } from '../src/engine/types';

interface Env { s: GameState; pid: PlayerId; seed: number }
interface Config {
  envs: number; players: number | number[]; targetVP: number; seed: number; learners: 'all' | number[];
  stufe: Stufe; gegner: string; variante: Variante; lehrer: boolean;
}

let cfg: Config;
let envs: Env[] = [];
let seedCounter = 0;
let rngState = 1;
let gegnerNetz: MLPWeights | null = null;
const rnd = () => { rngState = (rngState * 16807) % 2147483647; return rngState / 2147483647; };
const MAX_DECISIONS = 8000;

const isLearner = (pid: PlayerId) => cfg.learners === 'all' || cfg.learners.includes(pid);

function freshGame(): { s: GameState; seed: number } {
  const seed = cfg.seed * 1_000_003 + seedCounter++;
  const n = Array.isArray(cfg.players) ? cfg.players[seed % cfg.players.length] : cfg.players;
  const s = newGame({
    seed, targetVP: cfg.targetVP, variante: cfg.variante,
    players: Array.from({ length: n }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })),
  });
  return { s, seed };
}

function trim(s: GameState) { if (s.log.length > 4) s.log = s.log.slice(-4); }

/** Move of a non-learner seat for a decision that is "core" in this stage. */
function gegnerZug(s: GameState, pid: PlayerId): Action {
  if (!gegnerNetz) return ruleMoveFor(s, pid, rnd);
  // a saved network as opponent: it decides what its own stage covers, the rule bot the rest
  const st = s.step;
  if (stufeOf(gegnerNetz) === 2) return neuralAction(gegnerNetz, s, pid);
  const kern = st.t === 'phaseTurn' || st.t === 'transmission' || (st.t === 'cardWindow' && pid === s.director);
  if (st.t === 'cardWindow') {
    const regel = ruleMoveFor(s, pid, rnd);
    if (regel.type === 'playCard' || pid !== s.director) return regel;
  }
  return kern ? neuralAction(gegnerNetz, s, pid) : ruleMoveFor(s, pid, rnd);
}

interface Ended { env: number; rewards: number[]; winner: number; vp: number[]; rounds: number; players: number }

/** Advance until a learner decision is pending. Restarts finished games. */
function advance(i: number, ended: Ended[]) {
  let e = envs[i];
  for (let guard = 0; ; guard++) {
    const d = nextDecision(e.s, rnd, cfg.stufe);
    if (d.kind === 'over' || guard > MAX_DECISIONS) {
      const st = e.s.step;
      const winner = st.t === 'gameOver' ? st.winner : -1;
      const n = e.s.players.length;
      ended.push({
        env: i, winner, rounds: e.s.round, players: n,
        vp: e.s.players.map((p) => victoryPoints(e.s, p.id)),
        rewards: e.s.players.map((p) => (winner < 0 ? 0 : p.id === winner ? 1 : -1 / (n - 1))),
      });
      const g = freshGame();
      envs[i] = e = { s: g.s, seed: g.seed, pid: -1 };
      continue;
    }
    if (d.kind === 'core' && isLearner(d.pid)) { e.pid = d.pid; return; }
    const action = d.kind === 'auto' ? d.action : gegnerZug(e.s, d.pid);
    e.s = applyAction(e.s, d.pid, action);
    trim(e.s);
  }
}

const gleich = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/**
 * Lehrer (DQfD): welcher Katalog-Zug entspricht dem, was der Regel-Bot hier tun wuerde?
 * Exakt gleiche Engine-Aktion bevorzugt; sonst die naechstliegende (gleiche Karte, aehnliche
 * Mutationsverteilung). -1, wenn es keine Entsprechung gibt.
 */
function lehrerIndex(s: GameState, pid: PlayerId, mask: Uint8Array): number {
  const regel = ruleMoveFor(s, pid, rnd);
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

/** Entscheidungen, die es erst in Stufe 2 gibt (dort hilft der Lehrer). */
function neueEntscheidung(s: GameState): boolean {
  const t = s.step.t;
  return t === 'cardWindow' || t === 'reaction' || t === 'directorBonusOffer' || t === 'placeMutation' || t === 'chooseTransitionNumber';
}

function requests() {
  return envs.map((e, i) => {
    const mask = legalMask(e.s, e.pid, cfg.stufe);
    return {
      env: i, pid: e.pid, obs: observe(e.s, e.pid, cfg.stufe), mask: Array.from(mask),
      vp: victoryPoints(e.s, e.pid), target: e.s.settings.targetVP,
      ...(cfg.lehrer ? { lehrer: lehrerIndex(e.s, e.pid, mask), neu: cfg.stufe === 2 && neueEntscheidung(e.s) } : {}),
    };
  });
}

function send(o: unknown) { process.stdout.write(JSON.stringify(o) + '\n'); }

const rl = readline.createInterface({ input: process.stdin });
rl.on('line', (line) => {
  try {
    const msg = JSON.parse(line.replace(/^﻿/, ''));
    if (msg.cmd === 'init') {
      cfg = { envs: 32, players: 3, targetVP: 8, seed: 1, learners: 'all', stufe: 1, gegner: 'regel', variante: 'original', lehrer: false, ...msg };
      gegnerNetz = cfg.gegner && cfg.gegner !== 'regel' ? JSON.parse(fs.readFileSync(cfg.gegner, 'utf8')) : null;
      rngState = (cfg.seed % 2147483646) + 1;
      seedCounter = 0;
      envs = [];
      const ended: Ended[] = [];
      for (let i = 0; i < cfg.envs; i++) { const g = freshGame(); envs.push({ s: g.s, seed: g.seed, pid: -1 }); advance(i, ended); }
      send({ obsSize: obsSize(cfg.stufe), nActions: nActions(cfg.stufe), actionNames: ACTION_NAMES.slice(0, nActions(cfg.stufe)) });
      send({ requests: requests(), ended: [] });
    } else if (msg.cmd === 'step') {
      const ended: Ended[] = [];
      msg.actions.forEach((a: number, i: number) => {
        const e = envs[i];
        const action = toAction(e.s, e.pid, a);
        if (!action) throw new Error(`illegal action ${a} (${ACTION_NAMES[a]}) for env ${i}`);
        e.s = applyAction(e.s, e.pid, action);
        trim(e.s);
        advance(i, ended);
      });
      send({ requests: requests(), ended });
    } else if (msg.cmd === 'close') {
      process.exit(0);
    } else send({ error: `unknown cmd ${msg.cmd}` });
  } catch (err) {
    send({ error: String((err as Error).stack ?? err) });
  }
});
