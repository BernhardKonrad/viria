// Reinforcement-learning interface to the Viria engine.
//
// The learning agent decides the CORE decisions (phase choice as director, all actions inside
// a phase, transmission bids). Everything else (personal cards, Protection, mutation placement,
// transition number, Director's Bonus) is still handled by the rule bot — stage 2 can move
// more decisions over.
//
// Shared by the Node training server (training/env_server.ts) and the in-app NeuralBot, so the
// observation the network sees is identical in training and in the game.
import { CARD_DEFS, ALL_KINDS } from './cards';
import {
  canApply, hasActive, liveSupers, mutTotal, supply, victoryPoints, waitingOn,
} from './engine';
import { chooseBotAction, chooseCardPlay, nextBotMove } from './bot';
import type { Action, GameState, PhaseName, PlayerId } from './types';
import { BUBBLES } from './types';

// ---------------------------------------------------------------- action catalogue
const PHASES: PhaseName[] = ['attack', 'transition', 'production', 'transmission', 'superVirus'];
export const MAX_BID = 15;

export const ACTIONS: Action[] = [
  ...PHASES.map((phase): Action => ({ type: 'choosePhase', phase })),              // 0-4
  ...([1, 3, 6, 10] as const).map((size): Action => ({ type: 'attackDirect', size })), // 5-8
  ...([4, 8, 12] as const).map((amount): Action => ({ type: 'loadDC', amount })),     // 9-11
  { type: 'moveDC' },                                                               // 12
  { type: 'attackLymph' },                                                          // 13
  { type: 'moveSuper' },                                                            // 14
  { type: 'endTurn' },                                                              // 15
  { type: 'transitionRoll' },                                                       // 16
  { type: 'transitionReroll' },                                                     // 17
  { type: 'transitionChoose', to: 'productive' },                                   // 18
  { type: 'transitionChoose', to: 'latent' },                                       // 19
  { type: 'produce' },                                                              // 20
  { type: 'focusMutation' },                                                        // 21
  { type: 'buildSuper', build: true },                                              // 22
  { type: 'buildSuper', build: false },                                             // 23
  ...Array.from({ length: MAX_BID + 1 }, (_, amount): Action => ({ type: 'bid', amount })), // 24-39
  { type: 'secondAuction', yes: true },                                             // 40
  { type: 'secondAuction', yes: false },                                            // 41
];
export const N_ACTIONS = ACTIONS.length;
export const ACTION_NAMES = ACTIONS.map((a) => JSON.stringify(a).replace(/[{}"]/g, '').replace(/type:/, ''));

// ---------------------------------------------------------------- who decides what
/** The next decision in the game: a core decision for the learner, or an automatic rule-bot move. */
export type Pending =
  | { kind: 'core'; pid: PlayerId }
  | { kind: 'auto'; pid: PlayerId; action: Action }
  | { kind: 'over' };

/** All players are bots here (training / in-app bots). */
export function nextDecision(s: GameState, rnd: () => number = Math.random): Pending {
  const st = s.step;
  if (st.t === 'gameOver') return { kind: 'over' };
  if (st.t === 'cardWindow') {
    // rule bot plays personal cards (stage 1), then the director's phase choice is core
    for (let i = 0; i < s.players.length; i++) {
      const pid = (s.director + i) % s.players.length;
      const a = chooseCardPlay(s, pid);
      if (a) return { kind: 'auto', pid, action: a };
    }
    return { kind: 'core', pid: s.director };
  }
  const pid = waitingOn(s)[0];
  if (st.t === 'phaseTurn' || st.t === 'transmission') return { kind: 'core', pid };
  const a = chooseBotAction(s, pid, rnd);
  if (!a) throw new Error(`rule bot has no move in ${st.t}`);
  return { kind: 'auto', pid, action: a };
}

/** Is this a core decision (one the network makes)? */
export function isCoreDecision(s: GameState, pid: PlayerId): boolean {
  const st = s.step;
  if (st.t === 'cardWindow') return pid === s.director;
  return (st.t === 'phaseTurn' || st.t === 'transmission') && waitingOn(s).includes(pid);
}

export function legalMask(s: GameState, pid: PlayerId): Uint8Array {
  const m = new Uint8Array(N_ACTIONS);
  const st = s.step;
  // only test actions that can matter in this step (keeps it fast)
  let range: [number, number][] = [];
  if (st.t === 'cardWindow') range = [[0, 4]];
  else if (st.t === 'transmission') range = st.stage === 'secondOffer' ? [[40, 41]] : [[24, 39]];
  else if (st.t === 'phaseTurn') {
    if (st.phase === 'attack') range = [[5, 15]];
    else if (st.phase === 'transition') range = [[14, 19]];
    else if (st.phase === 'production') range = [[14, 15], [20, 21]];
    else range = [[22, 23]];
  }
  for (const [a, b] of range) for (let i = a; i <= b; i++) if (canApply(s, pid, ACTIONS[i])) m[i] = 1;
  if (!m.some((x) => x)) throw new Error(`no legal core action in ${st.t}`);
  return m;
}

// ---------------------------------------------------------------- observation
const STEP_KINDS = ['choosePhase', 'attack', 'transition', 'transitionPending', 'production', 'superVirus', 'bidSecret', 'bidDirector', 'secondOffer'] as const;
const HAND_KINDS = ALL_KINDS.filter((k) => !CARD_DEFS[k].treatment);

/**
 * Feature vector from the point of view of `me`, using only information `me` may see
 * (no hidden houses, hands or secret bids of others). Opponents are listed in seat order
 * after `me`, padded to 3 slots.
 */
export function observe(s: GameState, me: PlayerId): number[] {
  const f: number[] = [];
  const st = s.step;
  const n = s.players.length;
  const T = s.settings.targetVP;

  // --- decision context
  let kind: (typeof STEP_KINDS)[number] | null = null;
  if (st.t === 'cardWindow') kind = 'choosePhase';
  else if (st.t === 'phaseTurn') kind = st.phase === 'transition' && st.pendingRoll ? 'transitionPending' : st.phase;
  else if (st.t === 'transmission') kind = st.stage === 'secretBids' ? 'bidSecret' : st.stage === 'directorBid' ? 'bidDirector' : 'secondOffer';
  for (const k of STEP_KINDS) f.push(k === kind ? 1 : 0);
  const pt = st.t === 'phaseTurn' ? st : null;
  f.push(pt ? pt.actionsLeft / 3 : 0, pt ? pt.actionsUsed / 3 : 0, pt?.didMain ? 1 : 0);
  f.push(me === s.director ? 1 : 0, pt?.bonusUsers.includes(me) ? 1 : 0);
  const pr = pt?.pendingRoll;
  f.push(pr ? pr.roll / 20 : 0, pr?.options.includes('productive') ? 1 : 0, pr?.options.includes('latent') ? 1 : 0, pr?.rerolled ? 1 : 0);
  f.push(Math.min(s.round, 40) / 40, T / 10, n === 2 ? 1 : 0, n === 3 ? 1 : 0, n === 4 ? 1 : 0);
  f.push(hasActive(s, 'rti') ? 1 : 0, hasActive(s, 'protease') ? 1 : 0, hasActive(s, 'prep') ? 1 : 0);
  f.push(st.t === 'transmission' ? st.auction - 1 : 0);
  f.push(s.deck.length / 48);

  // --- players: me first, then opponents in seat order
  const seat = (i: number) => (me + i) % n;
  for (let i = 0; i < 4; i++) {
    if (i >= n) { for (let k = 0; k < PLAYER_FEATURES; k++) f.push(0); continue; }
    const pid = seat(i);
    const p = s.players[pid];
    const own = pid === me;
    const vp = victoryPoints(s, pid);
    const sv = liveSupers(p);
    const g: number[] = [
      1,                                            // present
      pid === s.director ? 1 : 0,
      own ? p.house / 20 : 0,                       // hidden for others
      p.dcBlood / 10, p.dcLymph / 10,
      p.infected / 5, p.productive / 5, p.latent / 5, p.transmitted / 5,
      sv.filter((v) => v.location === 'front').length / 2,
      sv.filter((v) => v.location === 'infected').length / 2,
      sv.filter((v) => v.location === 'productive').length / 2,
      (p.superViruses.length - sv.length) / 2,      // removed supers
      ...BUBBLES.map((b) => p.mutation[b] / 5),
      mutTotal(p) / 10,
      p.transitionNumber / 20,
      vp / T, Math.max(0, T - vp) / T,
      supply(s, p) / 35,
      p.hand.length / 5,
      s.active.filter((a) => a.holder === pid && a.card.kind === 'posAttack').length,
      s.active.filter((a) => a.holder === pid && a.card.kind === 'negAttack').length,
      s.active.filter((a) => a.holder === pid && a.card.kind === 'posProduction').length,
      s.active.filter((a) => a.holder === pid && a.card.kind === 'negProduction').length,
      ...(['infected', 'house', 'latent'] as const).map((t) =>
        s.active.some((a) => a.card.kind === 'resistance' && a.owner === pid && a.resistance?.type === t) ? 1 : 0),
      (s.active.find((a) => a.card.kind === 'directorBonus' && a.owner === pid)?.bonusTokens ?? 0) / 3,
      // bids are visible to the director in the director-bid stage
      st.t === 'transmission' && st.stage === 'directorBid' && !own ? (st.bids[pid] ?? 0) / 15 : 0,
    ];
    if (g.length !== PLAYER_FEATURES) throw new Error(`player features: ${g.length}`);
    f.push(...g);
  }
  // --- my hand, by kind
  const hand = s.players[me].hand;
  for (const k of HAND_KINDS) f.push(hand.filter((c) => c.kind === k).length / 2);
  return f;
}
const PLAYER_FEATURES = 32;
export const OBS_SIZE = STEP_KINDS.length + 3 + 2 + 4 + 5 + 3 + 1 + 1 + 4 * PLAYER_FEATURES + HAND_KINDS.length;

// ---------------------------------------------------------------- neural policy (inference)
export interface MLPWeights { sizes: number[]; W: number[][][]; b: number[][]; obsSize: number; actions: number }

/** Forward pass of the exported numpy MLP (ReLU hidden layers, linear output). */
export function forward(w: MLPWeights, x: number[]): number[] {
  let h = x;
  for (let l = 0; l < w.W.length; l++) {
    const W = w.W[l], b = w.b[l];
    const out = b.slice();
    for (let i = 0; i < h.length; i++) {
      const hi = h[i];
      if (hi === 0) continue;
      const row = W[i];
      for (let j = 0; j < out.length; j++) out[j] += hi * row[j];
    }
    h = l < w.W.length - 1 ? out.map((v) => (v > 0 ? v : 0)) : out;
  }
  return h;
}

/**
 * In-app bot driver: like nextBotMove, but core decisions of bots are made by the network.
 * Cards, Protection etc. stay with the rule bot (stage 1).
 */
export function nextNeuralBotMove(
  s: GameState, w: MLPWeights | null, rnd: () => number = Math.random,
): { pid: PlayerId; action: Action } | null {
  const m = nextBotMove(s, rnd);
  // safety net: a weak network can loop (e.g. always picking a useless phase) → rule bot takes over
  if (!m || !w || m.action.type === 'playCard' || s.round > 50) return m;
  if (!isCoreDecision(s, m.pid)) return m;
  return { pid: m.pid, action: neuralAction(w, s, m.pid) };
}

/** Best legal core action according to the network. */
export function neuralAction(w: MLPWeights, s: GameState, pid: PlayerId): Action {
  const q = forward(w, observe(s, pid));
  const mask = legalMask(s, pid);
  let best = -1;
  for (let i = 0; i < N_ACTIONS; i++) if (mask[i] && (best < 0 || q[i] > q[best])) best = i;
  return ACTIONS[best];
}
