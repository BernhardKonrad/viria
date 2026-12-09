// Reinforcement-learning interface to the Viria engine.
//
// Stage 1: the network makes the CORE decisions (phase choice as director, all actions inside a
//          phase, transmission bids); cards, Protection, mutation placement, transition number and
//          Director's Bonus stay with the rule bot. 170 features, 42 actions.
// Stage 2: the network makes EVERY decision. 229 features, 120 actions.
//          Everything new is APPENDED: the first 170 features and the first 42 actions are exactly
//          those of stage 1, so a stage-1 network can be widened and used as a starting point.
//
// Shared by the Node training server (training/env_server.ts) and the in-app NeuralBot, so the
// observation the network sees is identical in training and in the game.
import { CARD_DEFS, ALL_KINDS } from './cards';
import {
  applyAction, canApply, hasActive, RuleError, liveSupers, mutTotal, supply, victoryPoints, waitingOn,
} from './engine';
import { chooseBotAction, chooseCardPlay, nextBotMove } from './bot';
import type { Action, CardArgs, CardKind, GameState, MutationAlloc, PhaseName, PlayerId, ResistanceType } from './types';
import { BUBBLES } from './types';

export type Stufe = 1 | 2;

// ---------------------------------------------------------------- action catalogue
const PHASES: PhaseName[] = ['attack', 'transition', 'production', 'transmission', 'superVirus'];
export const MAX_BID = 15;

/** Stage-1 actions: fixed engine actions. */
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
export const N_ACTIONS_1 = ACTIONS.length; // 42

/** Stage-2 extra actions. Targets are RELATIVE seats (1 = next player after me, ...). */
type Ext =
  | { t: 'card'; kind: CardKind; rel?: number; size?: number; takeover?: 'alle' | 'verteilt'; res?: ResistanceType;
      prot?: 'gegen-mich' | 'positiv' | 'behandlung' }
  | { t: 'pass' }
  | { t: 'react'; yes: boolean }
  | { t: 'bonus'; use: boolean }
  | { t: 'mutation'; w: [number, number, number, number]; name: string }
  | { t: 'tz'; n: number };

const EXT: Ext[] = [
  // 42-47 cards without arguments
  ...(['rebound', 'latency', 'infection', 'posAttack', 'posProduction', 'directorBonus'] as CardKind[]).map((kind): Ext => ({ t: 'card', kind })),
  // 48-53 negative mutations on the player 1/2/3 seats after me
  ...[1, 2, 3].map((rel): Ext => ({ t: 'card', kind: 'negAttack', rel })),
  ...[1, 2, 3].map((rel): Ext => ({ t: 'card', kind: 'negProduction', rel })),
  // 54-57 spontaneous activation (0 = my own latent cell)
  ...[0, 1, 2, 3].map((rel): Ext => ({ t: 'card', kind: 'activation', rel })),
  // 58-60 remove a super virus of the player 1/2/3 seats after me
  ...[1, 2, 3].map((rel): Ext => ({ t: 'card', kind: 'removeSuper', rel })),
  // 61-72 superinfection: target seat x attack size
  ...[1, 2, 3].flatMap((rel) => [1, 3, 6, 10].map((size): Ext => ({ t: 'card', kind: 'superinfection', rel, size }))),
  // 73-76 virus takeover: all 4 from one player, or spread
  ...[1, 2, 3].map((rel): Ext => ({ t: 'card', kind: 'takeover', rel, takeover: 'alle' })),
  { t: 'card', kind: 'takeover', takeover: 'verteilt' },
  // 77-79 resistance mutation
  ...(['infected', 'house', 'latent'] as ResistanceType[]).map((res): Ext => ({ t: 'card', kind: 'resistance', res })),
  // 80-84 protection against an ACTIVE card
  { t: 'card', kind: 'protection', prot: 'gegen-mich' },
  ...[1, 2, 3].map((rel): Ext => ({ t: 'card', kind: 'protection', prot: 'positiv', rel })),
  { t: 'card', kind: 'protection', prot: 'behandlung' },
  // 85 done with cards for now (non-director in the card window)
  { t: 'pass' },
  // 86-87 Protection reaction to a card just played
  { t: 'react', yes: true }, { t: 'react', yes: false },
  // 88-89 Director's Bonus token
  { t: 'bonus', use: true }, { t: 'bonus', use: false },
  // 90-99 mutation placement profiles (attack, transition, production, transmission)
  { t: 'mutation', w: [1, 0, 0, 0], name: 'alles Angriff' },
  { t: 'mutation', w: [0, 1, 0, 0], name: 'alles Transition' },
  { t: 'mutation', w: [0, 0, 1, 0], name: 'alles Produktion' },
  { t: 'mutation', w: [0, 0, 0, 1], name: 'alles Transmission' },
  { t: 'mutation', w: [1, 1, 1, 1], name: 'gleich verteilt' },
  { t: 'mutation', w: [1, 0, 1, 0], name: 'Angriff + Produktion' },
  { t: 'mutation', w: [1, 1, 0, 0], name: 'Angriff + Transition' },
  { t: 'mutation', w: [0, 1, 1, 0], name: 'Transition + Produktion' },
  { t: 'mutation', w: [2, 1, 1, 0], name: 'Angriff betont' },
  { t: 'mutation', w: [1, 1, 2, 0], name: 'Produktion betont' },
  // 100-119 transition number 1..20
  ...Array.from({ length: 20 }, (_, i): Ext => ({ t: 'tz', n: i + 1 })),
];
export const N_ACTIONS_2 = N_ACTIONS_1 + EXT.length; // 120
export const N_ACTIONS = N_ACTIONS_1;                  // stage-1 default (kept for older callers)
export const nActions = (stufe: Stufe) => (stufe === 1 ? N_ACTIONS_1 : N_ACTIONS_2);

function extName(e: Ext): string {
  switch (e.t) {
    case 'card': return `card ${e.kind}${e.rel !== undefined ? ` rel${e.rel}` : ''}${e.size ? ` x${e.size}` : ''}${e.takeover ? ` ${e.takeover}` : ''}${e.res ? ` ${e.res}` : ''}${e.prot ? ` ${e.prot}` : ''}`;
    case 'pass': return 'pass';
    case 'react': return `react ${e.yes ? 'protect' : 'no'}`;
    case 'bonus': return `directorBonus ${e.use ? 'use' : 'no'}`;
    case 'mutation': return `mutation ${e.name}`;
    case 'tz': return `transitionNumber ${e.n}`;
  }
}
export const ACTION_NAMES = [
  ...ACTIONS.map((a) => JSON.stringify(a).replace(/[{}"]/g, '').replace(/type:/, '')),
  ...EXT.map(extName),
];

/** Split `total` points according to weights (largest remainder). */
export function verteile(total: number, w: number[]): MutationAlloc {
  const sum = w.reduce((a, b) => a + b, 0);
  const roh = w.map((x) => (total * x) / sum);
  const ganz = roh.map(Math.floor);
  let rest = total - ganz.reduce((a, b) => a + b, 0);
  const reihenfolge = roh.map((x, i) => ({ i, f: x - Math.floor(x) })).sort((a, b) => b.f - a.f || a.i - b.i);
  for (const { i } of reihenfolge) { if (rest <= 0) break; if (w[i] > 0) { ganz[i]++; rest--; } }
  return { attack: ganz[0], transition: ganz[1], production: ganz[2], transmission: ganz[3] };
}

/** Engine action for action index `idx` of player `me`, or null if it makes no sense now. */
export function toAction(s: GameState, me: PlayerId, idx: number): Action | null {
  if (idx < N_ACTIONS_1) return ACTIONS[idx];
  const e = EXT[idx - N_ACTIONS_1];
  if (!e) return null;
  const n = s.players.length;
  const p = s.players[me];
  const seat = (rel: number) => (rel < n ? (me + rel) % n : -1);
  switch (e.t) {
    case 'pass': return { type: 'pass' };
    case 'react': {
      if (!e.yes) return { type: 'react', cardId: null };
      const c = p.hand.find((x) => x.kind === 'protection');
      return c ? { type: 'react', cardId: c.id } : null;
    }
    case 'bonus': return { type: 'useDirectorBonus', use: e.use };
    case 'mutation': return { type: 'placeMutation', alloc: verteile(mutTotal(p), e.w) };
    case 'tz': return { type: 'chooseTransitionNumber', n: e.n };
    case 'card': {
      const card = p.hand.find((x) => x.kind === e.kind);
      if (!card) return null;
      const args: CardArgs = {};
      if (e.rel !== undefined && e.kind !== 'takeover') {
        const t = seat(e.rel);
        if (t < 0) return null;
        args.targetPlayer = t;
      }
      switch (e.kind) {
        case 'removeSuper': {
          const sv = liveSupers(s.players[args.targetPlayer!])[0];
          if (!sv) return null;
          args.superId = sv.id;
          break;
        }
        case 'superinfection': args.attackSize = e.size; break;
        case 'takeover': {
          const tk: Record<number, number> = {};
          if (e.takeover === 'alle') {
            const t = seat(e.rel!);
            if (t < 0 || t === me) return null;
            tk[t] = 4;
          } else {
            const others = s.players.filter((q) => q.id !== me);
            others.forEach((q, i) => { tk[q.id] = Math.floor(4 / others.length) + (i < 4 % others.length ? 1 : 0); });
          }
          args.takeover = tk;
          delete args.targetPlayer;
          break;
        }
        case 'resistance': args.resistanceType = e.res; break;
        case 'protection': {
          delete args.targetPlayer;
          let ziel;
          if (e.prot === 'gegen-mich') {
            ziel = s.active.find((a) =>
              (a.holder === me && (a.card.kind === 'negAttack' || a.card.kind === 'negProduction')) ||
              (a.card.kind === 'removeSuper' && a.superRef?.player === me));
          } else if (e.prot === 'positiv') {
            const t = seat(e.rel!);
            if (t < 0) return null;
            ziel = s.active.find((a) => a.owner === t &&
              ['posAttack', 'posProduction', 'directorBonus', 'resistance'].includes(a.card.kind));
          } else {
            ziel = s.active.find((a) => ['rti', 'protease', 'prep'].includes(a.card.kind));
          }
          if (!ziel) return null;
          args.activeCardId = ziel.card.id;
          break;
        }
        default:
      }
      return { type: 'playCard', cardId: card.id, args };
    }
  }
}

// ---------------------------------------------------------------- who decides what
/** The next decision in the game: a decision for the agent, or an automatic rule-bot move. */
export type Pending =
  | { kind: 'core'; pid: PlayerId }
  | { kind: 'auto'; pid: PlayerId; action: Action }
  | { kind: 'over' };

/**
 * Next decision, assuming all players are bots (training).
 * Stage 1: cards etc. are automatic (rule bot). Stage 2: everything is a decision for the agent;
 * in the card window every non-director is asked in turn (card or "pass"), then the director
 * (card or phase). Any card resets the round of passes.
 */
export function nextDecision(s: GameState, rnd: () => number = Math.random, stufe: Stufe = 1): Pending {
  const st = s.step;
  if (st.t === 'gameOver') return { kind: 'over' };
  if (st.t === 'cardWindow') {
    if (stufe === 2) {
      for (let i = 1; i < s.players.length; i++) {
        const pid = (s.director + i) % s.players.length;
        if (!st.humanReady.includes(pid)) return { kind: 'core', pid };
      }
      return { kind: 'core', pid: s.director };
    }
    // stage 1: rule bot plays personal cards, then the director's phase choice is a decision
    for (let i = 0; i < s.players.length; i++) {
      const pid = (s.director + i) % s.players.length;
      const a = chooseCardPlay(s, pid);
      if (a) return { kind: 'auto', pid, action: a };
    }
    return { kind: 'core', pid: s.director };
  }
  const pid = waitingOn(s)[0];
  if (stufe === 2 || st.t === 'phaseTurn' || st.t === 'transmission') return { kind: 'core', pid };
  const a = chooseBotAction(s, pid, rnd);
  if (!a) throw new Error(`rule bot has no move in ${st.t}`);
  return { kind: 'auto', pid, action: a };
}

/**
 * Rule-bot move for a decision that `nextDecision` handed to an agent (used for non-learner seats
 * in evaluation games, and as the safety net in the app).
 */
export function ruleMoveFor(s: GameState, pid: PlayerId, rnd: () => number = Math.random): Action {
  if (s.step.t === 'cardWindow') {
    const card = chooseCardPlay(s, pid);
    if (card) return card;
    if (pid !== s.director) return { type: 'pass' };
  }
  const a = chooseBotAction(s, pid, rnd);
  if (!a) throw new Error(`rule bot has no move in ${s.step.t}`);
  return a;
}

/** Is this a decision the network makes (for this stage)? */
export function isCoreDecision(s: GameState, pid: PlayerId, stufe: Stufe = 1): boolean {
  const st = s.step;
  if (st.t === 'gameOver') return false;
  if (stufe === 2) return st.t === 'cardWindow' || waitingOn(s).includes(pid);
  if (st.t === 'cardWindow') return pid === s.director;
  return (st.t === 'phaseTurn' || st.t === 'transmission') && waitingOn(s).includes(pid);
}

/** Action indices that can be legal in this decision (before checking the rules): the range of the
 *  decision type, cards only if a card of that kind is in hand. Ascending order. */
function kandidaten(s: GameState, pid: PlayerId, stufe: Stufe): number[] {
  const st = s.step;
  let range: [number, number][] = [];
  const KARTEN: [number, number] = [42, 84];
  if (st.t === 'cardWindow') {
    if (stufe === 1) range = [[0, 4]];
    else range = pid === s.director ? [[0, 4], KARTEN] : [KARTEN, [85, 85]];
  } else if (st.t === 'transmission') range = st.stage === 'secondOffer' ? [[40, 41]] : [[24, 39]];
  else if (st.t === 'phaseTurn') {
    if (st.phase === 'attack') range = [[5, 15]];
    else if (st.phase === 'transition') range = [[14, 19]];
    else if (st.phase === 'production') range = [[14, 15], [20, 21]];
    else range = [[22, 23]];
  } else if (stufe === 2) {
    if (st.t === 'reaction') range = [[86, 87]];
    else if (st.t === 'directorBonusOffer') range = [[88, 89]];
    else if (st.t === 'placeMutation') range = [[90, 99]];
    else if (st.t === 'chooseTransitionNumber') range = [[100, 119]];
  }
  const hand = new Set(s.players[pid].hand.map((c) => c.kind));
  const out: number[] = [];
  for (const [a, b] of range) {
    for (let i = a; i <= b; i++) {
      if (i >= 42 && i <= 84 && !hand.has((EXT[i - 42] as { kind: CardKind }).kind)) continue; // fast skip
      out.push(i);
    }
  }
  return out;
}

const istErlaubt = (s: GameState, pid: PlayerId, i: number) => {
  const act = toAction(s, pid, i);
  return act !== null && canApply(s, pid, act);
};

/** The state after action i, or null if i is not legal here (same check as legalMask, but the copied
 *  state is kept so the caller does not have to apply the action a second time). */
export function versuche(s: GameState, pid: PlayerId, i: number): GameState | null {
  const act = toAction(s, pid, i);
  if (act === null) return null;
  try { return applyAction(s, pid, act); } catch (e) { if (e instanceof RuleError) return null; throw e; }
}

/** legalMask plus the resulting state of every legal action (training server: saves one copy per move). */
export function legalMaskMitZustaenden(s: GameState, pid: PlayerId, stufe: Stufe): [Uint8Array, Map<number, GameState>] {
  const m = new Uint8Array(nActions(stufe));
  const z = new Map<number, GameState>();
  for (const i of kandidaten(s, pid, stufe)) {
    const n = versuche(s, pid, i);
    if (n) { m[i] = 1; z.set(i, n); }
  }
  if (!z.size) throw new Error(`no legal action in ${s.step.t} (stage ${stufe})`);
  return [m, z];
}

/** besteErlaubte plus the resulting state (training server). */
export function besteErlaubteMitZustand(s: GameState, pid: PlayerId, q: ArrayLike<number>, stufe: Stufe): [number, GameState] {
  const k = kandidaten(s, pid, stufe).sort((a, b) => q[b] - q[a] || a - b);
  for (const i of k) { const n = versuche(s, pid, i); if (n) return [i, n]; }
  throw new Error(`no legal action in ${s.step.t} (stage ${stufe})`);
}

export function legalMask(s: GameState, pid: PlayerId, stufe: Stufe = 1): Uint8Array {
  const m = new Uint8Array(nActions(stufe));
  for (const i of kandidaten(s, pid, stufe)) if (istErlaubt(s, pid, i)) m[i] = 1;
  if (!m.some((x) => x)) throw new Error(`no legal action in ${s.step.t} (stage ${stufe})`);
  return m;
}

/** Index of the best legal action for Q-values q: the same as argmax over legalMask (ties -> lowest index),
 *  but the rules are only checked for candidates in order of q until the first legal one. Every check
 *  copies the whole game state, so this is several times faster than building the full mask. */
export function besteErlaubte(s: GameState, pid: PlayerId, q: ArrayLike<number>, stufe: Stufe): number {
  const k = kandidaten(s, pid, stufe).sort((a, b) => q[b] - q[a] || a - b);
  for (const i of k) if (istErlaubt(s, pid, i)) return i;
  throw new Error(`no legal action in ${s.step.t} (stage ${stufe})`);
}

// ---------------------------------------------------------------- observation
const STEP_KINDS = ['choosePhase', 'attack', 'transition', 'transitionPending', 'production', 'superVirus', 'bidSecret', 'bidDirector', 'secondOffer'] as const;
const HAND_KINDS = ALL_KINDS.filter((k) => !CARD_DEFS[k].treatment);
const TREATMENTS = ALL_KINDS.filter((k) => CARD_DEFS[k].treatment);
const PLAYER_FEATURES = 32;
export const OBS_SIZE_1 = STEP_KINDS.length + 3 + 2 + 4 + 5 + 3 + 1 + 1 + 4 * PLAYER_FEATURES + HAND_KINDS.length; // 170
const EXT_FEATURES = 7 + (ALL_KINDS.length + 4 + 5 + 1 + 1) + 2 + 4 + 2 + TREATMENTS.length + 5; // 59
export const OBS_SIZE_2 = OBS_SIZE_1 + EXT_FEATURES; // 229
export const OBS_SIZE = OBS_SIZE_1;
export const obsSize = (stufe: Stufe) => (stufe === 1 ? OBS_SIZE_1 : OBS_SIZE_2);

/**
 * Feature vector from the point of view of `me`, using only information `me` may see
 * (no hidden houses, hands or secret bids of others). Opponents are listed in seat order
 * after `me`, padded to 3 slots. Stage 1 uses the first OBS_SIZE_1 entries.
 */
export function observe(s: GameState, me: PlayerId, stufe: Stufe = 1): number[] {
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
      1,
      pid === s.director ? 1 : 0,
      own ? p.house / 20 : 0,                       // hidden for others
      p.dcBlood / 10, p.dcLymph / 10,
      p.infected / 5, p.productive / 5, p.latent / 5, p.transmitted / 5,
      sv.filter((v) => v.location === 'front').length / 2,
      sv.filter((v) => v.location === 'infected').length / 2,
      sv.filter((v) => v.location === 'productive').length / 2,
      (p.superViruses.length - sv.length) / 2,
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
      st.t === 'transmission' && st.stage === 'directorBid' && !own ? (st.bids[pid] ?? 0) / 15 : 0,
    ];
    f.push(...g);
  }
  const hand = s.players[me].hand;
  for (const k of HAND_KINDS) f.push(hand.filter((c) => c.kind === k).length / 2);
  if (stufe === 1) return f;

  // ===================== stage-2 features (appended) =====================
  const rel = (pid: PlayerId) => (pid - me + n) % n;
  // which kind of stage-2 decision (7)
  f.push(st.t === 'cardWindow' && me !== s.director ? 1 : 0, st.t === 'cardWindow' && me === s.director ? 1 : 0,
    st.t === 'reaction' ? 1 : 0, st.t === 'directorBonusOffer' ? 1 : 0,
    st.t === 'placeMutation' && st.reason === 'setup' ? 1 : 0, st.t === 'placeMutation' && st.reason === 'production' ? 1 : 0,
    st.t === 'chooseTransitionNumber' ? 1 : 0);
  // the card on top of the stack (32)
  const top = st.t === 'reaction' ? s.stack.at(-1) : undefined;
  for (const k of ALL_KINDS) f.push(top?.card.kind === k ? 1 : 0);
  for (let r = 0; r < 4; r++) f.push(top && rel(top.player) === r ? 1 : 0);
  const zielSitz = top?.args.targetPlayer;
  for (let r = 0; r < 4; r++) f.push(top && zielSitz !== undefined && rel(zielSitz) === r ? 1 : 0);
  f.push(top && zielSitz === undefined ? 1 : 0);
  f.push(top && (top.args.takeover?.[me] ?? 0) > 0 ? (top.args.takeover![me]) / 4 : 0);
  f.push(s.stack.length / 3);
  // my mutation points (2)
  f.push(s.players[me].mutationPending / 10, mutTotal(s.players[me]) / 10);
  // who has already passed in the card window (4)
  for (let r = 0; r < 4; r++) f.push(st.t === 'cardWindow' && r < n && st.humanReady.includes(seat(r)) ? 1 : 0);
  // production relocation vs setup is in the 7 above; how many points each bubble would get "evenly" (2)
  f.push(st.t === 'placeMutation' ? mutTotal(s.players[me]) / 10 : 0, st.t === 'placeMutation' ? s.players[me].mutationPending / 5 : 0);
  // treatments already used up (public: discard pile) (7)
  const weg = new Set([...s.discard.map((c) => c.kind), ...s.active.map((a) => a.card.kind)]);
  for (const k of TREATMENTS) f.push(weg.has(k) ? 1 : 0);
  // Director's Bonus offer: for which phase (5)
  for (const ph of PHASES) f.push(st.t === 'directorBonusOffer' && st.phase === ph ? 1 : 0);
  return f;
}

// ---------------------------------------------------------------- neural policy (inference)
export interface MLPWeights { sizes: number[]; W: number[][][]; b: number[][]; obsSize: number; actions: number }
export const stufeOf = (w: MLPWeights): Stufe => (w.actions === N_ACTIONS_1 ? 1 : 2);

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

/** Best legal action according to the network. */
export function neuralAction(w: MLPWeights, s: GameState, pid: PlayerId): Action {
  const stufe = stufeOf(w);
  const q = forward(w, observe(s, pid, stufe));
  return toAction(s, pid, besteErlaubte(s, pid, q, stufe))!;
}

/**
 * In-app bot driver. Stage-1 network: like nextBotMove, but the bots' core decisions come from
 * the network. Stage-2 network: bots make every decision with the network; in the card window
 * every bot is asked (card or pass) before a bot director chooses the phase, and the director
 * waits for the humans to tap "Done".
 */
export function nextNeuralBotMove(
  s: GameState, w: MLPWeights | null, rnd: () => number = Math.random,
): { pid: PlayerId; action: Action } | null {
  // safety net: a weak network can loop (e.g. always picking a useless phase) → rule bot takes over
  if (!w || s.round > 50) return nextBotMove(s, rnd);
  if (stufeOf(w) === 1) {
    const m = nextBotMove(s, rnd);
    if (!m || m.action.type === 'playCard' || !isCoreDecision(s, m.pid, 1)) return m;
    return { pid: m.pid, action: neuralAction(w, s, m.pid) };
  }
  const st = s.step;
  if (st.t === 'gameOver') return null;
  if (st.t === 'cardWindow') {
    for (let i = 1; i < s.players.length; i++) {
      const pid = (s.director + i) % s.players.length;
      if (s.players[pid].isBot && !st.humanReady.includes(pid)) return { pid, action: neuralAction(w, s, pid) };
    }
    const d = s.players[s.director];
    if (!d.isBot) return null;
    if (!s.players.every((q) => q.isBot || st.humanReady.includes(q.id))) return null;
    return { pid: d.id, action: neuralAction(w, s, d.id) };
  }
  for (const pid of waitingOn(s)) if (s.players[pid].isBot) return { pid, action: neuralAction(w, s, pid) };
  return null;
}

// ---------------------------------------------------------------- explanations (test helper "what does the bot think?")
const PHASE_NAME: Record<string, string> = {
  attack: 'Attack', transition: 'Transition', production: 'Production', transmission: 'Transmission', superVirus: 'Super Virus',
};

/** Human-readable label of a catalogue action for player `pid` in state `s`. */
export function aktionLabel(s: GameState, pid: PlayerId, idx: number): string {
  const a = toAction(s, pid, idx);
  if (!a) return ACTION_NAMES[idx] ?? `#${idx}`;
  const name = (p: number | undefined) => (p === undefined ? '' : s.players[p]?.name ?? `P${p}`);
  switch (a.type) {
    case 'choosePhase': return `Phase: ${PHASE_NAME[a.phase]}`;
    case 'attackDirect': return `Attack with ${a.size}`;
    case 'loadDC': return `Load dendritic cell (${a.amount})`;
    case 'moveDC': return 'Move dendritic cell';
    case 'attackLymph': return 'Attack from lymph node';
    case 'moveSuper': return 'Move super virus';
    case 'endTurn': return 'End turn';
    case 'transitionRoll': return 'Roll for transition';
    case 'transitionReroll': return 'Roll again';
    case 'transitionChoose': return `→ ${a.to}`;
    case 'produce': return 'Produce';
    case 'focusMutation': return 'Focus on mutation';
    case 'buildSuper': return a.build ? 'Build super virus' : 'No super virus';
    case 'bid': return `Bid ${a.amount}`;
    case 'secondAuction': return a.yes ? 'Second auction' : 'No second auction';
    case 'pass': return 'Pass (no card)';
    case 'react': return a.cardId === null ? 'Let it happen' : 'Play Protection';
    case 'useDirectorBonus': return a.use ? "Use Director's Bonus" : "Keep Director's Bonus";
    case 'chooseTransitionNumber': return `Transition number ${a.n}`;
    case 'placeMutation': {
      const teile = (['attack', 'transition', 'production', 'transmission'] as const)
        .filter((b) => a.alloc[b] > 0).map((b) => `${PHASE_NAME[b]} ${a.alloc[b]}`);
      return `Mutation: ${teile.join(' · ') || 'none'}`;
    }
    case 'playCard': {
      const karte = s.players[pid].hand.find((c) => c.id === a.cardId);
      const titel = karte ? CARD_DEFS[karte.kind].title : 'card';
      const ziel = a.args.targetPlayer !== undefined ? ` → ${name(a.args.targetPlayer)}` : '';
      const extra = a.args.attackSize ? ` (${a.args.attackSize})` : a.args.resistanceType ? ` (${a.args.resistanceType})` : '';
      return `Play ${titel}${ziel}${extra}`;
    }
    default: return ACTION_NAMES[idx] ?? `#${idx}`;
  }
}

/** The k best legal actions of the network with their values (only for decisions the network makes). */
export function neuralTop(w: MLPWeights, s: GameState, pid: PlayerId, k = 3): { label: string; q: number }[] {
  const stufe = stufeOf(w);
  if (!isCoreDecision(s, pid, stufe)) return [];
  const q = forward(w, observe(s, pid, stufe));
  const mask = legalMask(s, pid, stufe);
  return [...mask.keys()].filter((i) => mask[i]).sort((a, b) => q[b] - q[a]).slice(0, k)
    .map((i) => ({ label: aktionLabel(s, pid, i), q: q[i] }));
}
