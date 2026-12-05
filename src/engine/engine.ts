import { CARD_DEFS, RESISTANCE_COST, ALL_KINDS } from './cards';
import type {
  Action, ActiveCard, BubblePhase, Card, CardArgs, CardKind, GameState, LogEntry, MutationAlloc,
  PhaseName, Player, PlayerId, ResistanceType, StackEntry, Variante,
} from './types';
import { BUBBLES } from './types';

export class RuleError extends Error {}
const fail = (msg: string): never => { throw new RuleError(msg); };

/**
 * Deep copy of plain game data (numbers, strings, arrays, objects). Much faster than structuredClone,
 * which took about two thirds of the simulation time. Requires that no object is referenced twice.
 */
export function kopie<T>(x: T): T {
  if (typeof x !== 'object' || x === null) return x;
  if (Array.isArray(x)) {
    const out = new Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = kopie(x[i]);
    return out as T;
  }
  const out: Record<string, unknown> = {};
  for (const k in x) out[k] = kopie(x[k]);
  return out as T;
}

// ---------------------------------------------------------------- RNG
export function rand(s: GameState): number {
  s.rng = (s.rng + 0x6d2b79f5) | 0;
  let t = s.rng;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
export const d20 = (s: GameState) => 1 + Math.floor(rand(s) * 20);
function shuffle<T>(s: GameState, a: T[]) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand(s) * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
}

// ---------------------------------------------------------------- constants
export const ATTACK_NEED: Record<number, number> = { 1: 13, 3: 10, 6: 6, 10: 3 };
export const LYMPH_NEED = 8;
export function productionYield(total: number): number {
  if (total <= 0) return 0;
  if (total <= 3) return 4;
  if (total <= 6) return 5;
  if (total <= 9) return 6;
  if (total <= 12) return 7;
  if (total <= 15) return 8;
  if (total <= 18) return 9;
  return 10;
}
export const PHASE_LABEL: Record<PhaseName, string> = {
  attack: 'Attack', transition: 'Transition', production: 'Production',
  transmission: 'Transmission', superVirus: 'Super Virus',
};

// ---------------------------------------------------------------- helpers
export const emptyAlloc = (): MutationAlloc => ({ attack: 0, transition: 0, production: 0, transmission: 0 });
export const mutTotal = (p: Player) => BUBBLES.reduce((a, b) => a + p.mutation[b], 0) + p.mutationPending;
export const seatOrder = (s: GameState, start: PlayerId): PlayerId[] =>
  s.players.map((_, i) => (start + i) % s.players.length);
export const activeOf = (s: GameState, kind: CardKind) => s.active.filter((a) => a.card.kind === kind);
export const hasActive = (s: GameState, kind: CardKind) => s.active.some((a) => a.card.kind === kind);

export function liveSupers(p: Player) { return p.superViruses.filter((v) => v.removedUntilDirector === null); }

export function supply(s: GameState, p: Player): number {
  let used = p.house + p.dcBlood + p.dcLymph + p.infected + p.productive + p.latent + p.transmitted + p.superViruses.length;
  for (const a of s.active) {
    if (a.owner !== p.id) continue;
    used += a.bonusTokens ?? 0;
    used += a.resistance?.viruses ?? 0;
  }
  return Math.max(0, s.settings.tokensPerPlayer - used);
}

export function victoryPoints(s: GameState, pid: PlayerId): number {
  const p = s.players[pid];
  const res = s.active.filter((a) => a.card.kind === 'resistance' && a.owner === pid).length;
  return p.latent + p.transmitted + liveSupers(p).length + res;
}

export function isResistant(s: GameState, pid: PlayerId, type: ResistanceType): boolean {
  return s.active.some((a) => a.card.kind === 'resistance' && a.owner === pid && a.resistance?.type === type);
}

function log(s: GameState, text: string, extra: Partial<LogEntry> = {}) {
  const n = (s.log.at(-1)?.n ?? 0) + 1;
  s.log.push({ n, text, ...extra });
  if (s.log.length > 300) s.log.splice(0, s.log.length - 300);
}
const nm = (s: GameState, pid: PlayerId) => s.players[pid].name;

function directorish(s: GameState, pid: PlayerId): boolean {
  if (pid === s.director) return true;
  const st = s.step;
  return st.t === 'phaseTurn' && st.bonusUsers.includes(pid);
}

export function attackModifier(s: GameState, pid: PlayerId, opts: { director: boolean }): number {
  const p = s.players[pid];
  let m = p.mutation.attack;
  m += s.active.filter((a) => a.card.kind === 'posAttack' && a.holder === pid).length;
  m -= s.active.filter((a) => a.card.kind === 'negAttack' && a.holder === pid).length;
  if (hasActive(s, 'rti')) m -= 5;
  if (opts.director) m += 3;
  return m;
}
export function superinfectionModifier(s: GameState, pid: PlayerId): number {
  const p = s.players[pid];
  let m = p.mutation.attack;
  m += s.active.filter((a) => a.card.kind === 'posAttack' && a.holder === pid).length;
  m -= s.active.filter((a) => a.card.kind === 'negAttack' && a.holder === pid).length;
  return m;
}
export function productionModifier(s: GameState, pid: PlayerId): number {
  const p = s.players[pid];
  let m = 2 * p.mutation.production;
  m += 2 * s.active.filter((a) => a.card.kind === 'posProduction' && a.holder === pid).length;
  m -= 2 * s.active.filter((a) => a.card.kind === 'negProduction' && a.holder === pid).length;
  if (hasActive(s, 'protease')) m -= 10;
  return m;
}
export function superCost(s: GameState, pid: PlayerId) {
  return { viruses: 5, mutation: directorish(s, pid) ? 3 : 4 };
}
export function canBuildSuper(s: GameState, pid: PlayerId): boolean {
  const p = s.players[pid];
  if (p.superViruses.length >= 2) return false;
  const need = p.superViruses.length === 0 ? 2 : 5;
  const c = superCost(s, pid);
  return victoryPoints(s, pid) >= need && p.house >= c.viruses && mutTotal(p) - p.mutationPending >= c.mutation;
}

/** Remove `n` mutation points from the bubbles, largest bubble first. Returns what was taken. */
function payMutation(p: Player, n: number): MutationAlloc {
  const taken = emptyAlloc();
  for (let i = 0; i < n; i++) {
    const b = [...BUBBLES].sort((x, y) => p.mutation[y] - p.mutation[x])[0];
    if (p.mutation[b] <= 0) fail('Not enough mutation points');
    p.mutation[b]--;
    taken[b]++;
  }
  return taken;
}

function drawCard(s: GameState): Card | null {
  if (s.deck.length === 0) {
    // at most one reshuffle per director turn: if only treatments are left, the turn would never end
    if (s.discard.length === 0 || s.reshuffled) return null;
    s.reshuffled = true;
    s.deck = s.discard;
    s.discard = [];
    shuffle(s, s.deck);
    log(s, 'The discard pile is shuffled into a new deck.');
  }
  return s.deck.pop() ?? null;
}

// ---------------------------------------------------------------- setup
export interface NewGameOptions {
  players: { name: string; color: string; isBot: boolean }[];
  seed?: number;
  targetVP?: number;
  variante?: Variante;
}

// ---------------------------------------------------------------- variants
export const varianteOf = (s: GameState): Variante => s.settings.variante ?? 'original';
export const hatKarten = (s: GameState) => varianteOf(s) !== 'minimal';
export const hatTransmission = (s: GameState) => varianteOf(s) !== 'basis2011';
export const hatDendriten = (s: GameState) => varianteOf(s) !== 'basis2011';

export function newGame(o: NewGameOptions): GameState {
  if (o.players.length < 2 || o.players.length > 4) fail('2–4 players');
  const s: GameState = {
    version: 1,
    settings: { targetVP: o.targetVP ?? 8, tokensPerPlayer: 35, variante: o.variante ?? 'original' },
    players: o.players.map((p, i) => ({
      id: i, name: p.name, color: p.color, isBot: p.isBot,
      house: 7, dcBlood: 0, dcLymph: 0, infected: 1, productive: 1, latent: 1, transmitted: 0,
      mutation: emptyAlloc(), mutationPending: 2, transitionNumber: 0, hand: [], superViruses: [],
    })),
    deck: [], discard: [], active: [], director: 0, round: 1,
    step: { t: 'gameOver', winner: -1 },
    stack: [], resume: null, drawAgain: false,
    rng: (o.seed ?? Math.floor(Math.random() * 2 ** 31)) | 0,
    nextId: 1, log: [], lastPhase: null,
  };
  if (hatKarten(s)) {
    for (const k of ALL_KINDS) for (let i = 0; i < CARD_DEFS[k].count; i++) s.deck.push({ id: s.nextId++, kind: k });
    shuffle(s, s.deck);
  }
  log(s, `A new infection begins. ${s.players.length} virus strains compete in one host.`, { kind: 'phase' });
  const order = seatOrder(s, 0).reverse();
  s.step = { t: 'chooseTransitionNumber', order, idx: 0 };
  return s;
}

// ---------------------------------------------------------------- whose turn
/** Players the game is waiting on (required decisions). */
export function waitingOn(s: GameState): PlayerId[] {
  const st = s.step;
  switch (st.t) {
    case 'chooseTransitionNumber':
    case 'placeMutation':
    case 'reaction':
    case 'directorBonusOffer':
    case 'phaseTurn':
      return [st.order[st.idx]];
    case 'cardWindow':
      return [s.director];
    case 'transmission':
      if (st.stage === 'secretBids')
        return s.players.map((p) => p.id).filter((id) => id !== s.director && st.bids[id] === undefined);
      return [s.director];
    case 'gameOver':
      return [];
  }
}

// ---------------------------------------------------------------- main reducer
export function applyAction(prev: GameState, pid: PlayerId, a: Action): GameState {
  if (prev.step.t === 'gameOver') fail('The game is over');
  const s: GameState = kopie(prev);
  dispatch(s, pid, a);
  checkWin(s);
  return s;
}

export function canApply(s: GameState, pid: PlayerId, a: Action): boolean {
  try { applyAction(s, pid, a); return true; } catch (e) { if (e instanceof RuleError) return false; throw e; }
}

/** Does the player hold any card that could be played right now (with some choice of targets)? */
export function hasPlayableCard(s: GameState, pid: PlayerId): boolean {
  if (s.step.t !== 'cardWindow') return false;
  const ids = s.players.map((p) => p.id);
  for (const c of s.players[pid].hand) {
    const options: CardArgs[] = [{}];
    for (const t of ids) {
      options.push({ targetPlayer: t });
      for (const size of [1, 3, 6, 10]) options.push({ targetPlayer: t, attackSize: size });
      for (const v of s.players[t].superViruses) options.push({ targetPlayer: t, superId: v.id });
      if (t !== pid) options.push({ takeover: { [t]: 4 } });
    }
    for (const r of ['infected', 'house', 'latent'] as ResistanceType[]) options.push({ resistanceType: r });
    for (const ac of s.active) options.push({ activeCardId: ac.card.id });
    if (options.some((args) => canApply(s, pid, { type: 'playCard', cardId: c.id, args }))) return true;
  }
  return false;
}

function checkWin(s: GameState) {
  if (s.step.t === 'gameOver') return;
  for (const pid of seatOrder(s, s.director)) {
    if (victoryPoints(s, pid) >= s.settings.targetVP) {
      s.step = { t: 'gameOver', winner: pid };
      log(s, `${nm(s, pid)} reaches ${s.settings.targetVP} victory points and wins!`, { player: pid, kind: 'win', sym: [{ i: 'win' }, `${s.settings.targetVP} VP`] });
      return;
    }
  }
}

function dispatch(s: GameState, pid: PlayerId, a: Action) {
  const st = s.step;
  const me = s.players[pid];
  if (!me) fail('Unknown player');

  switch (st.t) {
    case 'chooseTransitionNumber': {
      if (a.type !== 'chooseTransitionNumber' || st.order[st.idx] !== pid) fail('Not your decision');
      if (a.type !== 'chooseTransitionNumber') return;
      if (!Number.isInteger(a.n) || a.n < 1 || a.n > 20) fail('Transition number must be 1–20');
      me.transitionNumber = a.n;
      log(s, `${me.name} chooses transition number ${a.n}.`, { player: pid, sym: [{ i: 'infected' }, `T ${a.n}`] });
      st.idx++;
      if (st.idx >= st.order.length) s.step = { t: 'placeMutation', order: seatOrder(s, 0), idx: 0, reason: 'setup' };
      return;
    }

    case 'placeMutation': {
      if (a.type !== 'placeMutation' || st.order[st.idx] !== pid) fail('Not your decision');
      if (a.type !== 'placeMutation') return;
      const total = mutTotal(me);
      const sum = BUBBLES.reduce((x, b) => x + (a.alloc[b] ?? 0), 0);
      if (BUBBLES.some((b) => !Number.isInteger(a.alloc[b]) || a.alloc[b] < 0)) fail('Invalid allocation');
      if (sum !== total) fail(`Place exactly ${total} mutation points`);
      me.mutation = { ...a.alloc };
      me.mutationPending = 0;
      log(s, `${me.name} places mutation points: ${BUBBLES.filter((b) => a.alloc[b]).map((b) => `${a.alloc[b]}× ${b}`).join(', ') || 'none'}.`,
        { player: pid, sym: [{ i: 'mutation' }, BUBBLES.filter((b) => a.alloc[b]).map((b) => `${PHASE_LABEL[b]} ${a.alloc[b]}`).join(' · ') || '–'] });
      st.idx++;
      if (st.idx >= st.order.length) {
        if (st.reason === 'setup') startDirectorTurn(s, 0, true);
        else endPhase(s);
      }
      return;
    }

    case 'cardWindow': {
      if (a.type === 'playCard') return playCard(s, pid, a.cardId, a.args);
      if (a.type === 'pass') {
        if (pid === s.director) fail('The director chooses a phase instead');
        if (!st.humanReady.includes(pid)) st.humanReady.push(pid);
        return;
      }
      if (a.type === 'choosePhase') {
        if (pid !== s.director) fail('Only the director chooses the phase');
        return choosePhase(s, a.phase);
      }
      return fail('Not possible now');
    }

    case 'reaction': {
      if (a.type !== 'react' || st.order[st.idx] !== pid) fail('Not your decision');
      if (a.type !== 'react') return;
      if (a.cardId === null) { st.idx++; return advanceReaction(s); }
      const card = me.hand.find((c) => c.id === a.cardId && c.kind === 'protection');
      if (!card) fail('You need a Protection card');
      me.hand = me.hand.filter((c) => c !== card);
      const target = s.stack.at(-1)!;
      log(s, `${me.name} plays Protection against ${CARD_DEFS[target.card.kind].title}!`, { player: pid, kind: 'card' });
      s.stack.push({ card: card!, player: pid, args: {} });
      startReaction(s);
      return;
    }

    case 'directorBonusOffer': {
      if (a.type !== 'useDirectorBonus' || st.order[st.idx] !== pid) fail('Not your decision');
      if (a.type !== 'useDirectorBonus') return;
      if (a.use) {
        const card = s.active.find((c) => c.card.kind === 'directorBonus' && c.owner === pid && (c.bonusTokens ?? 0) > 0);
        if (!card) fail('No Director\'s Bonus token');
        card!.bonusTokens!--;
        st.users.push(pid);
        log(s, `${me.name} spends a Director's Bonus token.`, { player: pid, kind: 'card' });
        if (card!.bonusTokens === 0) { s.active = s.active.filter((c) => c !== card); s.discard.push(card!.card); }
      }
      st.idx++;
      if (st.idx >= st.order.length) startPhase(s, st.phase, st.users);
      return;
    }

    case 'phaseTurn': {
      if (st.order[st.idx] !== pid) fail('Not your turn');
      return phaseAction(s, me, a);
    }

    case 'transmission':
      return transmissionAction(s, me, a);
  }
}

// ---------------------------------------------------------------- director turn & cards
/**
 * Without cards (Minimal) a game can freeze: if nobody has viruses or infected/productive cells left,
 * nobody can ever act again. Then the game ends and the most victory points win
 * (tie: more latent cells, then seat order from the director). With cards a rescue card always comes.
 */
function stillstand(s: GameState): boolean {
  if (hatKarten(s)) return false;
  const lebendig = s.players.some((p) => p.house + p.dcBlood + p.dcLymph + p.infected + p.productive > 0);
  if (lebendig) return false;
  const sieger = seatOrder(s, s.director).reduce((best, pid) => {
    const [a, b] = [victoryPoints(s, pid), victoryPoints(s, best)];
    return a > b || (a === b && s.players[pid].latent > s.players[best].latent) ? pid : best;
  });
  log(s, 'Standstill: no strain can spread any more. The most victory points win.', { kind: 'phase' });
  log(s, `${nm(s, sieger)} wins with ${victoryPoints(s, sieger)} victory points.`, { player: sieger, kind: 'win' });
  s.step = { t: 'gameOver', winner: sieger };
  return true;
}

function startDirectorTurn(s: GameState, director: PlayerId, first = false) {
  s.director = director;
  s.reshuffled = false;
  if (!first && director === 0) s.round++;
  // expire effects that last "until X is director again"
  for (const ac of [...s.active]) {
    if ((ac.card.kind === 'prep' || ac.card.kind === 'removeSuper') && ac.owner === director) {
      s.active = s.active.filter((x) => x !== ac);
      s.discard.push(ac.card);
      if (ac.superRef) {
        const sv = s.players[ac.superRef.player].superViruses.find((v) => v.id === ac.superRef!.superId);
        if (sv) sv.removedUntilDirector = null;
        log(s, `${nm(s, ac.superRef.player)}'s super virus returns to play.`, { player: ac.superRef.player });
      } else log(s, 'Pre-Exposure Prophylaxis wears off — transmission is possible again.');
    }
  }
  if (stillstand(s)) return;
  log(s, `${nm(s, director)} is the director.`, { player: director, kind: 'phase', sym: [{ i: 'director' }] });
  directorDraw(s);
}

function directorDraw(s: GameState) {
  const card = drawCard(s);
  const d = s.director;
  if (!card) { s.step = { t: 'cardWindow', humanReady: [] }; return; }
  if (CARD_DEFS[card.kind].treatment) {
    log(s, `${nm(s, d)} draws a treatment: ${CARD_DEFS[card.kind].title}!`, { player: d, kind: 'bad', sym: [{ i: 'treatment' }, CARD_DEFS[card.kind].title] });
    s.drawAgain = true;
    s.resume = { t: 'cardWindow', humanReady: [] };
    s.stack = [{ card, player: d, args: {} }];
    startReaction(s);
    return;
  }
  s.players[d].hand.push(card);
  log(s, `${nm(s, d)} draws a personal card.`, { player: d, sym: [{ i: 'card', n: '+1' }] });
  s.step = { t: 'cardWindow', humanReady: [] };
}

/** Validate that a personal card can be played with these args. Throws if not. */
function validateCard(s: GameState, pid: PlayerId, card: Card, args: CardArgs) {
  const me = s.players[pid];
  const other = (t: PlayerId | undefined) => {
    if (t === undefined || !s.players[t]) fail('Choose a player');
    return s.players[t!];
  };
  switch (card.kind) {
    case 'rebound': if (supply(s, me) === 0) fail('Your bag is empty'); break;
    case 'latency': if (me.infected === 0) fail('You have no Infected T-cell'); break;
    case 'infection': if (supply(s, me) === 0) fail('Your bag is empty'); break;
    case 'posAttack': case 'posProduction': case 'directorBonus': break;
    case 'negAttack': case 'negProduction': {
      const t = other(args.targetPlayer);
      if (t.id === pid) fail('Choose another player');
      break;
    }
    case 'activation': {
      const t = other(args.targetPlayer);
      if (t.latent === 0) fail('That player has no Latent T-cell');
      if (t.id !== pid && isResistant(s, t.id, 'latent')) fail('Their latent cells are resistant');
      break;
    }
    case 'removeSuper': {
      const t = other(args.targetPlayer);
      const sv = t.superViruses.find((v) => v.id === args.superId);
      if (!sv || sv.removedUntilDirector !== null) fail('Choose a super virus in play');
      break;
    }
    case 'superinfection': {
      const t = other(args.targetPlayer);
      if (t.id === pid) fail('Choose another player');
      if (t.infected === 0) fail('That player has no Infected T-cell');
      if (isResistant(s, t.id, 'infected')) fail('Their infected cells are resistant');
      if (![1, 3, 6, 10].includes(args.attackSize ?? 0)) fail('Attack with 1, 3, 6 or 10 viruses');
      if (me.house < args.attackSize!) fail('Not enough viruses in your house');
      break;
    }
    case 'takeover': {
      const tk = args.takeover ?? {};
      let sum = 0;
      for (const [k, v] of Object.entries(tk)) {
        if (Number(k) === pid || !s.players[Number(k)]) fail('Invalid player');
        if (!Number.isInteger(v) || v < 0) fail('Invalid amount');
        sum += v;
      }
      if (sum !== 4) fail('Name exactly 4 viruses in total');
      break;
    }
    case 'resistance': {
      const type = args.resistanceType;
      if (!type || !RESISTANCE_COST[type]) fail('Choose a resistance type');
      const c = RESISTANCE_COST[type!];
      if (me.house < c.viruses) fail(`Needs ${c.viruses} viruses in your house`);
      if (mutTotal(me) - me.mutationPending < c.mutation) fail(`Needs ${c.mutation} mutation points`);
      if (isResistant(s, pid, type!)) fail('You already have this resistance');
      break;
    }
    case 'protection': {
      const ac = s.active.find((x) => x.card.id === args.activeCardId);
      if (!ac) fail('Choose an active card to nullify');
      break;
    }
    default: fail('This card cannot be played');
  }
}

function playCard(s: GameState, pid: PlayerId, cardId: number, args: CardArgs) {
  const me = s.players[pid];
  const card = me.hand.find((c) => c.id === cardId);
  if (!card) fail('Card not in your hand');
  validateCard(s, pid, card!, args);
  me.hand = me.hand.filter((c) => c !== card);
  const entry: StackEntry = { card: card!, player: pid, args };
  if (card!.kind === 'resistance') {
    const c = RESISTANCE_COST[args.resistanceType!];
    me.house -= c.viruses;
    entry.paid = { viruses: c.viruses, mutation: payMutation(me, c.mutation) };
  }
  log(s, `${me.name} plays ${CARD_DEFS[card!.kind].title}${describeArgs(s, card!.kind, args)}.`,
    { player: pid, kind: 'card', sym: [{ i: 'card' }, `${CARD_DEFS[card!.kind].title}${describeArgs(s, card!.kind, args)}`] });
  s.resume = s.step;
  s.stack = [entry];
  startReaction(s);
}

function describeArgs(s: GameState, kind: CardKind, a: CardArgs): string {
  switch (kind) {
    case 'negAttack': case 'negProduction': case 'activation': case 'removeSuper':
      return a.targetPlayer !== undefined ? ` on ${nm(s, a.targetPlayer)}` : '';
    case 'superinfection': return ` against ${nm(s, a.targetPlayer!)} with ${a.attackSize} viruses`;
    case 'takeover':
      return ': ' + Object.entries(a.takeover ?? {}).filter(([, v]) => v > 0).map(([k, v]) => `${v} from ${nm(s, Number(k))}`).join(', ');
    case 'resistance': return ` (${a.resistanceType === 'house' ? 'viruses in house' : a.resistanceType + ' T-cells'})`;
    case 'protection': {
      const ac = s.active.find((x) => x.card.id === a.activeCardId);
      return ac ? ` against the active ${CARD_DEFS[ac.card.kind].title}` : '';
    }
    default: return '';
  }
}

function startReaction(s: GameState) {
  const top = s.stack.at(-1)!;
  // Treatments hit everyone, so everyone (director first) may protect; otherwise all but the player.
  const order = CARD_DEFS[top.card.kind].treatment ? seatOrder(s, top.player) : seatOrder(s, top.player).slice(1);
  s.step = { t: 'reaction', order, idx: 0 };
  advanceReaction(s);
}

function advanceReaction(s: GameState) {
  const st = s.step;
  if (st.t !== 'reaction') return;
  while (st.idx < st.order.length && !s.players[st.order[st.idx]].hand.some((c) => c.kind === 'protection')) st.idx++;
  if (st.idx < st.order.length) return; // waiting for this player's answer
  resolveStack(s);
}

function resolveStack(s: GameState) {
  // The top card was not challenged → it takes effect.
  while (s.stack.length) {
    const top = s.stack.pop()!;
    if (top.card.kind === 'protection' && top.args.activeCardId === undefined) {
      const target = s.stack.pop();
      s.discard.push(top.card);
      if (target) {
        log(s, `${CARD_DEFS[target.card.kind].title} is nullified.`, { kind: 'card' });
        refund(s, target);
        s.discard.push(target.card);
      }
      continue; // the card below lost its challenger → it resolves
    }
    resolveCard(s, top);
  }
  const resume = s.resume;
  s.resume = null;
  if (s.drawAgain) { s.drawAgain = false; directorDraw(s); return; }
  if (resume && resume.t === 'cardWindow') s.step = { t: 'cardWindow', humanReady: [] };
  else if (resume) s.step = resume;
  else s.step = { t: 'cardWindow', humanReady: [] };
}

function refund(s: GameState, e: StackEntry) {
  if (!e.paid) return;
  const p = s.players[e.player];
  p.house += e.paid.viruses;
  for (const b of BUBBLES) p.mutation[b] += e.paid.mutation[b];
}

function addActive(s: GameState, ac: ActiveCard) { s.active.push(ac); }

function resolveCard(s: GameState, e: StackEntry) {
  const { card, player: pid, args } = e;
  const me = s.players[pid];
  const def = CARD_DEFS[card.kind];
  const discard = () => s.discard.push(card);
  switch (card.kind) {
    // ---------------- treatments
    case 'antibody':
      for (const p of s.players) {
        if (!isResistant(s, p.id, 'house')) p.house = 0;
        p.dcBlood = 0;
        p.dcLymph = 0;
      }
      log(s, 'Antibodies remove all free virus particles!', { kind: 'bad' });
      discard();
      break;
    case 'rti':
      addActive(s, { card, owner: pid, holder: pid });
      log(s, 'The attack field is blocked by a Reverse-Transcriptase Inhibitor (−5 in the next attack phase).', { kind: 'bad' });
      break;
    case 'protease':
      addActive(s, { card, owner: pid, holder: pid });
      log(s, 'The production field is blocked by a Protease Inhibitor (−10 in the next production phase).', { kind: 'bad' });
      break;
    case 'prep':
      addActive(s, { card, owner: pid, holder: pid });
      log(s, `Transmission is blocked until ${me.name} is director again.`, { kind: 'bad' });
      break;
    case 'auranofin':
      for (const p of s.players) {
        if (p.latent === 0) continue;
        if (isResistant(s, p.id, 'latent')) { log(s, `${p.name}'s latent cells are resistant.`, { player: p.id }); continue; }
        const r = d20(s);
        if (r <= 4) { p.latent--; log(s, `${p.name} rolls ${r}: a Latent T-cell dies.`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'die', n: r }, { i: 'latent', n: '−1' }] }); }
        else if (r <= 16) { p.latent--; p.productive++; log(s, `${p.name} rolls ${r}: a Latent T-cell becomes productive.`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'die', n: r }, { i: 'latent' }, '→', { i: 'productive' }] }); }
        else log(s, `${p.name} rolls ${r}: the Latent T-cell stays.`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'die', n: r }, { i: 'latent' }, { i: 'ok' }] });
      }
      discard();
      break;
    case 'ctl':
      for (const p of s.players) {
        if (p.productive === 0) continue;
        const r = d20(s);
        if (r <= 13) { p.productive--; log(s, `${p.name} rolls ${r}: a Productive T-cell is killed.`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'die', n: r }, { i: 'productive', n: '−1' }] }); }
        else log(s, `${p.name} rolls ${r}: the Productive T-cell survives.`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'die', n: r }, { i: 'productive' }, { i: 'ok' }] });
      }
      discard();
      break;
    case 'pep':
      for (const p of s.players) {
        if (p.transmitted === 0) continue;
        const r = d20(s);
        if (r <= 8) { p.transmitted--; log(s, `${p.name} rolls ${r}: a Transmitted Virus is removed.`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'die', n: r }, { i: 'transmitted', n: '−1' }] }); }
        else log(s, `${p.name} rolls ${r}: the Transmitted Virus stays.`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'die', n: r }, { i: 'transmitted' }, { i: 'ok' }] });
      }
      discard();
      break;

    // ---------------- personal
    case 'rebound': {
      const n = Math.min(5, supply(s, me));
      me.house += n;
      log(s, `${me.name} adds ${n} viruses to the house.`, { player: pid });
      discard();
      break;
    }
    case 'latency':
      if (me.infected > 0) { me.infected--; me.latent++; log(s, `${me.name}'s Infected T-cell becomes latent.`, { player: pid }); }
      discard();
      break;
    case 'infection':
      if (supply(s, me) > 0) { me.infected++; log(s, `${me.name} gains an Infected T-cell.`, { player: pid }); }
      discard();
      break;
    case 'posAttack': case 'posProduction':
      addActive(s, { card, owner: pid, holder: pid });
      break;
    case 'negAttack': case 'negProduction':
      addActive(s, { card, owner: pid, holder: args.targetPlayer! });
      break;
    case 'activation': {
      const t = s.players[args.targetPlayer!];
      if (t.latent > 0 && !(t.id !== pid && isResistant(s, t.id, 'latent'))) {
        t.latent--; t.productive++;
        log(s, `One of ${t.name}'s Latent T-cells activates and becomes productive.`, { player: t.id });
      }
      discard();
      break;
    }
    case 'removeSuper': {
      const t = s.players[args.targetPlayer!];
      const sv = t.superViruses.find((v) => v.id === args.superId);
      if (sv && sv.removedUntilDirector === null) {
        sv.removedUntilDirector = pid;
        addActive(s, { card, owner: pid, holder: t.id, superRef: { player: t.id, superId: sv.id } });
        log(s, `${t.name}'s super virus is removed from play until ${me.name} is director again.`, { player: t.id });
      } else discard();
      break;
    }
    case 'protection': {
      // against an active permanent card
      const ac = s.active.find((x) => x.card.id === args.activeCardId);
      s.discard.push(card);
      if (ac) removeActive(s, ac, 'nullified');
      break;
    }
    case 'superinfection': {
      const t = s.players[args.targetPlayer!];
      const size = args.attackSize!;
      if (t.infected === 0 || me.house < size || isResistant(s, t.id, 'infected')) { log(s, 'The superinfection fizzles.'); discard(); break; }
      const r = d20(s);
      const total = r + superinfectionModifier(s, pid);
      me.house -= size;
      if (total >= ATTACK_NEED[size]) {
        t.infected--; me.infected++;
        log(s, `${me.name} rolls ${r} (=${total}): superinfection succeeds! ${t.name}'s cell becomes ${me.name}'s.`, { player: pid, dice: [r], kind: 'dice' });
      } else log(s, `${me.name} rolls ${r} (=${total}, needs ${ATTACK_NEED[size]}): superinfection fails.`, { player: pid, dice: [r], kind: 'dice' });
      discard();
      break;
    }
    case 'takeover': {
      let total = 0;
      for (const [k, v] of Object.entries(args.takeover ?? {})) {
        const t = s.players[Number(k)];
        if (v <= 0) continue;
        if (isResistant(s, t.id, 'house')) { log(s, `${t.name}'s house is resistant.`, { player: t.id }); continue; }
        const take = Math.min(v, t.house);
        t.house -= take;
        total += take;
        if (take < v) log(s, `${t.name} only had ${take} of ${v}.`, { player: t.id });
      }
      const gain = Math.min(total, supply(s, me));
      me.house += gain;
      log(s, `${me.name} takes over ${gain} viruses.`, { player: pid });
      discard();
      break;
    }
    case 'resistance':
      addActive(s, { card, owner: pid, holder: pid, resistance: { type: args.resistanceType!, viruses: e.paid!.viruses, paid: e.paid!.mutation } });
      log(s, `${me.name} becomes resistant (+1 victory point).`, { player: pid });
      break;
    case 'directorBonus': {
      const n = Math.min(3, supply(s, me));
      addActive(s, { card, owner: pid, holder: pid, bonusTokens: n });
      break;
    }
    default:
      log(s, `${def.title} has no effect.`);
      discard();
  }
}

function removeActive(s: GameState, ac: ActiveCard, why: 'nullified' | 'used') {
  s.active = s.active.filter((x) => x !== ac);
  s.discard.push(ac.card);
  if (ac.superRef) {
    const sv = s.players[ac.superRef.player].superViruses.find((v) => v.id === ac.superRef!.superId);
    if (sv) sv.removedUntilDirector = null;
  }
  if (ac.resistance) {
    const p = s.players[ac.owner];
    p.house += ac.resistance.viruses;
    for (const b of BUBBLES) p.mutation[b] += ac.resistance.paid[b];
  }
  if (why === 'nullified') log(s, `${CARD_DEFS[ac.card.kind].title} is nullified.`, { kind: 'card' });
}

// ---------------------------------------------------------------- phases
export function phaseBlocked(s: GameState, phase: PhaseName): boolean {
  return phase === 'transmission' && (!hatTransmission(s) || hasActive(s, 'prep'));
}

function choosePhase(s: GameState, phase: PhaseName) {
  if (!PHASE_LABEL[phase]) fail('Unknown phase');
  if (phase === 'transmission' && !hatTransmission(s)) fail('There is no transmission in this variant');
  if (phaseBlocked(s, phase)) fail('Transmission is blocked by Pre-Exposure Prophylaxis');
  s.lastPhase = phase;
  log(s, `${nm(s, s.director)} chooses the ${PHASE_LABEL[phase]} phase.`, { player: s.director, kind: 'phase', sym: [{ i: 'director' }, '→', PHASE_LABEL[phase]] });
  if (phase !== 'transmission') {
    const order = seatOrder(s, s.director).filter((id) =>
      id !== s.director && s.active.some((c) => c.card.kind === 'directorBonus' && c.owner === id && (c.bonusTokens ?? 0) > 0));
    if (order.length) { s.step = { t: 'directorBonusOffer', phase, order, idx: 0, users: [] }; return; }
  }
  startPhase(s, phase, []);
}

function startPhase(s: GameState, phase: PhaseName, bonusUsers: PlayerId[]) {
  if (phase === 'transmission') {
    s.step = { t: 'transmission', stage: 'secretBids', bids: {}, auction: 1 };
    return;
  }
  s.step = {
    t: 'phaseTurn', phase, order: seatOrder(s, s.director), idx: -1, actionsLeft: 0, actionsUsed: 0,
    bonusUsers, didMain: false, gainedMutation: [], pendingRoll: null,
  };
  nextPlayerInPhase(s);
}

function superAt(p: Player, loc: 'front' | 'infected' | 'productive') {
  return liveSupers(p).filter((v) => v.location === loc);
}

function actionsFor(s: GameState, p: Player, phase: PhaseName): number {
  if (phase === 'attack') return 1 + superAt(p, 'front').length;
  if (phase === 'transition') return 1 + superAt(p, 'infected').length;
  if (phase === 'production') return 1 + superAt(p, 'productive').length;
  void s;
  return 1;
}

/** Can the current player do anything at all in this phase? */
function hasAnyMove(s: GameState, p: Player): boolean {
  const st = s.step;
  if (st.t !== 'phaseTurn') return false;
  const rti = hasActive(s, 'rti');
  switch (st.phase) {
    case 'attack':
      return p.house >= 1 || p.dcLymph >= 2 || (!rti && p.dcBlood > 0) || superAt(p, 'front').length > 0;
    case 'transition':
      return p.infected > 0 || superAt(p, 'infected').length > 0 || st.pendingRoll !== null;
    case 'production':
      return p.productive > 0 || superAt(p, 'productive').length > 0;
    case 'superVirus':
      return canBuildSuper(s, p.id);
  }
}

function nextPlayerInPhase(s: GameState) {
  const st = s.step;
  if (st.t !== 'phaseTurn') return;
  while (true) {
    st.idx++;
    if (st.idx >= st.order.length) return finishPhase(s);
    const p = s.players[st.order[st.idx]];
    st.actionsLeft = actionsFor(s, p, st.phase);
    st.actionsUsed = 0;
    st.didMain = false;
    st.pendingRoll = null;
    if (hasAnyMove(s, p)) return;
    log(s, `${p.name} cannot act in this phase.`, { player: p.id });
  }
}

function consumeAction(s: GameState, free = false) {
  const st = s.step;
  if (st.t !== 'phaseTurn') return;
  if (!free) { st.actionsLeft--; st.actionsUsed++; }
  const p = s.players[st.order[st.idx]];
  if (st.actionsLeft <= 0 || !hasAnyMove(s, p)) nextPlayerInPhase(s);
}

function phaseAction(s: GameState, p: Player, a: Action) {
  const st = s.step;
  if (st.t !== 'phaseTurn') return;
  const dir = directorish(s, p.id);
  const rti = hasActive(s, 'rti');
  const protease = hasActive(s, 'protease');

  if (a.type === 'endTurn') {
    if (st.phase === 'attack' && rti && !st.didMain && (p.house >= 1 || p.dcLymph >= 2))
      fail('Reverse-Transcriptase Inhibitor: you must attack at least once');
    if (st.phase === 'production' && protease && !st.didMain && p.productive > 0)
      fail('Protease Inhibitor: you must produce at least once');
    if (st.pendingRoll) fail('Decide where your T-cell goes first');
    if (st.phase === 'superVirus') log(s, `${p.name} does not build a super virus.`, { player: p.id });
    return nextPlayerInPhase(s);
  }

  switch (st.phase) {
    case 'attack': {
      if (a.type === 'attackDirect') {
        if (!ATTACK_NEED[a.size]) fail('Attack with 1, 3, 6 or 10');
        if (p.house < a.size) fail('Not enough viruses in your house');
        const r = d20(s);
        const total = r + attackModifier(s, p.id, { director: dir });
        p.house -= a.size;
        st.didMain = true;
        if (total >= ATTACK_NEED[a.size]) {
          p.infected++; // one of the attacking viruses becomes the infected T-cell
          log(s, `${p.name} attacks with ${a.size}: rolls ${r} (=${total}) — a T-cell is infected!`,
            { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'virus', n: a.size }, { i: 'die', n: r }, `${total} ≥ ${ATTACK_NEED[a.size]}`, '→', { i: 'infected', n: '+1' }] });
        } else log(s, `${p.name} attacks with ${a.size}: rolls ${r} (=${total}, needs ${ATTACK_NEED[a.size]}) — fails.`,
          { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'virus', n: a.size }, { i: 'die', n: r }, `${total} < ${ATTACK_NEED[a.size]}`, { i: 'fail' }] });
        return consumeAction(s);
      }
      if (a.type === 'attackLymph') {
        if (p.dcLymph < 2) fail('Need at least 2 viruses in the lymph node');
        const free = st.actionsUsed === 0;
        const mod = attackModifier(s, p.id, { director: false });
        const dice: number[] = [];
        let hits = 0;
        while (p.dcLymph >= 2) {
          const r = d20(s);
          dice.push(r);
          p.dcLymph -= 2;
          if (r + mod >= LYMPH_NEED) { p.infected++; hits++; }
        }
        st.didMain = true;
        log(s, `${p.name} attacks from the lymph node: rolls ${dice.join(', ')} (${mod >= 0 ? '+' : ''}${mod}) — ${hits} T-cell${hits === 1 ? '' : 's'} infected.`,
          { player: p.id, dice, kind: 'dice', sym: [{ i: 'lymph' }, ...dice.map((d) => ({ i: 'die' as const, n: d })), '→', hits ? { i: 'infected', n: `+${hits}` } : { i: 'fail' }] });
        return consumeAction(s, free);
      }
      if (a.type === 'loadDC') {
        if (!hatDendriten(s)) fail('There are no dendritic cells in this variant');
        if (rti) fail('Blocked by the Reverse-Transcriptase Inhibitor');
        if (![4, 8, 12].includes(a.amount) || (a.amount === 12 && !dir)) fail('Load 4 or 8 (director: 12)');
        if (p.house < a.amount) fail('Not enough viruses in your house');
        p.house -= a.amount; p.dcBlood += a.amount;
        log(s, `${p.name} loads ${a.amount} viruses onto a dendritic cell.`, { player: p.id, sym: [{ i: 'virus', n: a.amount }, '→', { i: 'dc' }] });
        return consumeAction(s);
      }
      if (a.type === 'moveDC') {
        if (rti) fail('Blocked by the Reverse-Transcriptase Inhibitor');
        if (p.dcBlood === 0) fail('No viruses on dendritic cells in the blood');
        const half = Math.floor(p.dcBlood / 2);
        const toLymph = Math.min(p.dcBlood, half + (dir ? 2 : 0));
        p.dcLymph += toLymph; p.house += p.dcBlood - toLymph; p.dcBlood = 0;
        log(s, `${p.name}'s dendritic cell reaches the lymph node with ${toLymph} viruses.`, { player: p.id, sym: [{ i: 'dc' }, '→', { i: 'lymph' }, { i: 'virus', n: toLymph }] });
        return consumeAction(s);
      }
      if (a.type === 'moveSuper') {
        const sv = superAt(p, 'front')[0];
        if (!sv) fail('No super virus in front of you');
        sv.location = 'infected';
        log(s, `${p.name} moves a super virus to the Infected T-cells.`, { player: p.id, sym: [{ i: 'super' }, '→', { i: 'infected' }] });
        return consumeAction(s);
      }
      return fail('Not possible in the attack phase');
    }

    case 'transition': {
      const apply = (to: 'productive' | 'latent') => {
        p.infected--;
        p[to]++;
        st.pendingRoll = null;
        log(s, `${p.name}'s Infected T-cell becomes ${to}.`, { player: p.id, sym: [{ i: 'infected' }, '→', { i: to, n: '+1' }] });
        consumeAction(s);
      };
      const outcome = (r: number): ('productive' | 'latent')[] => {
        const mp = p.mutation.transition;
        if (r < p.transitionNumber - mp) return ['productive'];
        if (r > p.transitionNumber + mp) return ['latent'];
        return ['productive', 'latent'];
      };
      if (a.type === 'transitionRoll') {
        if (st.pendingRoll) fail('Decide first');
        if (p.infected === 0) fail('No Infected T-cell');
        const r = d20(s);
        const opts = outcome(r);
        log(s, `${p.name} rolls ${r} for transition (number ${p.transitionNumber}).`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'infected' }, { i: 'die', n: r }] });
        if (opts.length === 1 && !dir) return apply(opts[0]);
        st.pendingRoll = { roll: r, rerolled: false, options: opts };
        return;
      }
      if (a.type === 'transitionReroll') {
        if (!st.pendingRoll || !dir || st.pendingRoll.rerolled) fail('No reroll available');
        const r = d20(s);
        const opts = outcome(r);
        log(s, `${p.name} rolls again: ${r}.`, { player: p.id, dice: [r], kind: 'dice', sym: [{ i: 'infected' }, '↻', { i: 'die', n: r }] });
        if (opts.length === 1) return apply(opts[0]);
        st.pendingRoll = { roll: r, rerolled: true, options: opts };
        return;
      }
      if (a.type === 'transitionChoose') {
        if (!st.pendingRoll || !st.pendingRoll.options.includes(a.to)) fail('Not an option');
        return apply(a.to);
      }
      if (a.type === 'moveSuper') {
        if (st.pendingRoll) fail('Decide first');
        const sv = superAt(p, 'infected')[0];
        if (!sv) fail('No super virus in the Infected T-cells');
        sv.location = 'productive';
        log(s, `${p.name} moves a super virus to the Productive T-cells.`, { player: p.id, sym: [{ i: 'super' }, '→', { i: 'productive' }] });
        return consumeAction(s);
      }
      return fail('Not possible in the transition phase');
    }

    case 'production': {
      if (a.type === 'produce') {
        if (p.productive === 0) fail('No Productive T-cell');
        const rolls = dir ? [d20(s), d20(s)] : [d20(s)];
        const r = Math.max(...rolls);
        const total = r + productionModifier(s, p.id);
        p.productive--;
        const n = Math.min(productionYield(total), supply(s, p));
        p.house += n;
        p.mutationPending++;
        st.didMain = true;
        if (!st.gainedMutation.includes(p.id)) st.gainedMutation.push(p.id);
        log(s, `${p.name} produces: rolls ${rolls.join(' & ')} (=${total}) → ${n} new viruses, +1 mutation point. The T-cell dies.`,
          { player: p.id, dice: rolls, kind: 'dice', sym: [{ i: 'productive' }, ...rolls.map((d) => ({ i: 'die' as const, n: d })), `= ${total}`, '→', { i: 'virus', n: `+${n}` }, { i: 'mutation', n: '+1' }] });
        return consumeAction(s);
      }
      if (a.type === 'focusMutation') {
        if (!dir) fail('Only the director may focus on mutation');
        if (protease) fail('Not possible under the Protease Inhibitor');
        if (p.productive === 0) fail('No Productive T-cell');
        p.productive--;
        p.house += Math.min(1, supply(s, p));
        p.mutationPending += 3;
        st.didMain = true;
        if (!st.gainedMutation.includes(p.id)) st.gainedMutation.push(p.id);
        log(s, `${p.name} focuses on mutation: +1 virus, +3 mutation points.`, { player: p.id, sym: [{ i: 'productive' }, '→', { i: 'virus', n: '+1' }, { i: 'mutation', n: '+3' }] });
        return consumeAction(s);
      }
      if (a.type === 'moveSuper') {
        const sv = superAt(p, 'productive')[0];
        if (!sv) fail('No super virus in the Productive T-cells');
        sv.location = 'front';
        log(s, `${p.name} moves a super virus back in front of them.`, { player: p.id });
        return consumeAction(s);
      }
      return fail('Not possible in the production phase');
    }

    case 'superVirus': {
      if (a.type !== 'buildSuper') return fail('Not possible in the super virus phase');
      if (!a.build) { log(s, `${p.name} does not build a super virus.`, { player: p.id }); return nextPlayerInPhase(s); }
      if (!canBuildSuper(s, p.id)) fail('You cannot build a super virus');
      const c = superCost(s, p.id);
      p.house -= c.viruses;
      payMutation(p, c.mutation);
      p.superViruses.push({ id: s.nextId++, location: 'front', removedUntilDirector: null });
      log(s, `${p.name} builds a super virus! (+1 victory point)`, { player: p.id, kind: 'card', sym: [{ i: 'super', n: '+1' }, '= +1 VP'] });
      return nextPlayerInPhase(s);
    }
  }
}

function finishPhase(s: GameState) {
  const st = s.step;
  if (st.t !== 'phaseTurn') return endPhase(s);
  if (st.phase === 'attack') for (const ac of activeOf(s, 'rti')) removeActive(s, ac, 'used');
  if (st.phase === 'production') {
    for (const ac of activeOf(s, 'protease')) removeActive(s, ac, 'used');
    if (st.gainedMutation.length) {
      // relocation order: after the director, director last
      const order = seatOrder(s, (s.director + 1) % s.players.length).filter((id) => st.gainedMutation.includes(id));
      s.step = { t: 'placeMutation', order, idx: 0, reason: 'production' };
      return;
    }
  }
  endPhase(s);
}

function endPhase(s: GameState) {
  startDirectorTurn(s, (s.director + 1) % s.players.length);
}

// ---------------------------------------------------------------- transmission
export function effectiveBid(s: GameState, pid: PlayerId, amount: number): number {
  return amount >= 1 ? amount + s.players[pid].mutation.transmission : 0;
}

function transmissionAction(s: GameState, p: Player, a: Action) {
  const st = s.step;
  if (st.t !== 'transmission') return;
  if (st.stage === 'secretBids') {
    if (a.type !== 'bid' || p.id === s.director || st.bids[p.id] !== undefined) fail('Not your decision');
    if (a.type !== 'bid') return;
    if (!Number.isInteger(a.amount) || a.amount < 0 || a.amount > p.house) fail('Invalid bid');
    st.bids[p.id] = a.amount;
    const others = s.players.filter((q) => q.id !== s.director);
    if (others.every((q) => st.bids[q.id] !== undefined)) {
      log(s, 'Hands open: ' + others.map((q) => `${q.name} ${st.bids[q.id]}${st.bids[q.id] ? ` (=${effectiveBid(s, q.id, st.bids[q.id])})` : ''}`).join(', ') + '.', { kind: 'info' });
      st.stage = 'directorBid';
    }
    return;
  }
  if (st.stage === 'directorBid') {
    if (a.type !== 'bid' || p.id !== s.director) fail('Not your decision');
    if (a.type !== 'bid') return;
    if (!Number.isInteger(a.amount) || a.amount < 0 || a.amount > p.house) fail('Invalid bid');
    st.bids[p.id] = a.amount;
    const eff = s.players.map((q) => ({ id: q.id, amount: st.bids[q.id] ?? 0, eff: effectiveBid(s, q.id, st.bids[q.id] ?? 0) }));
    const max = Math.max(...eff.map((e) => e.eff));
    const winners = max > 0 ? eff.filter((e) => e.eff === max && e.amount >= 1) : [];
    log(s, `${p.name} (director) bids ${a.amount}${a.amount ? ` (=${eff[p.id].eff})` : ''}.`, { player: p.id });
    for (const w of winners) {
      const q = s.players[w.id];
      q.house -= w.amount;
      q.transmitted++;
      log(s, `${q.name} transmits a virus to a new host! (+1 victory point)`, { player: q.id, kind: 'card', sym: [{ i: 'transmitted', n: '+1' }, '= +1 VP'] });
    }
    if (!winners.length) log(s, 'Nobody transmits a virus.');
    if (!winners.some((w) => w.id === s.director) && st.auction === 1 && s.step.t === 'transmission') {
      st.stage = 'secondOffer';
      return;
    }
    return endPhase(s);
  }
  if (st.stage === 'secondOffer') {
    if (a.type !== 'secondAuction' || p.id !== s.director) fail('Not your decision');
    if (a.type !== 'secondAuction') return;
    if (a.yes) {
      log(s, `${p.name} calls a second auction.`, { player: p.id, kind: 'phase' });
      s.step = { t: 'transmission', stage: 'secretBids', bids: {}, auction: 2 };
      return;
    }
    return endPhase(s);
  }
}

// ---------------------------------------------------------------- views (for multiplayer)
/** Redact information a given player must not see. */
export function viewFor(s: GameState, viewer: PlayerId): GameState {
  const v = kopie(s);
  v.rng = 0;
  v.deck = v.deck.map(() => ({ id: 0, kind: 'protection' as CardKind }));
  for (const p of v.players) {
    if (p.id === viewer) continue;
    p.hand = p.hand.map(() => ({ id: 0, kind: 'protection' as CardKind }));
    p.house = -1;
  }
  if (v.step.t === 'transmission' && v.step.stage === 'secretBids')
    for (const k of Object.keys(v.step.bids)) if (Number(k) !== viewer) v.step.bids[Number(k)] = -1;
  return v;
}

export type { BubblePhase };
