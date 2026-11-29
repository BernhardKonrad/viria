// "Solid" rule-based bot. It only looks at the redacted view (no peeking at hidden
// houses or hands). A smarter AI can replace `chooseBotAction` later.
import {
  ATTACK_NEED, attackModifier, canApply, canBuildSuper, effectiveBid, hasActive, LYMPH_NEED,
  mutTotal, phaseBlocked, seatOrder, superinfectionModifier, supply, victoryPoints, viewFor, waitingOn,
} from './engine';
import type { Action, CardArgs, GameState, MutationAlloc, PhaseName, PlayerId } from './types';

type Rng = () => number;

const pSuccess = (need: number, mod: number) => Math.max(0, Math.min(1, (21 - (need - mod)) / 20));

function leader(s: GameState, me: PlayerId, filter: (id: PlayerId) => boolean = () => true): PlayerId | null {
  const others = s.players.map((p) => p.id).filter((id) => id !== me && filter(id));
  if (!others.length) return null;
  return others.sort((a, b) => victoryPoints(s, b) - victoryPoints(s, a))[0];
}

function allocFor(total: number): MutationAlloc {
  const a: MutationAlloc = { attack: 0, transition: 0, production: 0, transmission: 0 };
  const cycle: (keyof MutationAlloc)[] = ['attack', 'production', 'transition', 'attack', 'production', 'transmission'];
  for (let i = 0; i < total; i++) a[cycle[i % cycle.length]]++;
  return a;
}

/** A card the bot wants to play in the card window, or null. */
export function chooseCardPlay(s: GameState, me: PlayerId): Action | null {
  const p = s.players[me];
  const tries: { cardId: number; args: CardArgs }[] = [];
  for (const c of p.hand) {
    switch (c.kind) {
      case 'rebound': case 'infection':
        if (supply(s, p) > 0) tries.push({ cardId: c.id, args: {} });
        break;
      case 'latency':
        if (p.infected > 0) tries.push({ cardId: c.id, args: {} });
        break;
      case 'posAttack': case 'posProduction': case 'directorBonus':
        tries.push({ cardId: c.id, args: {} });
        break;
      case 'negAttack': case 'negProduction': {
        const t = leader(s, me);
        if (t !== null) tries.push({ cardId: c.id, args: { targetPlayer: t } });
        break;
      }
      case 'activation': {
        const t = leader(s, me, (id) => s.players[id].latent > 0);
        if (t !== null) tries.push({ cardId: c.id, args: { targetPlayer: t } });
        break;
      }
      case 'removeSuper': {
        const t = leader(s, me, (id) => s.players[id].superViruses.some((v) => v.removedUntilDirector === null));
        if (t !== null) {
          const sv = s.players[t].superViruses.find((v) => v.removedUntilDirector === null)!;
          tries.push({ cardId: c.id, args: { targetPlayer: t, superId: sv.id } });
        }
        break;
      }
      case 'superinfection': {
        const t = leader(s, me, (id) => s.players[id].infected > 0);
        if (t === null) break;
        const mod = superinfectionModifier(s, me);
        const size = ([10, 6, 3] as const).find((z) => p.house >= z + 2 && pSuccess(ATTACK_NEED[z], mod) >= 0.6);
        if (size) tries.push({ cardId: c.id, args: { targetPlayer: t, attackSize: size } });
        break;
      }
      case 'takeover': {
        const others = s.players.filter((q) => q.id !== me);
        const tk: Record<number, number> = {};
        others.forEach((q, i) => { tk[q.id] = Math.floor(4 / others.length) + (i < 4 % others.length ? 1 : 0); });
        tries.push({ cardId: c.id, args: { takeover: tk } });
        break;
      }
      case 'resistance': {
        for (const type of ['latent', 'house', 'infected'] as const) {
          if (type === 'latent' && p.latent < 2) continue;
          if (type === 'house' && p.house < 12) continue;
          tries.push({ cardId: c.id, args: { resistanceType: type } });
        }
        break;
      }
      case 'protection': {
        const bad = s.active.find((a) =>
          (a.holder === me && (a.card.kind === 'negAttack' || a.card.kind === 'negProduction')) ||
          (a.card.kind === 'removeSuper' && a.superRef?.player === me));
        if (bad) tries.push({ cardId: c.id, args: { activeCardId: bad.card.id } });
        break;
      }
      default:
    }
  }
  for (const t of tries) {
    const a: Action = { type: 'playCard', cardId: t.cardId, args: t.args };
    if (canApply(s, me, a)) return a;
  }
  return null;
}

function shouldProtect(s: GameState, me: PlayerId): boolean {
  const top = s.stack.at(-1);
  if (!top) return false;
  const p = s.players[me];
  const a = top.args;
  switch (top.card.kind) {
    case 'antibody': return p.house + p.dcBlood + p.dcLymph >= 8;
    case 'auranofin': return p.latent > 0;
    case 'pep': return p.transmitted > 0;
    case 'ctl': return p.productive >= 2;
    case 'negAttack': case 'negProduction': case 'activation': case 'superinfection':
      return a.targetPlayer === me && top.player !== me;
    case 'removeSuper': return a.targetPlayer === me;
    case 'takeover': return top.player !== me && (a.takeover?.[me] ?? 0) >= 2;
    case 'protection': {
      const below = s.stack.at(-2);
      return !!below && below.player === me;
    }
    default: return false;
  }
}

function phaseScore(s: GameState, me: PlayerId, phase: PhaseName, rnd: Rng): number {
  const p = s.players[me];
  const noise = rnd() * 1.5;
  switch (phase) {
    case 'attack':
      if (p.house < 1 && p.dcLymph < 2 && p.dcBlood === 0) return -10;
      return Math.min(p.house, 10) * 0.5 + p.dcLymph * 0.6 + p.dcBlood * 0.3 + (p.infected === 0 ? 3 : 0) - (hasActive(s, 'rti') ? 4 : 0) + noise;
    case 'transition':
      if (p.infected === 0) return -10;
      return 3 + p.infected * 2 + noise;
    case 'production':
      if (p.productive === 0) return -10;
      return 2 + p.productive * 2 + (p.house < 4 ? 3 : 0) - (hasActive(s, 'protease') ? 6 : 0) + noise;
    case 'transmission':
      if (phaseBlocked(s, 'transmission') || p.house < 6) return -10;
      return p.house * 0.35 + p.mutation.transmission + noise;
    case 'superVirus': {
      // as director the cost is 3 mutation points
      const vp = victoryPoints(s, me);
      const can = p.superViruses.length < 2 && vp >= (p.superViruses.length === 0 ? 2 : 5) && p.house >= 5 && mutTotal(p) >= 3;
      return can ? 9 + noise : -10;
    }
  }
}

function phaseTurnAction(s: GameState, me: PlayerId): Action {
  const st = s.step;
  if (st.t !== 'phaseTurn') return { type: 'endTurn' };
  const p = s.players[me];
  const dir = me === s.director || st.bonusUsers.includes(me);
  const rti = hasActive(s, 'rti');
  const try_ = (...as: Action[]) => as.find((a) => canApply(s, me, a));
  const frontSuper = p.superViruses.some((v) => v.removedUntilDirector === null && v.location === 'front');
  switch (st.phase) {
    case 'attack': {
      if (p.dcLymph >= 2 && (st.actionsUsed === 0 || pSuccess(LYMPH_NEED, attackModifier(s, me, { director: false })) > 0.4))
        return { type: 'attackLymph' };
      if (!rti && p.dcBlood > 0) return { type: 'moveDC' };
      if (!rti && p.house >= 14) { const a = try_({ type: 'loadDC', amount: dir ? 12 : 8 }); if (a) return a; }
      const mod = attackModifier(s, me, { director: dir });
      let best: { size: 1 | 3 | 6 | 10; v: number } | null = null;
      for (const size of [1, 3, 6, 10] as const) {
        if (p.house < size) continue;
        const v = pSuccess(ATTACK_NEED[size], mod) - size * 0.035;
        if (!best || v > best.v) best = { size, v };
      }
      if (best) return { type: 'attackDirect', size: best.size };
      if (frontSuper) return { type: 'moveSuper' };
      return { type: 'endTurn' };
    }
    case 'transition': {
      const want: 'productive' | 'latent' = p.productive === 0 && p.house < 6 ? 'productive' : 'latent';
      if (st.pendingRoll) {
        if (st.pendingRoll.options.includes(want)) return { type: 'transitionChoose', to: want };
        if (dir && !st.pendingRoll.rerolled) return { type: 'transitionReroll' };
        return { type: 'transitionChoose', to: st.pendingRoll.options[0] };
      }
      if (p.infected > 0) return { type: 'transitionRoll' };
      return try_({ type: 'moveSuper' }) ?? { type: 'endTurn' };
    }
    case 'production': {
      if (p.productive > 0) {
        if (dir && !hasActive(s, 'protease') && p.house >= 15) return { type: 'focusMutation' };
        return { type: 'produce' };
      }
      return try_({ type: 'moveSuper' }) ?? { type: 'endTurn' };
    }
    case 'superVirus':
      return { type: 'buildSuper', build: canBuildSuper(s, me) };
  }
}

/** Decide one action for a bot that the game is waiting on. */
export function chooseBotAction(full: GameState, me: PlayerId, rnd: Rng = Math.random): Action | null {
  const s = viewFor(full, me);
  s.players[me].house = full.players[me].house;
  const st = s.step;
  const p = s.players[me];
  switch (st.t) {
    case 'chooseTransitionNumber':
      return { type: 'chooseTransitionNumber', n: 10 + Math.floor(rnd() * 4) };
    case 'placeMutation':
      return { type: 'placeMutation', alloc: allocFor(mutTotal(p)) };
    case 'reaction': {
      const prot = p.hand.find((c) => c.kind === 'protection');
      return { type: 'react', cardId: prot && shouldProtect(s, me) ? prot.id : null };
    }
    case 'directorBonusOffer':
      return { type: 'useDirectorBonus', use: st.phase !== 'transition' || p.infected > 0 };
    case 'cardWindow': {
      const play = chooseCardPlay(full, me);
      if (play) return play;
      if (me !== s.director) return null;
      const phases: PhaseName[] = ['attack', 'transition', 'production', 'transmission', 'superVirus'];
      const best = phases
        .filter((ph) => !phaseBlocked(s, ph))
        .map((ph) => ({ ph, v: phaseScore(s, me, ph, rnd) }))
        .sort((a, b) => b.v - a.v)[0];
      return { type: 'choosePhase', phase: best.ph };
    }
    case 'phaseTurn':
      return phaseTurnAction(full, me);
    case 'transmission': {
      if (st.stage === 'secretBids') {
        let amount = 0;
        if (p.house >= 6) amount = Math.min(p.house - 2, 3 + Math.floor(rnd() * 4));
        else if (p.house >= 2 && rnd() < 0.3) amount = 1 + Math.floor(rnd() * 2);
        return { type: 'bid', amount };
      }
      if (st.stage === 'directorBid') {
        const others = full.players.filter((q) => q.id !== me).map((q) => effectiveBid(full, q.id, st.bids[q.id] ?? 0));
        const m = Math.max(0, ...others);
        let amount = Math.max(1, m - p.mutation.transmission);
        if (amount + 1 <= p.house && p.house >= 10) amount++;
        if (amount > p.house || amount > 9) amount = 0;
        return { type: 'bid', amount };
      }
      return { type: 'secondAuction', yes: p.house >= 6 };
    }
    case 'gameOver':
      return null;
  }
}

/**
 * The next automatic (bot) move, or null when the game waits for a human.
 * In the card window bots may play cards; a bot director picks the phase only after
 * every human has said they're done playing cards.
 */
export function nextBotMove(s: GameState, rnd: Rng = Math.random): { pid: PlayerId; action: Action } | null {
  if (s.step.t === 'gameOver') return null;
  if (s.step.t === 'cardWindow') {
    const st = s.step;
    for (const pid of seatOrder(s, s.director)) {
      const pl = s.players[pid];
      if (!pl.isBot || pid === s.director) continue;
      const a = chooseCardPlay(s, pid);
      if (a) return { pid, action: a };
    }
    const d = s.players[s.director];
    if (!d.isBot) return null;
    const humansReady = s.players.every((q) => q.isBot || st.humanReady.includes(q.id));
    const play = chooseCardPlay(s, d.id);
    if (play) return { pid: d.id, action: play };
    if (!humansReady) return null;
    const a = chooseBotAction(s, d.id, rnd);
    return a ? { pid: d.id, action: a } : null;
  }
  for (const pid of waitingOn(s)) {
    if (!s.players[pid].isBot) continue;
    const a = chooseBotAction(s, pid, rnd);
    if (a) return { pid, action: a };
  }
  return null;
}
