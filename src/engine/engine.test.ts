import { describe, expect, it } from 'vitest';
import { applyAction, canApply, kopie, newGame, supply, victoryPoints, waitingOn, productionYield } from './engine';
import { nextBotMove } from './bot';
import type { Action, Card, GameState, PlayerId } from './types';

const COLORS = ['#e3b400', '#1f4fd1', '#8a2aa0', '#555'];
function game(n = 3, seed = 1, bots = false) {
  return newGame({ seed, players: Array.from({ length: n }, (_, i) => ({ name: `P${i}`, color: COLORS[i], isBot: bots })) });
}
function act(s: GameState, pid: PlayerId, a: Action) { return applyAction(s, pid, a); }

/** Finish setup with fixed transition numbers / mutation placement. */
function setup(s: GameState): GameState {
  while (s.step.t === 'chooseTransitionNumber') s = act(s, waitingOn(s)[0], { type: 'chooseTransitionNumber', n: 10 });
  while (s.step.t === 'placeMutation')
    s = act(s, waitingOn(s)[0], { type: 'placeMutation', alloc: { attack: 1, transition: 0, production: 1, transmission: 0 } });
  return s;
}
/** Remove any drawn treatments so tests are deterministic: put given card on top of the deck. */
function rig(s: GameState, kinds: Card['kind'][]) {
  s = structuredClone(s);
  for (const k of kinds) s.deck.push({ id: 9000 + s.deck.length, kind: k });
  return s;
}

describe('setup', () => {
  it('starts with reverse-order transition numbers, then mutation placement, then the director draws', () => {
    let s = game(3);
    expect(waitingOn(s)).toEqual([2]);
    s = setup(s);
    expect(['cardWindow', 'reaction']).toContain(s.step.t);
    for (let i = 0; i < 3; i++) expect(victoryPoints(s, i)).toBe(1); // starting latent cell
  });
  it('rejects placing the wrong number of mutation points', () => {
    let s = game(2);
    s = act(s, 1, { type: 'chooseTransitionNumber', n: 5 });
    s = act(s, 0, { type: 'chooseTransitionNumber', n: 15 });
    expect(canApply(s, 0, { type: 'placeMutation', alloc: { attack: 3, transition: 0, production: 0, transmission: 0 } })).toBe(false);
  });
});

describe('rules', () => {
  it('production table matches the board', () => {
    expect([0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 25].map(productionYield))
      .toEqual([0, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10]);
  });

  it('direct attack moves one virus to infected and removes the rest', () => {
    let s = setup(rig(game(2, 7), ['rebound']));
    while (s.step.t === 'reaction') s = act(s, waitingOn(s)[0], { type: 'react', cardId: null });
    s = act(s, s.director, { type: 'choosePhase', phase: 'attack' });
    const d = s.director;
    const before = s.players[d];
    s = act(s, d, { type: 'attackDirect', size: 3 });
    const after = s.players[d];
    expect(after.house).toBe(before.house - 3);
    expect(after.infected - before.infected === 1 || after.infected === before.infected).toBe(true);
  });

  it('the director turn ends when only treatments are left: the discard pile is shuffled at most once', () => {
    const start = game(3, 5);
    start.deck = (['auranofin', 'pep', 'ctl'] as const).map((kind, i) => ({ id: 700 + i, kind }));
    start.discard = [];
    let s = setup(start);
    const count = (t: string) => s.log.filter((l) => l.text.includes(t)).length;
    expect(s.step.t).toBe('cardWindow');
    expect(count('shuffled into a new deck')).toBe(1);
    expect(count('draws a treatment')).toBe(6); // all three, then all three once more
    // the next director may shuffle again
    s = structuredClone(s);
    expect(s.discard.length).toBe(3);
    while (s.director === 0 && s.step.t !== 'gameOver') {
      const m = nextBotMove({ ...s, players: s.players.map((p) => ({ ...p, isBot: true })) });
      if (!m) break;
      s = act(s, m.pid, m.action);
    }
    expect(s.director).toBe(1);
    expect(count('shuffled into a new deck')).toBe(2);
  });

  it('Protection nullifies a card, and a second Protection restores it', () => {
    let s = setup(game(3, 3));
    while (s.step.t === 'reaction') s = act(s, waitingOn(s)[0], { type: 'react', cardId: null });
    s = structuredClone(s);
    s.players[0].hand = [{ id: 501, kind: 'rebound' }];
    s.players[1].hand = [{ id: 502, kind: 'protection' }];
    s.players[2].hand = [{ id: 503, kind: 'protection' }];
    s.step = { t: 'cardWindow', humanReady: [] };
    const house = s.players[0].house;
    s = act(s, 0, { type: 'playCard', cardId: 501, args: {} });
    expect(s.step.t).toBe('reaction');
    expect(waitingOn(s)).toEqual([1]);
    s = act(s, 1, { type: 'react', cardId: 502 });   // P1 protects against rebound
    expect(waitingOn(s)).toEqual([2]);
    s = act(s, 2, { type: 'react', cardId: 503 });   // P2 protects the protection
    expect(s.step.t).toBe('cardWindow');
    expect(s.players[0].house).toBe(house + 5);       // rebound took effect
  });

  it('treatment drawn by the director resolves and the director draws again', () => {
    let s = game(2, 11);
    s = rig(s, ['rebound', 'antibody']);
    s = setup(s);
    while (s.step.t === 'reaction') s = act(s, waitingOn(s)[0], { type: 'react', cardId: null });
    expect(s.players.every((p) => p.house === 0)).toBe(true);
    expect(s.players[0].hand.map((c) => c.kind)).toContain('rebound');
  });

  it('Pre-Exposure Prophylaxis blocks transmission', () => {
    let s = game(2, 12);
    s = rig(s, ['rebound', 'prep']);
    s = setup(s);
    while (s.step.t === 'reaction') s = act(s, waitingOn(s)[0], { type: 'react', cardId: null });
    expect(canApply(s, s.director, { type: 'choosePhase', phase: 'transmission' })).toBe(false);
    expect(canApply(s, s.director, { type: 'choosePhase', phase: 'attack' })).toBe(true);
  });

  it('transmission: highest bid wins, ties both win, losers keep their viruses', () => {
    let s = setup(game(3, 5));
    while (s.step.t === 'reaction') s = act(s, waitingOn(s)[0], { type: 'react', cardId: null });
    s = act(s, 0, { type: 'choosePhase', phase: 'transmission' });
    s = act(s, 1, { type: 'bid', amount: 4 });
    s = act(s, 2, { type: 'bid', amount: 2 });
    const h = s.players.map((p) => p.house);
    s = act(s, 0, { type: 'bid', amount: 4 });
    expect(s.players[0].transmitted).toBe(1);
    expect(s.players[1].transmitted).toBe(1);
    expect(s.players[0].house).toBe(h[0] - 4);
    expect(s.players[2].house).toBe(h[2]);
  });
});

describe('variants', () => {
  it('minimal has no cards at all, and every game ends (also by standstill)', () => {
    let stillstaende = 0;
    for (let seed = 1; seed <= 60; seed++) {
      let s = newGame({ seed, variante: 'minimal', players: Array.from({ length: 2 + (seed % 3) }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) });
      expect(s.deck.length).toBe(0);
      let r = seed * 31;
      const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647; };
      for (let k = 0; k < 20000 && s.step.t !== 'gameOver'; k++) {
        const m = nextBotMove(s, rnd)!;
        s = applyAction(s, m.pid, m.action);
        expect(s.players.every((p) => p.hand.length === 0)).toBe(true);
      }
      expect(s.step.t).toBe('gameOver');
      if (s.log.some((e) => e.text.startsWith('Standstill'))) stillstaende++;
    }
    console.log(`minimal: ${stillstaende} of 60 games ended in a standstill`);
  });

  it('standstill: nobody can act any more → most victory points win', () => {
    let s = setup(game(3, 9));
    s = structuredClone(s);
    s.settings.variante = 'minimal';
    s.deck = []; s.discard = []; s.stack = []; s.resume = null; s.drawAgain = false;
    for (const p of s.players) { p.house = 0; p.dcBlood = 0; p.dcLymph = 0; p.infected = 0; p.productive = 0; p.hand = []; }
    s.players[1].latent = 3;
    s.step = { t: 'cardWindow', humanReady: [] };
    s = act(s, s.director, { type: 'choosePhase', phase: 'superVirus' });
    expect(s.step.t).toBe('gameOver');
    if (s.step.t === 'gameOver') expect(s.step.winner).toBe(1);
  });

  it('basis 2011 has no transmission and no dendritic cells', () => {
    let s = newGame({ seed: 6, variante: 'basis2011', players: Array.from({ length: 2 }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) });
    s = setup(s);
    while (s.step.t === 'reaction') s = act(s, waitingOn(s)[0], { type: 'react', cardId: null });
    expect(canApply(s, s.director, { type: 'choosePhase', phase: 'transmission' })).toBe(false);
    s = act(s, s.director, { type: 'choosePhase', phase: 'attack' });
    expect(canApply(s, waitingOn(s)[0], { type: 'loadDC', amount: 4 })).toBe(false);
    for (let k = 0; k < 20000 && s.step.t !== 'gameOver'; k++) {
      const m = nextBotMove(s)!;
      s = applyAction(s, m.pid, m.action);
      expect(s.players.every((p) => p.transmitted === 0 && p.dcBlood === 0 && p.dcLymph === 0)).toBe(true);
    }
    expect(s.step.t).toBe('gameOver');
  });
});

/** Objects that appear more than once in a state (a fast copy would silently separate them). */
function doppelte(x: unknown, gesehen = new Set<object>()): number {
  if (typeof x !== 'object' || x === null) return 0;
  if (gesehen.has(x)) return 1;
  gesehen.add(x);
  return Object.values(x).reduce((n: number, v) => n + doppelte(v, gesehen), 0);
}

describe('fast copy', () => {
  it('equals structuredClone in whole games, and no state references an object twice', () => {
    for (let seed = 1; seed <= 12; seed++) {
      let s = game(2 + (seed % 3), seed, true);
      for (let k = 0; k < 20000 && s.step.t !== 'gameOver'; k++) {
        const c = kopie(s);
        expect(c).not.toBe(s);
        if (k % 10 === 0) expect(c).toStrictEqual(structuredClone(s));
        if (doppelte(s)) throw new Error(`shared object at seed ${seed}, step ${JSON.stringify(s.step)}`);
        const m = nextBotMove(s)!;
        s = applyAction(s, m.pid, m.action);
      }
      expect(s.step.t).toBe('gameOver');
    }
  });
});

describe('simulation', () => {
  it('plays 120 complete all-bot games without errors, stalls or token leaks', () => {
    let finished = 0;
    const rounds: number[] = [];
    for (let seed = 1; seed <= 120; seed++) {
      const n = 2 + (seed % 3);
      let s = game(n, seed, true);
      let r = seed * 7919;
      const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647; };
      let steps = 0;
      while (s.step.t !== 'gameOver') {
        const m = nextBotMove(s, rnd);
        if (!m) throw new Error(`stall at seed ${seed}: ${JSON.stringify(s.step)}`);
        s = applyAction(s, m.pid, m.action);
        for (const p of s.players) {
          const total = s.settings.tokensPerPlayer - supply(s, p);
          if (p.house < 0 || p.infected < 0 || p.productive < 0 || p.latent < 0 || total > s.settings.tokensPerPlayer)
            throw new Error(`invariant broken at seed ${seed}`);
        }
        if (++steps > 20000) throw new Error(`too long at seed ${seed}`);
      }
      finished++;
      rounds.push(s.round);
    }
    rounds.sort((a, b) => a - b);
    console.log(`rounds per game: min ${rounds[0]}, median ${rounds[60]}, max ${rounds.at(-1)}`);
    expect(finished).toBe(120);
  });
});
