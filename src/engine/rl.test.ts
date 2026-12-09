import { describe, expect, it } from 'vitest';
import { applyAction, newGame } from './engine';
import {
  ACTIONS, N_ACTIONS, N_ACTIONS_2, OBS_SIZE, OBS_SIZE_1, OBS_SIZE_2, forward, legalMask, nextDecision, nextNeuralBotMove,
  observe, toAction, verteile, type MLPWeights,
} from './rl';

function randomWeights(seed = 1): MLPWeights {
  let r = seed;
  const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647 - 0.5; };
  const sizes = [OBS_SIZE, 16, N_ACTIONS];
  const W = sizes.slice(0, -1).map((n, l) => Array.from({ length: n }, () => Array.from({ length: sizes[l + 1] }, () => rnd() * 0.2)));
  const b = sizes.slice(1).map((n) => Array.from({ length: n }, () => 0));
  return { sizes, W, b, obsSize: OBS_SIZE, actions: N_ACTIONS };
}

describe('rl stage 2', () => {
  it('first 170 features and 42 actions are exactly stage 1', () => {
    const s = newGame({ seed: 3, players: Array.from({ length: 3 }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) });
    expect(OBS_SIZE_1).toBe(170);
    expect(observe(s, 0, 2).slice(0, OBS_SIZE_1)).toEqual(observe(s, 0, 1));
    expect(observe(s, 0, 2).length).toBe(OBS_SIZE_2);
    expect(N_ACTIONS_2).toBe(120);
  });

  it('random legal play with every decision by the agent finishes games', () => {
    for (let seed = 1; seed <= 12; seed++) {
      let s = newGame({ seed, players: Array.from({ length: 2 + (seed % 3) }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) });
      let r = seed * 13;
      const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647; };
      let karten = 0;
      for (let k = 0; k < 8000 && s.step.t !== 'gameOver'; k++) {
        const d = nextDecision(s, rnd, 2);
        if (d.kind === 'over') break;
        expect(d.kind).toBe('core');
        if (d.kind !== 'core') break;
        const o = observe(s, d.pid, 2);
        expect(o.length).toBe(OBS_SIZE_2);
        const m = legalMask(s, d.pid, 2);
        const legal = [...m].map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
        // prefer "pass"/phases a bit so card windows don't drag on forever
        const a = legal[Math.floor(rnd() * legal.length)];
        if (a >= 42 && a <= 84) karten++;
        s = applyAction(s, d.pid, toAction(s, d.pid, a)!);
      }
      expect(s.step.t).toBe('gameOver');
      expect(karten).toBeGreaterThan(0);
    }
  });

  it('mutation profiles always place exactly all points', () => {
    for (let total = 0; total <= 15; total++) {
      for (const w of [[1, 0, 0, 0], [1, 1, 1, 1], [2, 1, 1, 0], [1, 1, 2, 0]]) {
        const a = verteile(total, w);
        expect(a.attack + a.transition + a.production + a.transmission).toBe(total);
      }
    }
  });
});

describe('game records', () => {
  it('a recorded game replays to exactly the same final state', async () => {
    const { neueAufzeichnung, nachspielen } = await import('./replay');
    const start = { seed: 4242, variante: 'original' as const, targetVP: 8,
      players: Array.from({ length: 3 }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) };
    const rec = neueAufzeichnung(start, 'regel');
    let s = newGame(start);
    for (let k = 0; k < 6000 && s.step.t !== 'gameOver'; k++) {
      const m = nextNeuralBotMove(s, null)!;
      rec.zuege.push({ pid: m.pid, action: m.action });
      s = applyAction(s, m.pid, m.action);
    }
    expect(JSON.stringify(nachspielen(JSON.parse(JSON.stringify(rec))))).toBe(JSON.stringify(s));
  });
});

describe('shipped models (public/models)', () => {
  it('every shipped model plays complete games in the app code path', async () => {
    const fs = await import('node:fs');
    const varianten = ['minimal', 'basis2011', 'original'] as const;
    const index = JSON.parse(fs.readFileSync('public/models/index.json', 'utf8')) as Record<(typeof varianten)[number], { datei: string; stufe: string; rolle?: string }[]>;
    for (const v of varianten) {
      for (const { datei, rolle } of index[v].filter((e) => e.rolle === 'kritiker')) {   // critic: one output, matching observation
        const k = JSON.parse(fs.readFileSync(`public/models/${datei}`, 'utf8')) as MLPWeights;
        expect([k.actions, k.obsSize, rolle]).toEqual([1, OBS_SIZE_2, 'kritiker']);
      }
      for (const { datei, stufe } of index[v].filter((e) => e.rolle !== 'kritiker')) for (const n of [2, 4]) {
        expect(['Medium', 'Hard']).toContain(stufe);
        const w = JSON.parse(fs.readFileSync(`public/models/${datei}`, 'utf8')) as MLPWeights;
        let s = newGame({ seed: 11 + n, variante: v, players: Array.from({ length: n }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) });
        let r = 7;
        const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647; };
        let k = 0;
        for (; k < 6000 && s.step.t !== 'gameOver'; k++) {
          const m = nextNeuralBotMove(s, w, rnd)!;
          s = applyAction(s, m.pid, m.action);
        }
        expect(s.step.t, `${v}, ${datei}, ${n} players`).toBe('gameOver');
      }
    }
  }, 300_000);
});

describe('rl interface', () => {
  it('observation has a fixed size and every core decision has a legal action', () => {
    for (let seed = 1; seed <= 15; seed++) {
      let s = newGame({ seed, players: Array.from({ length: 2 + (seed % 3) }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) });
      let r = seed;
      const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647; };
      for (let k = 0; k < 4000; k++) {
        const d = nextDecision(s, rnd);
        if (d.kind === 'over') break;
        if (d.kind === 'auto') { s = applyAction(s, d.pid, d.action); continue; }
        const o = observe(s, d.pid);
        expect(o.length).toBe(OBS_SIZE);
        expect(o.every(Number.isFinite)).toBe(true);
        const m = legalMask(s, d.pid);
        const legal = [...m].map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
        s = applyAction(s, d.pid, ACTIONS[legal[Math.floor(rnd() * legal.length)]]);
      }
      expect(s.step.t).toBe('gameOver');
    }
  });

  it('neural bots always produce legal moves', () => {
    // (an untrained net may loop forever, e.g. always choosing a useless phase — so no end check)
    const w = randomWeights();
    let s = newGame({ seed: 5, players: Array.from({ length: 3 }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) });
    for (let k = 0; k < 1500 && s.step.t !== 'gameOver'; k++) {
      const m = nextNeuralBotMove(s, w)!;
      expect(m).not.toBeNull();
      s = applyAction(s, m.pid, m.action);
    }
    expect(forward(w, observe(s, 0)).length).toBe(N_ACTIONS);
  });
});
