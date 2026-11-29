import { describe, expect, it } from 'vitest';
import { applyAction, newGame } from './engine';
import { ACTIONS, N_ACTIONS, OBS_SIZE, forward, legalMask, nextDecision, nextNeuralBotMove, observe, type MLPWeights } from './rl';

function randomWeights(seed = 1): MLPWeights {
  let r = seed;
  const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647 - 0.5; };
  const sizes = [OBS_SIZE, 16, N_ACTIONS];
  const W = sizes.slice(0, -1).map((n, l) => Array.from({ length: n }, () => Array.from({ length: sizes[l + 1] }, () => rnd() * 0.2)));
  const b = sizes.slice(1).map((n) => Array.from({ length: n }, () => 0));
  return { sizes, W, b, obsSize: OBS_SIZE, actions: N_ACTIONS };
}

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
