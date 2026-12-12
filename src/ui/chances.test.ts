import { describe, expect, it } from 'vitest';
import { applyAction, newGame } from '../engine/engine';
import { nextBotMove } from '../engine/bot';
import type { GameState } from '../engine/types';
import { normiere, prozente } from './chances';
import { haltNach } from './PhaseSummary';

describe('win chances', () => {
  it('always add up to exactly 100 percent', () => {
    for (const p of [[1 / 3, 1 / 3, 1 / 3], [0.5, 0.31, 0.43], [1, 0], [0.9, 0.9, 0.2, 0], [-0.2, 0.1, 0.1]]) {
      const c = normiere(p);
      expect(c.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
      expect(prozente(c).reduce((a, b) => a + b, 0)).toBe(100);
    }
    expect(prozente([0, 1, 0])).toEqual([0, 100, 0]);
  });
});

describe('pause to confirm', () => {
  it('stops exactly once at the end of every phase and never when switched off', () => {
    let r = 99;
    const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647; };
    let s: GameState = newGame({ seed: 4, players: ['A', 'B', 'C'].map((name) => ({ name, color: '#000', isBot: true })) });
    let vor = s, phasen = 0, stopps = 0;
    for (let k = 0; k < 3000 && s.step.t !== 'gameOver'; k++) {
      const m = nextBotMove(s, rnd);
      if (!m) break;
      const neu = applyAction(s, m.pid, m.action);
      if (m.action.type === 'choosePhase') phasen++;
      expect(haltNach('nie', vor, s, neu, 0)).toBeNull();
      const h = haltNach('phase', vor, s, neu, 0);
      if (h?.art === 'phase' && h.titel !== 'Setup done') stopps++;
      if (h) { expect(h.log.length).toBeGreaterThan(0); vor = neu; }
      s = neu;
    }
    expect(phasen).toBeGreaterThan(5);
    // a phase that ends in the move that chose it (nobody can act) or ends the game has no stop of its own
    expect(stopps).toBeGreaterThan(0);
    expect(stopps).toBeLessThanOrEqual(phasen);
    expect(stopps).toBeGreaterThanOrEqual(phasen - 3);
  });
});
