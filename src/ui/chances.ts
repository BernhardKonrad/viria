// Win chances of all players for one position. They always add up to 100 %.
import type { GameState } from '../engine/types';
import type { MLPWeights } from '../engine/rl';
import { kritikerChance, think } from './Thoughts';

/** What estimates the chances: the critic of the strongest bot, or (variants without one) a value network. */
export interface Schaetzer { kritiker: MLPWeights | null; werte: MLPWeights | null }

/** Scale to a sum of 1. Nobody is written off completely before the game is over. */
export function normiere(p: number[]): number[] {
  const c = p.map((x) => Math.max(0.005, x));
  const z = c.reduce((a, b) => a + b, 0);
  return c.map((x) => x / z);
}

/**
 * Win chance of every player in position `s`, adding up to 1. The critic rates each player on their own, so
 * its raw values do not add up (3 players: about 124 % on average) – hence the scaling.
 * A value network can only rate the player who has to decide; for the others `vorher` is kept.
 */
export function alleChancen(z: Schaetzer, s: GameState, vorher?: number[]): number[] | null {
  const st = s.step;
  if (st.t === 'gameOver') return s.players.map((p) => (p.id === st.winner ? 1 : 0));
  if (z.kritiker) return normiere(s.players.map((p) => kritikerChance(z.kritiker!, s, p.id)));
  if (!z.werte) return null;
  const alt = vorher ?? s.players.map(() => 1 / s.players.length);
  const neu = s.players.map((p) => think(z.werte!, s, p.id)?.options[0].p);
  if (neu.every((x) => x === undefined)) return alt;
  // the rated players get their new value, the rest share what is left in the old proportions
  const fest = neu.map((x) => (x === undefined ? undefined : Math.min(0.99, Math.max(0.005, x))));
  const summe = fest.reduce<number>((a, x) => a + (x ?? 0), 0);
  const offen = alt.reduce((a, x, i) => a + (fest[i] === undefined ? x : 0), 0);
  if (!offen || summe >= 0.995) return normiere(fest.map((x, i) => x ?? alt[i]));
  return fest.map((x, i) => x ?? (alt[i] / offen) * (1 - summe));
}

/** Whole percentages that add up to exactly 100 (largest remainder). */
export function prozente(p: number[]): number[] {
  const roh = p.map((x) => x * 100);
  const ganz = roh.map(Math.floor);
  let rest = 100 - ganz.reduce((a, b) => a + b, 0);
  for (const { i } of roh.map((x, i) => ({ i, f: x - Math.floor(x) })).sort((a, b) => b.f - a.f || a.i - b.i)) {
    if (rest-- <= 0) break;
    ganz[i]++;
  }
  return ganz;
}
