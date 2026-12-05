// Post-game analysis: replay the game record and let the network rate every decision,
// like the analysis screen after a chess game. Pure computation, no React.
import { applyAction, newGame } from '../engine/engine';
import type { GameState, LogEntry, PlayerId } from '../engine/types';
import type { MLPWeights } from '../engine/rl';
import type { Aufzeichnung } from '../engine/replay';
import { matchNearest, think, type Option } from './Thoughts';

/**
 * Ratings by the loss against the network's best option, in percentage points of win chance.
 * Starting values – to be tuned after the first games.
 */
export const GRENZEN = { gut: 1, ungenau: 3, fehler: 7, toll: 3, egal: 1 };

export type Rating = 'great' | 'best' | 'good' | 'inaccuracy' | 'mistake' | 'blunder' | 'equal' | 'unknown';
export const RATING_INFO: Record<Rating, { icon: string; label: string; cls: string }> = {
  great: { icon: '!!', label: 'Great move', cls: 'r-great' },
  best: { icon: '★', label: 'Best', cls: 'r-best' },
  good: { icon: '✓', label: 'Good', cls: 'r-good' },
  inaccuracy: { icon: '?!', label: 'Inaccuracy', cls: 'r-inacc' },
  mistake: { icon: '?', label: 'Mistake', cls: 'r-mistake' },
  blunder: { icon: '??', label: 'Blunder', cls: 'r-blunder' },
  equal: { icon: '=', label: "Didn't matter", cls: 'r-equal' },
  unknown: { icon: '·', label: 'Not rated', cls: 'r-equal' },
};

export interface Entscheidung {
  /** index into the record's moves (the move made at this decision) */
  zug: number;
  pid: PlayerId;
  round: number;
  options: Option[];
  best: Option;
  chosen?: Option;
  /** the move was mapped to the nearest option (e.g. a mutation split the network does not list) */
  approx: boolean;
  /** best.p − chosen.p (0 if unknown) */
  loss: number;
  rating: Rating;
  /** state before the move */
  s: GameState;
  /** what happened since this player's previous decision (dice, cards, opponents) */
  seither: LogEntry[];
  /** change of this player's win chance since their previous decision: luck and opponents */
  glueck: number;
}

export interface SpielerBilanz {
  pid: PlayerId;
  entscheidungen: Entscheidung[];
  /** share of decisions that mattered and were rated great/best/good */
  genauigkeit: number;
  bewertet: number;
  /** sums of win-chance changes: own decisions vs. everything else; together: outcome − 1/n */
  koennen: number;
  glueck: number;
  ergebnis: number;
}

export interface Analyse {
  n: number;
  zuege: number;
  /** all players' decisions in order */
  alle: Entscheidung[];
  spieler: SpielerBilanz[];
  winner?: PlayerId;
  final: GameState;
}

function bewerte(options: Option[], chosen?: Option): { loss: number; rating: Rating } {
  const best = options[0];
  const spread = (best.p - options[options.length - 1].p) * 100;
  if (!chosen) return { loss: 0, rating: 'unknown' };
  const loss = best.p - chosen.p;
  const pp = loss * 100;
  if (options.length < 2 || spread < GRENZEN.egal) return { loss, rating: 'equal' };
  if (pp < 0.5) {
    const zweit = options[1];
    return { loss, rating: chosen.idx === best.idx && (best.p - zweit.p) * 100 >= GRENZEN.toll ? 'great' : 'best' };
  }
  if (pp < GRENZEN.gut) return { loss, rating: 'good' };
  if (pp < GRENZEN.ungenau) return { loss, rating: 'inaccuracy' };
  if (pp < GRENZEN.fehler) return { loss, rating: 'mistake' };
  return { loss, rating: 'blunder' };
}

const pause = () => new Promise<void>((r) => setTimeout(r, 0));

/** Replay the record and rate all decisions. Yields to the browser regularly; `fortschritt` gets 0–1. */
export async function analysiere(rec: Aufzeichnung, w: MLPWeights, fortschritt?: (x: number) => void): Promise<Analyse> {
  let s = newGame(rec.start);
  const n = s.players.length;
  const alle: Entscheidung[] = [];
  const letzteLog: Record<number, number> = {};
  const letzteChance: Record<number, number> = {};
  for (const p of s.players) { letzteLog[p.id] = s.log.at(-1)?.n ?? 0; letzteChance[p.id] = 1 / n; }

  for (let i = 0; i < rec.zuege.length; i++) {
    const { pid, action } = rec.zuege[i];
    const t = think(w, s, pid);
    if (t) {
      const { o: chosen, approx } = matchNearest(s, t, action);
      const { loss, rating } = bewerte(t.options, chosen);
      const seit = letzteLog[pid];
      alle.push({
        zug: i, pid, round: s.round, options: t.options, best: t.options[0], chosen, approx, loss, rating, s,
        seither: s.log.filter((e) => e.n > seit), glueck: t.options[0].p - letzteChance[pid],
      });
      letzteLog[pid] = s.log.at(-1)?.n ?? 0;
      letzteChance[pid] = (chosen ?? t.options[0]).p;
    }
    s = applyAction(s, pid, action);
    if (i % 40 === 0) { fortschritt?.(i / rec.zuege.length); await pause(); }
  }
  fortschritt?.(1);

  const winner = s.step.t === 'gameOver' ? s.step.winner : undefined;
  const spieler: SpielerBilanz[] = s.players.map((p) => {
    const es = alle.filter((e) => e.pid === p.id);
    const zaehlt = es.filter((e) => e.rating !== 'equal' && e.rating !== 'unknown');
    const gut = zaehlt.filter((e) => e.rating === 'great' || e.rating === 'best' || e.rating === 'good');
    const koennen = -es.reduce((x, e) => x + e.loss, 0);
    // after the last decision: what happened until the end (only known once the game is over)
    const ergebnis = winner === undefined ? NaN : winner === p.id ? 1 : 0;
    const rest = winner === undefined ? 0 : ergebnis - letzteChance[p.id];
    const glueck = es.reduce((x, e) => x + e.glueck, 0) + rest;
    return { pid: p.id, entscheidungen: es, genauigkeit: zaehlt.length ? gut.length / zaehlt.length : 1, bewertet: zaehlt.length, koennen, glueck, ergebnis };
  });
  return { n, zuege: rec.zuege.length, alle, spieler, winner, final: s };
}

/** The moments worth looking at for one player. */
export function schluesselmomente(a: Analyse, pid: PlayerId) {
  const es = a.spieler[pid].entscheidungen;
  const maxBy = <T,>(xs: T[], f: (x: T) => number) => xs.reduce<T | undefined>((m, x) => (m === undefined || f(x) > f(m) ? x : m), undefined);
  const toll = maxBy(es.filter((e) => e.rating === 'great' || e.rating === 'best'), (e) => e.options.length > 1 ? e.best.p - e.options[1].p : 0);
  const fehler = maxBy(es.filter((e) => e.loss * 100 >= GRENZEN.gut), (e) => e.loss);
  const glueck = maxBy(es.slice(1), (e) => e.glueck);
  const pech = maxBy(es.slice(1), (e) => -e.glueck);
  return {
    toll: toll && toll.options.length > 1 && (toll.best.p - toll.options[1].p) * 100 >= 1 ? toll : undefined,
    fehler,
    glueck: glueck && glueck.glueck * 100 >= 2 ? glueck : undefined,
    pech: pech && pech.glueck * 100 <= -2 ? pech : undefined,
  };
}
