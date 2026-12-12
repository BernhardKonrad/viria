// Post-game analysis: replay the game record step by step. Everything is open (houses, hands, secret bids).
// Pure computation, no React.
import { applyAction, newGame } from '../engine/engine';
import type { Action, GameState, LogEntry, PhaseName, PlayerId } from '../engine/types';
import type { MLPWeights } from '../engine/rl';
import type { Aufzeichnung } from '../engine/replay';
import { alleChancen, type Schaetzer } from './chances';
import { currentPhase } from './Hud';
import { matchNearest, think, type Option, type Thought } from './Thoughts';

/**
 * How a move compares with what the strongest bot would have played. Deliberately no "mistake/blunder" by lost
 * win chance: measured on 12.12.2026, neither the value network nor the critic can tell single moves apart
 * (the rule bot, which never beats Hard, lost as little per move as Hard itself).
 */
export type Urteil = 'gleich' | 'moeglich' | 'selten' | 'nie';
export const URTEIL_INFO: Record<Urteil, { icon: string; label: string; cls: string }> = {
  gleich: { icon: '★', label: "The bot's first choice", cls: 'r-best' },
  moeglich: { icon: '✓', label: 'The bot would play this sometimes', cls: 'r-good' },
  selten: { icon: '?!', label: 'The bot would rarely play this', cls: 'r-inacc' },
  nie: { icon: '?', label: 'The bot would play something else', cls: 'r-mistake' },
};
/** Limits on the bot's probability for the move (policy network) or on the lost win chance (value network). */
export const GRENZEN = { moeglich: 0.2, selten: 0.03, werteMoeglich: 0.01, werteSelten: 0.03 };
/** From this change of a player's win chance on, a step counts as a key moment. */
export const WENDE = 0.08;

export interface Schritt {
  zug: number;
  pid: PlayerId;
  action: Action;
  round: number;
  phase: PhaseName | 'setup' | null;
  /** positions before and after the step (without their logs) */
  vor: GameState;
  nach: GameState;
  /** what the step wrote to the game log */
  log: LogEntry[];
  /** for moves without a log entry (secret bids, keeping a cell) */
  text?: string;
  /** win chance of every player before and after (each adds up to 1) */
  cVor: number[];
  cNach: number[];
  art?: Thought['art'];
  options?: Option[];
  chosen?: Option;
  approx?: boolean;
  urteil?: Urteil;
}

export interface Analyse { n: number; schritte: Schritt[]; winner?: PlayerId; wenden: number[] }

/** The strongest bot of the variant: its network, and whether that is a policy (preferences) or values. */
export interface Referenz { w: MLPWeights; politik: boolean }

function urteile(t: Thought, o: Option): Urteil {
  if (o.idx === t.options[0].idx) return 'gleich';
  if (t.art === 'politik') return o.p >= GRENZEN.moeglich ? 'moeglich' : o.p >= GRENZEN.selten ? 'selten' : 'nie';
  const weniger = t.options[0].p - o.p;
  return weniger < GRENZEN.werteMoeglich ? 'moeglich' : weniger < GRENZEN.werteSelten ? 'selten' : 'nie';
}

/** Text for a move that leaves no trace in the log but belongs to the story (null: not worth a step). */
function stilleAktion(s: GameState, a: Action): string | null {
  if (a.type === 'bid') return `bids ${a.amount} (secret)`;
  if (a.type === 'endTurn' && s.step.t === 'phaseTurn' && s.step.actionsUsed === 0) {
    return s.step.phase === 'production' ? 'does not produce (keeps the cell)' : 'does nothing';
  }
  return null;
}

const pause = () => new Promise<void>((r) => setTimeout(r, 0));
const ohneLog = (s: GameState): GameState => ({ ...s, log: [] });
const istSetup = (s: GameState) => s.step.t === 'chooseTransitionNumber' || (s.step.t === 'placeMutation' && s.step.reason === 'setup');

/** Replay the record. Yields to the browser regularly; `fortschritt` gets 0–1. */
export async function analysiere(rec: Aufzeichnung, ref: Referenz, z: Schaetzer, fortschritt?: (x: number) => void): Promise<Analyse> {
  let s = newGame(rec.start);
  const n = s.players.length;
  const schritte: Schritt[] = [];
  let c = alleChancen(z, s) ?? s.players.map(() => 1 / n);
  let stand = c;                       // chances after the last step shown

  for (let i = 0; i < rec.zuege.length; i++) {
    const { pid, action } = rec.zuege[i];
    const neu = applyAction(s, pid, action);
    const bis = s.log.at(-1)?.n ?? 0;
    const alles = neu.log.filter((e) => e.n > bis);
    // the last move of a phase also starts the next director's turn (new director, draws a card): a step of its own
    const wechsel = alles.findIndex((e) => e.kind === 'phase' && e.sym?.length === 1);
    const log = wechsel < 0 ? alles : alles.slice(0, wechsel);
    c = alleChancen(z, neu, c) ?? c;
    const text = alles.length ? undefined : stilleAktion(s, action) ?? undefined;
    if (log.length || text) {          // skip moves where nothing happens (pass, no reaction)
      const t = think(ref.w, s, pid, ref.politik);
      const wahl = t && t.options.length > 1 ? matchNearest(s, t, action) : null;
      schritte.push({
        zug: i, pid, action, round: s.round, phase: istSetup(s) ? 'setup' : currentPhase(s), vor: ohneLog(s), nach: ohneLog(neu), log, text,
        cVor: stand, cNach: c,
        ...(t && wahl?.o ? { art: t.art, options: t.options, chosen: wahl.o, approx: wahl.approx, urteil: urteile(t, wahl.o) } : {}),
      });
      stand = c;
    }
    if (wechsel >= 0) {
      schritte.push({ zug: i, pid: neu.director, action, round: neu.round, phase: null, vor: ohneLog(neu), nach: ohneLog(neu),
        log: alles.slice(wechsel), cVor: stand, cNach: c });
      stand = c;
    }
    s = neu;
    if (i % 25 === 0) { fortschritt?.(i / rec.zuege.length); await pause(); }
  }
  fortschritt?.(1);
  const wenden = schritte.map((x, i) => ({ i, d: Math.max(...x.cNach.map((p, k) => Math.abs(p - x.cVor[k]))) }))
    .filter((x) => x.d >= WENDE).map((x) => x.i);
  return { n, schritte, winner: s.step.t === 'gameOver' ? s.step.winner : undefined, wenden };
}
