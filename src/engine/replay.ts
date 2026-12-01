// Game records: everything needed to replay a game move by move (test helper "game record").
// The engine is deterministic given the seed, so start options + the list of moves suffice.
import { applyAction, newGame, type NewGameOptions } from './engine';
import type { Action, GameState, PlayerId } from './types';

export interface Aufzeichnung {
  version: 1;
  erstellt: string;
  app: string;                 // e.g. "Viria web"
  gegner: string;              // which bot: "regel" or the model file
  start: NewGameOptions & { seed: number };
  zuege: { pid: PlayerId; action: Action }[];
}

export function neueAufzeichnung(start: NewGameOptions & { seed: number }, gegner: string): Aufzeichnung {
  return { version: 1, erstellt: new Date().toISOString(), app: 'Viria web', gegner, start, zuege: [] };
}

/** Replay a record. Returns the state after `bis` moves (default: all). Throws if a move is illegal. */
export function nachspielen(rec: Aufzeichnung, bis = rec.zuege.length): GameState {
  let s = newGame(rec.start);
  for (let i = 0; i < bis; i++) {
    const z = rec.zuege[i];
    s = applyAction(s, z.pid, z.action);
  }
  return s;
}
