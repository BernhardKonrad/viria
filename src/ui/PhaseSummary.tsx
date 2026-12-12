// What happened since the last confirmation – the game waits until the player has read it.
import { useEffect } from 'react';
import { PHASE_LABEL, liveSupers, mutTotal, victoryPoints } from '../engine/engine';
import type { GameState, LogEntry, PhaseName, PlayerId, SymIcon } from '../engine/types';
import { currentPhase } from './Hud';
import { SymIconView, SymLine, initial } from './Sym';

/** When the game waits for the player: after each phase, after every bot move, or never. */
export type Bestaetigen = 'phase' | 'zug' | 'nie';
export const BESTAETIGEN_INFO: Record<Bestaetigen, string> = { phase: 'after each phase', zug: 'after every bot move', nie: 'never' };

/** A stop in the game. `vor`: position when the summarised stretch began. */
export interface Halt { art: 'phase' | 'zug' | 'karten'; titel: string; vor: GameState; nach: GameState; log: LogEntry[] }

const letzter = <T,>(xs: T[], f: (x: T) => boolean) => xs.reduce((m, x, i) => (f(x) ? i : m), -1);

type Abschnitt = PhaseName | 'setup' | null;
const abschnitt = (s: GameState): Abschnitt =>
  s.step.t === 'chooseTransitionNumber' || (s.step.t === 'placeMutation' && s.step.reason === 'setup') ? 'setup' : currentPhase(s);

/**
 * Does the game stop between `alt` and `neu` (one move)? `vor` is the position at the last stop.
 * Returns the stop, or null to play on.
 */
export function haltNach(modus: Bestaetigen, vor: GameState, alt: GameState, neu: GameState, me: PlayerId): Halt | null {
  if (modus === 'nie' || neu.step.t === 'gameOver') return null;
  const seit = (s: GameState) => neu.log.filter((e) => e.n > (s.log.at(-1)?.n ?? 0));
  const a = abschnitt(alt), b = abschnitt(neu);
  const log = seit(vor);
  if (a && a !== b) return { art: 'phase', titel: a === 'setup' ? 'Setup done' : `${PHASE_LABEL[a]} phase – results`, vor, nach: neu, log };
  // cards of the others and treatments, before the phase they were played for begins
  if (!a && b && log.some((e) => e.kind === 'bad' || (e.kind === 'card' && e.player !== me))) {
    return { art: 'karten', titel: 'Cards before the phase', vor, nach: neu, log };
  }
  if (modus === 'zug') {
    const neue = seit(alt);
    if (neue.some((e) => e.player !== undefined && e.player !== me)) return { art: 'zug', titel: '', vor: alt, nach: neu, log: neue };
  }
  return null;
}

/** Public values (and my own house) that changed, as old → new. */
function Aenderungen({ h, pid, me }: { h: Halt; pid: PlayerId; me: PlayerId }) {
  const a = h.vor.players[pid], b = h.nach.players[pid];
  const w: [SymIcon, number, number][] = [
    ['dc', a.dcBlood, b.dcBlood], ['lymph', a.dcLymph, b.dcLymph], ['infected', a.infected, b.infected], ['productive', a.productive, b.productive],
    ['latent', a.latent, b.latent], ['transmitted', a.transmitted, b.transmitted], ['super', liveSupers(a).length, liveSupers(b).length],
    ['mutation', mutTotal(a), mutTotal(b)], ...(pid === me ? [['virus', a.house, b.house] as [SymIcon, number, number]] : []),
  ];
  const vpA = victoryPoints(h.vor, pid), vpB = victoryPoints(h.nach, pid);
  const anders = w.filter(([, x, y]) => x !== y);
  return (
    <div className="ps-diff">
      {anders.map(([i, x, y]) => <span key={i} className={y > x ? 'plus' : 'minus'}><SymIconView i={i} /> {x}→<b>{y}</b></span>)}
      {a.transitionNumber !== b.transitionNumber && <span>T <b>{b.transitionNumber}</b></span>}
      {vpA !== vpB && <span className={`vp ${vpB > vpA ? 'plus' : 'minus'}`}>VP {vpA}→<b>{vpB}</b></span>}
      {!anders.length && vpA === vpB && a.transitionNumber === b.transitionNumber && <span className="nix">no change</span>}
    </div>
  );
}

const Ereignis = ({ e }: { e: LogEntry }) => (
  <span className="ps-e" title={e.text}>{e.sym ? <SymLine sym={e.sym} /> : e.text}</span>
);

export function PhaseSummary({ h, me, onOk }: { h: Halt; me: PlayerId; onOk: () => void }) {
  useEffect(() => {
    const t = (e: KeyboardEvent) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOk(); } };
    window.addEventListener('keydown', t);
    return () => window.removeEventListener('keydown', t);
  }, [onOk]);
  const P = h.nach.players;
  if (h.art === 'zug') {
    return (
      <div className="zug-halt">
        <div className="zh-e">
          {h.log.map((e) => (
            <div key={e.n}>
              {e.player !== undefined && <span className="ptag" style={{ background: P[e.player].color }}>{initial(P[e.player].name)}</span>}
              <div>{e.sym && <SymLine sym={e.sym} />}<small>{e.text}</small></div>
            </div>
          ))}
        </div>
        <button className="btn primary big" autoFocus onClick={onOk}>Continue</button>
      </div>
    );
  }
  // the next director's turn begins in the same move that ends the phase: show it apart
  const naechster = h.art === 'phase' ? letzter(h.log, (e) => e.kind === 'phase' && e.sym?.length === 1) : -1;
  const ende = letzter(h.log, (e) => e.kind === 'phase' && (e.sym?.length ?? 0) > 1);
  const jetzt = naechster > ende ? h.log.slice(0, naechster) : h.log;
  const danach = naechster > ende ? h.log.slice(naechster) : [];
  const allgemein = jetzt.filter((e) => e.player === undefined && e.kind !== 'phase');
  return (
    <div className="overlay">
      <div className="modal psum">
        <div className="ps-kopf">
          <div><small>Round {h.vor.round}</small><h2>{h.titel}</h2></div>
          <button className="btn primary big" autoFocus onClick={onOk}>Continue</button>
        </div>
        {allgemein.map((e) => <div key={e.n} className="ps-allg">{e.text}</div>)}
        <div className="ps-liste">
          {P.map((p) => (
            <div key={p.id} className="ps-zeile" style={{ borderLeftColor: p.color }}>
              <b className="ps-name">{p.id === me ? 'You' : p.name}</b>
              <div className="ps-ev">
                {jetzt.filter((e) => e.player === p.id).map((e) => <Ereignis key={e.n} e={e} />)}
                {!jetzt.some((e) => e.player === p.id) && <span className="nix">nothing</span>}
              </div>
              <Aenderungen h={h} pid={p.id} me={me} />
            </div>
          ))}
        </div>
        {danach.length > 0 && (
          <div className="ps-danach"><b>Next:</b> {danach.map((e) => <span key={e.n}>{e.text}</span>)}</div>
        )}
      </div>
    </div>
  );
}
