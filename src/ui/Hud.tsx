import type { CardKind, GameState, PhaseName, PlayerId, Step } from '../engine/types';
import { PHASE_LABEL, liveSupers, mutTotal, supply, victoryPoints, waitingOn } from '../engine/engine';
import { CARD_DEFS } from '../engine/cards';
import { DirectorIcon, SymLine, initial } from './Sym';

/** The phase being played right now (null while cards are played / the director chooses). */
export function currentPhase(s: GameState, st: Step | null = s.step): PhaseName | null {
  if (!st) return null;
  switch (st.t) {
    case 'phaseTurn': case 'directorBonusOffer': return st.phase;
    case 'transmission': return 'transmission';
    case 'placeMutation': return st.reason === 'production' ? 'production' : null;
    case 'reaction': return currentPhase(s, s.resume);
    default: return null;
  }
}

/** Top bar: round, director and where in the round we are. */
export function PhaseBar({ s }: { s: GameState }) {
  const st = s.step;
  const d = s.players[s.director];
  const setup = st.t === 'chooseTransitionNumber' || (st.t === 'placeMutation' && st.reason === 'setup');
  const phase = currentPhase(s);
  const steps: { label: string; on: boolean }[] = setup
    ? [{ label: 'Setup: transition numbers & mutation points', on: true }]
    : [
        { label: `${d.name} draws · personal cards`, on: !phase && st.t !== 'gameOver' },
        { label: phase ? `${PHASE_LABEL[phase]} phase` : 'Phase', on: !!phase },
      ];
  return (
    <div className="phasebar">
      <span className="round">Round {s.round}</span>
      <span className="director" title="Director this round">
        <span className="dot" style={{ background: d.color }} /><DirectorIcon /> {d.name}
      </span>
      {steps.map((x, i) => (
        <span key={i} className={`pstep ${x.on ? 'on' : ''}`}>{x.label}</span>
      ))}
    </div>
  );
}

const BAD: CardKind[] = ['negAttack', 'negProduction', 'removeSuper'];

/** All players as equal tiles: victory points as a race to the target, who is acting now. */
export function Scoreboard({ s, me, onInfo, chancen }: {
  s: GameState; me: PlayerId; onInfo: (k: CardKind) => void;
  /** test helper: each player's win chance as the neural bot estimated it at their last decision */
  chancen?: Record<number, { p: number; prev?: number }>;
}) {
  const target = s.settings.targetVP;
  const waiting = waitingOn(s);
  const activeOn = (pid: number) => s.active.filter((a) => a.holder === pid || (a.owner === pid && a.card.kind === 'directorBonus'));
  return (
    <div className="scoreboard">
      <div className="sb-head">First to {target} VP</div>
      {s.players.map((p) => {
        const vp = victoryPoints(s, p.id);
        const acting = waiting.includes(p.id);
        const close = vp >= target - 1;
        const bag = supply(s, p);
        const supers = liveSupers(p).length;
        return (
          <div key={p.id} className={`ptile ${acting ? 'acting' : ''}`} style={{ ['--pc' as string]: p.color }}>
            <div className="ptile-row">
              <span className="dot" style={{ background: p.color }} />
              <span className="pname">{p.id === me ? 'You' : p.name}{s.director === p.id && <> <DirectorIcon size={16} /></>}</span>
              <span className="pvp">{vp}<small>/{target}</small></span>
            </div>
            <div className={`vptrack ${close ? 'close' : ''}`}>
              <span style={{ width: `${Math.min(100, (vp / target) * 100)}%`, background: p.color }} />
            </div>
            <div className="pstats">
              {p.id === me && <span title="Viruses in your house (hidden from others)">🦠 <b>{p.house}</b></span>}
              <span title="Mutation points">ⓜ <b>{mutTotal(p)}</b></span>
              <span title="Personal cards in hand">🃏 <b>{p.hand.length}</b></span>
              {supers > 0 && <span title="Super viruses">★ <b>{supers}</b></span>}
              {bag <= 5 && <span className="warn" title="Tokens left in the bag">bag <b>{bag}</b></span>}
              {chancen?.[p.id] && (() => {
                const c = chancen[p.id];
                const d = c.prev === undefined ? 0 : c.p - c.prev;
                return (
                  <span className="chance" title="Win chance as the neural bot estimates it (at this player's last decision)">
                    🧠 <b>{Math.round(c.p * 100)}%</b>{Math.abs(d) >= 0.01 && <span className={d < 0 ? 'down' : 'up'}>{d < 0 ? '▼' : '▲'}</span>}
                  </span>
                );
              })()}
              {acting && <span className="acting-label">{p.id === me ? 'your turn' : 'acting…'}</span>}
            </div>
            {activeOn(p.id).length > 0 && (
              <div className="chips">
                {activeOn(p.id).map((a) => (
                  <span key={a.card.id} className={`chip ${BAD.includes(a.card.kind) ? 'bad' : ''}`} onClick={() => onInfo(a.card.kind)}>
                    {CARD_DEFS[a.card.kind].title}{a.bonusTokens !== undefined ? ` (${a.bonusTokens})` : ''}
                  </span>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

/** The last few events, newest first, in the colour of the player they concern. */
export function EventFeed<T>({ s, onOpen, gedanken, onThought }: {
  s: GameState; onOpen: () => void;
  /** test helper: bot thoughts behind log entries (by log number) */
  gedanken?: Record<number, T>; onThought?: (t: T) => void;
}) {
  const last = s.log.slice(-8).reverse();
  return (
    <div className="feed" onClick={onOpen} title="Tap for the full game log">
      <div className="sb-head">Last events</div>
      {last.map((e, i) => (
        <div key={e.n} className={`fe ${e.kind ?? ''} ${i === 0 ? 'neu' : ''} ${e.sym ? 'has-sym' : ''}`} title={e.text}
          style={{ borderLeftColor: e.player !== undefined ? s.players[e.player].color : 'var(--rule)' }}>
          {e.player !== undefined && e.sym && (
            <span className="ptag" style={{ background: s.players[e.player].color }}>{initial(s.players[e.player].name)}</span>
          )}
          {e.sym ? <SymLine sym={e.sym} /> : e.text}
          {gedanken?.[e.n] && (
            <button className="think-btn" title="What the bot weighed" onClick={(ev) => { ev.stopPropagation(); onThought?.(gedanken[e.n]); }}>🧠</button>
          )}
        </div>
      ))}
    </div>
  );
}
