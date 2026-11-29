import { useState } from 'react';
import { CARD_DEFS, RESISTANCE_COST } from '../engine/cards';
import { applyAction, liveSupers, RuleError, superinfectionModifier, ATTACK_NEED } from '../engine/engine';
import type { ActiveCard, Card, CardArgs, GameState, PlayerId, ResistanceType } from '../engine/types';
import { Stepper } from './Controls';

export function CardView({ kind }: { kind: Card['kind'] }) {
  const d = CARD_DEFS[kind];
  return (
    <>
      <h2>{d.title}</h2>
      {d.treatment && <p style={{ fontFamily: 'monospace', fontSize: 11, color: 'var(--red)' }}>TREATMENT — PLAYED IMMEDIATELY</p>}
      {d.flavor && <p className="flavor">{d.flavor}</p>}
      <p>{d.text}</p>
    </>
  );
}

export function CardModal({ s, me, card, onPlay, onClose }: {
  s: GameState; me: PlayerId; card: Card; onPlay: (args: CardArgs) => void; onClose: () => void;
}) {
  const [args, setArgs] = useState<CardArgs>(() => {
    if (card.kind === 'takeover') {
      const others = s.players.filter((q) => q.id !== me);
      const tk: Record<number, number> = {};
      others.forEach((q, i) => { tk[q.id] = i === 0 ? 4 : 0; });
      return { takeover: tk };
    }
    if (card.kind === 'superinfection') return { attackSize: 3 };
    return {};
  });
  const others = s.players.filter((q) => q.id !== me);
  const set = (a: Partial<CardArgs>) => setArgs({ ...args, ...a });

  let error = '';
  if (s.step.t !== 'cardWindow') error = 'Cards can be played after the director draws, before the phase is chosen.';
  else {
    try { applyAction(s, me, { type: 'playCard', cardId: card.id, args }); } catch (e) {
      if (e instanceof RuleError) error = e.message; else throw e;
    }
  }

  const PlayerPick = ({ filter }: { filter: (id: PlayerId) => boolean }) => (
    <>
      <label className="field-label">Choose a player</label>
      <div className="seg">
        {s.players.filter((q) => filter(q.id)).map((q) => (
          <button key={q.id} className={`btn ${args.targetPlayer === q.id ? 'on' : ''}`} onClick={() => set({ targetPlayer: q.id })}>
            <span style={{ color: args.targetPlayer === q.id ? undefined : q.color }}>●</span> {q.id === me ? 'You' : q.name}
          </button>
        ))}
      </div>
    </>
  );

  let form: React.ReactNode = null;
  switch (card.kind) {
    case 'negAttack': case 'negProduction':
      form = <PlayerPick filter={(id) => id !== me} />; break;
    case 'activation':
      form = <PlayerPick filter={(id) => s.players[id].latent > 0} />; break;
    case 'superinfection': {
      const mod = superinfectionModifier(s, me);
      form = (
        <>
          <PlayerPick filter={(id) => id !== me && s.players[id].infected > 0} />
          <label className="field-label">Attack with (your house: {s.players[me].house})</label>
          <div className="seg">
            {[1, 3, 6, 10].map((n) => (
              <button key={n} className={`btn ${args.attackSize === n ? 'on' : ''}`} onClick={() => set({ attackSize: n })}>
                {n}<small>need {ATTACK_NEED[n]}{mod ? ` (${mod > 0 ? '+' : ''}${mod})` : ''}</small>
              </button>
            ))}
          </div>
        </>
      );
      break;
    }
    case 'removeSuper': {
      const list = s.players.flatMap((q) => liveSupers(q).map((v) => ({ q, v })));
      form = (
        <>
          <label className="field-label">Choose a super virus</label>
          <div className="seg">
            {list.length === 0 && <span>No super virus in play.</span>}
            {list.map(({ q, v }) => (
              <button key={v.id} className={`btn ${args.superId === v.id ? 'on' : ''}`} onClick={() => set({ targetPlayer: q.id, superId: v.id })}>
                ★ {q.id === me ? 'yours' : q.name} ({v.location})
              </button>
            ))}
          </div>
        </>
      );
      break;
    }
    case 'takeover': {
      const tk = args.takeover ?? {};
      const sum = Object.values(tk).reduce((a, b) => a + b, 0);
      form = (
        <>
          <label className="field-label">Name 4 viruses in total ({sum}/4)</label>
          {others.map((q) => (
            <div key={q.id} style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', margin: '3px 0' }}>
              <span style={{ color: q.color, fontWeight: 700 }}>{q.name}</span>
              <Stepper value={tk[q.id] ?? 0} min={0} max={(tk[q.id] ?? 0) + 4 - sum} onChange={(v) => set({ takeover: { ...tk, [q.id]: v } })} />
            </div>
          ))}
        </>
      );
      break;
    }
    case 'resistance':
      form = (
        <>
          <label className="field-label">Resistance against negative actions on…</label>
          <div className="seg">
            {(Object.keys(RESISTANCE_COST) as ResistanceType[]).map((t) => (
              <button key={t} className={`btn ${args.resistanceType === t ? 'on' : ''}`} onClick={() => set({ resistanceType: t })}>
                {t === 'house' ? 'Viruses in house' : t === 'infected' ? 'Infected T-cells' : 'Latent T-cells'}
                <small>{RESISTANCE_COST[t].mutation}ⓜ + {RESISTANCE_COST[t].viruses} viruses</small>
              </button>
            ))}
          </div>
        </>
      );
      break;
    case 'protection':
      form = (
        <>
          <p style={{ fontSize: 12, color: 'var(--ink-soft)' }}>Protection is also offered automatically when someone plays a card. Here you can nullify a card that is already active:</p>
          <div className="seg">
            {s.active.length === 0 && <span>No active cards.</span>}
            {s.active.map((ac: ActiveCard) => (
              <button key={ac.card.id} className={`btn ${args.activeCardId === ac.card.id ? 'on' : ''}`} onClick={() => set({ activeCardId: ac.card.id })}>
                {CARD_DEFS[ac.card.kind].title}<small>{ac.holder === me ? 'on you' : `on ${s.players[ac.holder].name}`}</small>
              </button>
            ))}
          </div>
        </>
      );
      break;
    default:
  }

  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal card-modal" onClick={(e) => e.stopPropagation()}>
        <button className="close" onClick={onClose}>×</button>
        <CardView kind={card.kind} />
        {form}
        <div className="error" style={{ marginTop: 8 }}>{error}</div>
        <button className="btn primary" style={{ width: '100%' }} disabled={!!error} onClick={() => onPlay(args)}>Play card</button>
      </div>
    </div>
  );
}
