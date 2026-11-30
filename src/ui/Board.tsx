import type { GameState, PlayerId } from '../engine/types';
import { hasActive, hatDendriten, hatTransmission, liveSupers } from '../engine/engine';

export type FieldKey =
  | 'dcb' | 'dcl' | 'infected' | 'prod' | 'latent' | 'transmitted' | 'superv'
  | 'attack' | 'transition' | 'production' | 'transmission';

export const HINTS: Record<FieldKey, { title: string; text: string }> = {
  dcb: { title: 'Dendritic cells in blood', text: 'Attack phase: load 4 or 8 viruses from your house onto a dendritic cell (director: 12). Another action moves the cell: half of the viruses (rounded down) reach the lymph node, the rest return to your house. The director gets +2 extra into the lymph node.' },
  dcl: { title: 'Dendritic cells in lymph node', text: 'Attack phase: attack with all viruses here, two at a time — each pair infects a T-cell on 8 or more. Mutation points count, the director bonus does not. If it is your first action, it is free. An odd virus stays here.' },
  infected: { title: 'Infected T-cells', text: 'Freshly infected cells. In the transition phase each one becomes productive or latent, decided by your transition number.' },
  prod: { title: 'Productive T-cells', text: 'In the production phase a productive cell produces 0–10 new viruses for your house, gives you +1 mutation point — and dies.' },
  latent: { title: 'Latent T-cells', text: 'Sleeping cells, hidden from drugs. Every latent T-cell is worth 1 victory point.' },
  transmitted: { title: 'Transmitted viruses', text: 'Viruses that reached a new host via the transmission auction. Each is worth 1 victory point.' },
  superv: { title: 'Super viruses', text: 'Built in the super virus phase: 5 viruses + 4 mutation points (director 3). First one needs 2 victory points, second one 5. Max 2 per player. Each is worth 1 victory point and gives an extra action: in front of you → attack, in the infected cells → transition, in the productive cells → production. Moving it on costs one action.' },
  attack: { title: 'Attack phase', text: 'Attack directly with 1, 3, 6 or 10 viruses from your house: infect a T-cell on 13, 10, 6 or 3+. One virus becomes the infected cell, the others are lost (all are lost on a miss). Director: +3 on the dice. Each mutation point here: +1.' },
  transition: { title: 'Transition phase', text: 'Roll for one infected T-cell: below your transition number it becomes productive, above it becomes latent, exactly on it you choose. Each mutation point here widens the free choice by ±1. Director: may roll a second time.' },
  production: { title: 'Production phase', text: 'One productive T-cell produces viruses according to the table, then dies; you gain +1 mutation point and may re-place all your mutation points at the end of the phase. Each mutation point here: +2. Director: best of two rolls, or "focus on mutation": +3 mutation points, +1 virus only.' },
  transmission: { title: 'Transmission phase', text: 'Everyone except the director secretly bids viruses from their house; then the director bids, knowing the others. Highest bid wins (ties: all tied win) — one virus becomes a transmitted virus (+1 VP), the rest of the bid is lost. Losers keep their viruses. Each mutation point here: +1 to your bid (if you bid at least 1). A director who did not win may call a second auction.' },
};

const ART: Partial<Record<FieldKey, string>> = {
  dcb: 'img/dendritic.webp', dcl: 'img/dendritic_lymph.webp', infected: 'img/infected.webp',
  prod: 'img/productive.webp', latent: 'img/latent.webp', transmitted: 'img/transmission.webp',
  superv: 'img/supervirus_icon.webp',
};

function Tokens({ s, get, supers }: { s: GameState; get: (pid: PlayerId) => number; supers?: (pid: PlayerId) => number }) {
  return (
    <div className="tokens">
      {s.players.map((p) => {
        const n = get(p.id);
        const sv = supers?.(p.id) ?? 0;
        return (
          <span key={p.id} style={{ display: 'contents' }}>
            {n > 0 && <span key={`${p.id}-${n}`} className="token pop" style={{ background: p.color }} title={p.name}>{n}</span>}
            {sv > 0 && <span key={`sv${p.id}-${sv}`} className="token sv pop" style={{ background: p.color }} title={`${p.name}: super virus`}>★{sv > 1 ? sv : ''}</span>}
          </span>
        );
      })}
    </div>
  );
}

function Bubbles({ s, bubble }: { s: GameState; bubble: 'attack' | 'transition' | 'production' | 'transmission' }) {
  return (
    <div className="bubbles">
      {s.players.map((p) => (
        <span key={p.id} className={`bubble ${p.mutation[bubble] ? '' : 'zero'}`} style={{ background: p.color }} title={`${p.name}: ${p.mutation[bubble]} mutation points`}>
          {p.mutation[bubble]}
        </span>
      ))}
    </div>
  );
}

export function Board({ s, onHint }: { s: GameState; onHint: (k: FieldKey) => void }) {
  const current = s.step.t === 'phaseTurn' ? s.step.phase : s.step.t === 'transmission' ? 'transmission' : null;
  const supersAt = (loc: 'front' | 'infected' | 'productive') => (pid: PlayerId) =>
    liveSupers(s.players[pid]).filter((v) => v.location === loc).length;

  const aus = (k: FieldKey) => ((k === 'dcb' || k === 'dcl') && !hatDendriten(s)) || (k === 'transmitted' && !hatTransmission(s));
  const field = (k: FieldKey, area: string, title: string, children?: React.ReactNode, big = false) => (
    <div className={`field ${big ? 'big' : ''} ${aus(k) ? 'aus' : ''}`} style={{ gridArea: area }} onClick={() => onHint(k)}>
      {ART[k] && <div className="art" style={{ backgroundImage: `url(${ART[k]})` }} />}
      <h3>{title}</h3>
      {children}
    </div>
  );
  const panel = (k: FieldKey, area: string, title: string, children: React.ReactNode, blocked?: string) => (
    <div
      className={`field panel ${current === k ? 'chosen' : ''} ${blocked ? 'blocked' : ''}`}
      data-block={blocked}
      style={{ gridArea: area }}
      onClick={() => onHint(k)}
    >
      <h3>{title}</h3>
      {children}
    </div>
  );

  return (
    <div className="board">
      {field('dcb', 'dcb', 'Dendritic cells in blood', <Tokens s={s} get={(i) => s.players[i].dcBlood} />)}
      {panel('attack', 'attack', 'Attack',
        <>
          <div className="rules"><b>1·3·6·10</b> viruses → <b>13·10·6·3+</b><br />🎬 +3 · ⓜ +1{hatDendriten(s) ? ' · or use dendritic cells' : ''}</div>
          <Bubbles s={s} bubble="attack" />
        </>, hasActive(s, 'rti') ? 'Reverse-Transcriptase Inhibitor: −5' : undefined)}
      {field('prod', 'prod', 'Productive T-Cells',
        <Tokens s={s} get={(i) => s.players[i].productive} supers={supersAt('productive')} />, true)}
      {panel('production', 'production', 'Production',
        <>
          <div className="prodtable">
            <span>roll</span><span>viruses</span>
            <span>≤0</span><span>0</span><span>1–3</span><span>4</span><span>4–6</span><span>5</span><span>7–9</span><span>6</span>
            <span>10–12</span><span>7</span><span>13–15</span><span>8</span><span>16–18</span><span>9</span><span>≥19</span><span>10</span>
          </div>
          <div className="rules">🎬 best of 2 · ⓜ +2</div>
          <Bubbles s={s} bubble="production" />
        </>, hasActive(s, 'protease') ? 'Protease Inhibitor: −10' : undefined)}
      {field('dcl', 'dcl', 'Dendritic cells in lymph node',
        <><div className="rules" style={{ position: 'relative', padding: '0 7px', fontSize: 11 }}>attack with 2 → infect on 8+</div>
          <Tokens s={s} get={(i) => s.players[i].dcLymph} /></>)}
      {field('infected', 'infected', 'Infected T-Cells',
        <Tokens s={s} get={(i) => s.players[i].infected} supers={supersAt('infected')} />, true)}
      {panel('transition', 'transition', 'Transition',
        <>
          <div className="tnums">
            {s.players.map((p) => (
              <div key={p.id} className="tnum" style={{ background: p.color }} title={`${p.name}'s transition number`}>{p.transitionNumber || '?'}</div>
            ))}
          </div>
          <div className="rules">&lt; productive · &gt; latent · 🎬 reroll · ⓜ ±1</div>
          <Bubbles s={s} bubble="transition" />
        </>)}
      {panel('transmission', 'transmission', 'Transmission',
        <>
          <div className="rules">secret auction to transmit 1 virus<br />🎬 bids last · ⓜ +1 on bid</div>
          <Bubbles s={s} bubble="transmission" />
        </>, !hatTransmission(s) ? 'not in Basic 2011' : hasActive(s, 'prep') ? 'Pre-Exposure Prophylaxis' : undefined)}
      {field('transmitted', 'transmitted', 'Transmitted Viruses', <Tokens s={s} get={(i) => s.players[i].transmitted} />)}
      {field('latent', 'latent', 'Latent T-Cells', <Tokens s={s} get={(i) => s.players[i].latent} />, true)}
      {field('superv', 'superv', 'Super Viruses',
        <><div className="rules" style={{ position: 'relative', padding: '0 7px', fontSize: 11 }}>5 viruses + 4ⓜ (🎬 3ⓜ)</div>
          <Tokens s={s} get={() => 0} supers={supersAt('front')} /></>)}
    </div>
  );
}
