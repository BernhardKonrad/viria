import { useEffect, useState } from 'react';
import type { Action, Card, GameState, MutationAlloc, PhaseName, PlayerId } from '../engine/types';
import { BUBBLES } from '../engine/types';
import {
  ATTACK_NEED, PHASE_LABEL, attackModifier, canBuildSuper, hatDendriten, hatTransmission, liveSupers, mutTotal,
  phaseBlocked, productionModifier, productionYield, superCost, victoryPoints,
} from '../engine/engine';
import { CARD_DEFS } from '../engine/cards';
import { transitionRange } from './Board';
import { DirectorIcon, SymIconView, initial } from './Sym';
import { Stepper } from './Controls';

// ------------------------------------------------------------------ maths for the previews

/** Chance (0–1) that a d20 + mod reaches `need`. */
const chance = (need: number, mod: number) => Math.max(0, Math.min(1, (21 - (need - mod)) / 20));
const pct = (x: number) => `${Math.round(x * 100)}%`;
/** Expected number of new viruses for one production (best of two rolls for the director). */
function expectedYield(mod: number, bestOfTwo = false): number {
  let sum = 0, n = 0;
  for (let a = 1; a <= 20; a++) {
    if (!bestOfTwo) { sum += productionYield(a + mod); n++; continue; }
    for (let b = 1; b <= 20; b++) { sum += productionYield(Math.max(a, b) + mod); n++; }
  }
  return sum / n;
}
/** Transition odds for a transition number and mutation points on transition. */
function transitionOdds(t: number, mp: number) {
  const lo = Math.max(1, t - mp), hi = Math.min(20, t + mp);
  return { lo, hi, prod: (lo - 1) / 20, free: (hi - lo + 1) / 20, latent: (20 - hi) / 20 };
}

// ------------------------------------------------------------------ mini board

/** The board as a compact table: one row per player – enough to decide without the full board. */
export function MiniBoard({ s, me }: { s: GameState; me: PlayerId }) {
  const dend = hatDendriten(s), trans = hatTransmission(s);
  return (
    <table className="miniboard">
      <thead>
        <tr>
          <th />
          <th title="Viruses in the house (only yours is known)"><SymIconView i="virus" /></th>
          {dend && <th title="Dendritic cells (blood / lymph node)"><SymIconView i="dc" /></th>}
          <th><SymIconView i="infected" /></th>
          <th title="Transition: below productive, above latent, in between free choice">T</th>
          <th><SymIconView i="productive" /></th>
          <th><SymIconView i="latent" /></th>
          {trans && <th><SymIconView i="transmitted" /></th>}
          <th><SymIconView i="super" /></th>
          <th><SymIconView i="mutation" /></th>
          <th>VP</th>
        </tr>
      </thead>
      <tbody>
        {s.players.map((p) => (
          <tr key={p.id} className={p.id === me ? 'mine' : ''}>
            <td><span className="ptag" style={{ background: p.color }}>{initial(p.name)}</span></td>
            <td>{p.id === me ? p.house : '?'}</td>
            {dend && <td>{p.dcBlood}/{p.dcLymph}</td>}
            <td>{p.infected}</td>
            <td className="tr">{transitionRange(p).label}</td>
            <td>{p.productive}</td>
            <td>{p.latent}</td>
            {trans && <td>{p.transmitted}</td>}
            <td>{liveSupers(p).length}</td>
            <td>{mutTotal(p)}</td>
            <td><b>{victoryPoints(s, p.id)}</b></td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// ------------------------------------------------------------------ mutation points

const BUBBLE_LABEL: Record<keyof MutationAlloc, string> = {
  attack: 'Attack', transition: 'Transition', production: 'Production', transmission: 'Transmission',
};

/** Place mutation points with a preview of what each phase is worth now and with the new placement. */
export function MutationDecision({ s, me, act }: { s: GameState; me: PlayerId; act: (a: Action) => void }) {
  const p = s.players[me];
  const total = mutTotal(p);
  const [alloc, setAlloc] = useState<MutationAlloc>({ ...p.mutation });
  useEffect(() => {
    // new points go to production by default
    setAlloc({ ...p.mutation, production: p.mutation.production + p.mutationPending });
  }, [p.mutationPending, p.mutation]);
  const sum = BUBBLES.reduce((x, b) => x + alloc[b], 0);
  const cur = p.mutation;

  const attackBase = attackModifier(s, me, { director: false }) - cur.attack;
  const prodBase = productionModifier(s, me) - 2 * cur.production;
  const attackLine = (mp: number) => ([1, 3, 6, 10] as const).map((n) => pct(chance(ATTACK_NEED[n], attackBase + mp))).join(' · ');
  const tLine = (mp: number) => {
    if (!p.transitionNumber) return '–';
    const o = transitionOdds(p.transitionNumber, mp);
    return `${o.lo === o.hi ? o.lo : `${o.lo}–${o.hi}`} · ↑${pct(o.prod)} · free ${pct(o.free)} · ↓${pct(o.latent)}`;
  };
  const effect: Record<keyof MutationAlloc, { head: string; now: string; next: string }> = {
    attack: { head: 'chance with 1 · 3 · 6 · 10 viruses', now: attackLine(cur.attack), next: attackLine(alloc.attack) },
    transition: { head: 'free-choice range · productive ↑ · latent ↓', now: tLine(cur.transition), next: tLine(alloc.transition) },
    production: {
      head: 'average new viruses per productive cell',
      now: expectedYield(prodBase + 2 * cur.production).toFixed(1), next: expectedYield(prodBase + 2 * alloc.production).toFixed(1),
    },
    transmission: { head: 'bonus on your bid', now: `+${cur.transmission}`, next: `+${alloc.transmission}` },
  };

  return (
    <div className="decision">
      <div className="decision-head">
        <div>
          <h2>Place your {total} mutation points</h2>
          <span className="sub">They stay until your next production. Grey: now · → with the new placement.</span>
        </div>
        <button className="btn primary big" disabled={sum !== total} onClick={() => act({ type: 'placeMutation', alloc })}>
          {sum === total ? 'Confirm' : `${total - sum} left`}
        </button>
      </div>
      <div className="mut-grid">
        {BUBBLES.map((b) => {
          const changed = effect[b].now !== effect[b].next;
          return (
            <div key={b} className={`mut-card ${alloc[b] ? 'on' : ''}`}>
              <div className="mut-top">
                <b>{BUBBLE_LABEL[b]}</b>
                <Stepper value={alloc[b]} min={0} max={alloc[b] + total - sum} onChange={(v) => setAlloc({ ...alloc, [b]: v })} />
              </div>
              <div className="mut-head">{effect[b].head}</div>
              <div className="mut-vals">
                <span className="now">{effect[b].now}</span>
                <span className={`next ${changed ? 'changed' : ''}`}>→ {effect[b].next}</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ director: choose the phase

const PHASES: PhaseName[] = ['attack', 'transition', 'production', 'transmission', 'superVirus'];

/** What a phase would bring you (and the others, as far as it is public). */
function phaseOutlook(s: GameState, me: PlayerId, ph: PhaseName): { you: string; others: string } {
  const p = s.players[me];
  const others = s.players.filter((q) => q.id !== me);
  const sumOthers = (f: (q: typeof p) => number) => others.reduce((n, q) => n + f(q), 0);
  switch (ph) {
    case 'attack': {
      const mod = attackModifier(s, me, { director: true });
      const sizes = ([10, 6, 3, 1] as const).filter((n) => p.house >= n);
      const best = sizes.length ? `${sizes[0]} viruses: ${pct(chance(ATTACK_NEED[sizes[0]], mod))}` : 'no viruses';
      return { you: `${p.house} viruses · ${best}`, others: 'their houses are hidden' };
    }
    case 'transition': {
      const o = transitionOdds(p.transitionNumber, p.mutation.transition);
      return {
        you: p.infected ? `${p.infected} infected · ↑${pct(o.prod)} ↓${pct(o.latent)} + reroll` : 'no infected cells',
        others: `${sumOthers((q) => q.infected)} infected cells`,
      };
    }
    case 'production':
      return {
        you: p.productive ? `${p.productive} productive · Ø ${expectedYield(productionModifier(s, me), true).toFixed(1)} viruses (best of 2)` : 'no productive cells',
        others: `${sumOthers((q) => q.productive)} productive cells`,
      };
    case 'transmission':
      return { you: `${p.house} viruses to bid · you bid last`, others: 'bid secretly first' };
    case 'superVirus': {
      const c = superCost(s, me);
      return {
        you: canBuildSuper(s, me) ? `you can build ★ (${c.viruses} viruses + ${c.mutation} ⓜ)` : `needs ${c.viruses} viruses + ${c.mutation} ⓜ and enough VP`,
        others: 'may build too',
      };
    }
  }
}

function HandRow({ s, me, onCard, playable }: { s: GameState; me: PlayerId; onCard: (c: Card) => void; playable: boolean }) {
  const hand = s.players[me].hand;
  if (!hand.length) return null;
  return (
    <div className="hand-row">
      {hand.map((c) => (
        <button key={c.id} className={`card-tile ${playable ? 'playable' : ''}`} onClick={() => onCard(c)}>
          <b>{CARD_DEFS[c.kind].title}</b>
          <span>{CARD_DEFS[c.kind].text}</span>
        </button>
      ))}
    </div>
  );
}

export function DirectorDecision({ s, me, act, onCard }: { s: GameState; me: PlayerId; act: (a: Action) => void; onCard: (c: Card) => void }) {
  return (
    <div className="decision">
      <div className="decision-head">
        <div>
          <h2>You are the director <DirectorIcon size={24} /> — choose the phase</h2>
          <span className="sub">Everyone plays it; you get the director bonus. Play personal cards first if you like.</span>
        </div>
      </div>
      <div className="phase-cards">
        {PHASES.map((ph) => {
          const blocked = phaseBlocked(s, ph);
          const o = phaseOutlook(s, me, ph);
          return (
            <button key={ph} className="phase-card" disabled={blocked} onClick={() => act({ type: 'choosePhase', phase: ph })}>
              <b>{PHASE_LABEL[ph]}</b>
              {blocked ? <span className="you">blocked</span> : <>
                <span className="you">You: {o.you}</span>
                <span className="others">Others: {o.others}</span>
              </>}
            </button>
          );
        })}
      </div>
      <HandRow s={s} me={me} onCard={onCard} playable />
    </div>
  );
}

// ------------------------------------------------------------------ personal cards while someone else directs

export function CardsDecision({ s, me, act, onCard }: { s: GameState; me: PlayerId; act: (a: Action) => void; onCard: (c: Card) => void }) {
  const d = s.players[s.director];
  return (
    <div className="decision">
      <div className="decision-head">
        <div>
          <h2>Play a personal card?</h2>
          <span className="sub">{d.name} is the director and chooses the phase after you. Tap a card to play it.</span>
        </div>
        <button className="btn primary big" onClick={() => act({ type: 'pass' })}>Done</button>
      </div>
      <HandRow s={s} me={me} onCard={onCard} playable />
    </div>
  );
}
