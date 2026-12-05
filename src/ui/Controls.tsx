import { useEffect, useState } from 'react';
import { DirectorIcon } from './Sym';
import type { Action, GameState, MutationAlloc, PhaseName, PlayerId } from '../engine/types';
import { BUBBLES } from '../engine/types';
import {
  ATTACK_NEED, LYMPH_NEED, PHASE_LABEL, attackModifier, canApply, canBuildSuper, effectiveBid, hasActive,
  liveSupers, mutTotal, phaseBlocked, productionModifier, superCost, waitingOn,
} from '../engine/engine';

const pct = (need: number, mod: number) => `${Math.round(Math.max(0, Math.min(1, (21 - (need - mod)) / 20)) * 100)}%`;
const sign = (n: number) => (n >= 0 ? `+${n}` : `${n}`);

export function Stepper({ value, min, max, onChange }: { value: number; min: number; max: number; onChange: (v: number) => void }) {
  return (
    <div className="stepper">
      <button className="btn" disabled={value <= min} onClick={() => onChange(value - 1)}>−</button>
      <span className="val">{value}</span>
      <button className="btn" disabled={value >= max} onClick={() => onChange(value + 1)}>+</button>
    </div>
  );
}

const PHASE_HELP: Record<PhaseName, string> = {
  attack: 'infect T-cells', transition: 'infected → productive / latent', production: 'productive cells make viruses',
  transmission: 'auction for a victory point', superVirus: 'build a super virus',
};

export function Controls({ s, me, act }: { s: GameState; me: PlayerId; act: (a: Action) => void }) {
  const st = s.step;
  const p = s.players[me];
  const waiting = waitingOn(s);
  const myTurn = waiting.includes(me);
  const can = (a: Action) => canApply(s, me, a);
  const B = ({ a, children, cls = '' }: { a: Action; children: React.ReactNode; cls?: string }) => (
    <button className={`btn ${cls}`} disabled={!can(a)} onClick={() => act(a)}>{children}</button>
  );

  if (st.t === 'gameOver') return <p className="prompt">The game is over.</p>;

  if (st.t === 'chooseTransitionNumber' && myTurn) return <ChooseTransitionNumber act={act} />;

  if (st.t === 'placeMutation' && myTurn) return <PlaceMutation s={s} me={me} act={act} />;

  if (st.t === 'cardWindow') {
    const d = s.players[s.director];
    if (s.director === me) {
      const phases: PhaseName[] = ['attack', 'transition', 'production', 'transmission', 'superVirus'];
      return (
        <div>
          <p className="prompt">You are the director <DirectorIcon size={20} /><small>Play personal cards first if you like, then choose the phase. You get the director bonus.</small></p>
          <div className="phase-grid">
            {phases.map((ph) => (
              <button key={ph} className="btn" disabled={phaseBlocked(s, ph)} onClick={() => act({ type: 'choosePhase', phase: ph })}>
                {PHASE_LABEL[ph]}<small>{phaseBlocked(s, ph) ? 'blocked' : PHASE_HELP[ph]}</small>
              </button>
            ))}
          </div>
        </div>
      );
    }
    const ready = st.humanReady.includes(me);
    return (
      <div>
        <p className="prompt">{d.name} is the director.<small>{ready ? `Waiting for ${d.name} to choose a phase…` : 'You may play personal cards now (tap a card). Tap Done when finished.'}</small></p>
        {!ready && <button className="btn primary" onClick={() => act({ type: 'pass' })}>Done</button>}
      </div>
    );
  }

  if (st.t === 'directorBonusOffer' && myTurn) {
    return (
      <div>
        <p className="prompt">Use a Director's Bonus token?<small>You get the director bonus in this {PHASE_LABEL[st.phase]} phase.</small></p>
        <div className="btn-row">
          <button className="btn primary" onClick={() => act({ type: 'useDirectorBonus', use: true })}>Yes</button>
          <button className="btn" onClick={() => act({ type: 'useDirectorBonus', use: false })}>No</button>
        </div>
      </div>
    );
  }

  if (st.t === 'phaseTurn' && myTurn) {
    const dir = me === s.director || st.bonusUsers.includes(me);
    const head = (t: string, sub?: React.ReactNode) => (
      <p className="prompt">{t}<small>{sub ?? <>Actions left: {st.actionsLeft}{dir && <> · director bonus active <DirectorIcon size={14} /></>}</>}</small></p>
    );
    const supers = (loc: 'front' | 'infected' | 'productive') => liveSupers(p).filter((v) => v.location === loc).length;
    switch (st.phase) {
      case 'attack': {
        const mod = attackModifier(s, me, { director: dir });
        const lmod = attackModifier(s, me, { director: false });
        const rti = hasActive(s, 'rti');
        return (
          <div>
            {head('Attack!')}
            <div className="btn-row">
              {([1, 3, 6, 10] as const).map((n) => (
                <B key={n} a={{ type: 'attackDirect', size: n }}>{n} {n === 1 ? 'virus' : 'viruses'}<small>need {ATTACK_NEED[n]} ({sign(mod)}) · {pct(ATTACK_NEED[n], mod)}</small></B>
              ))}
            </div>
            <div className="btn-row" style={{ marginTop: 6 }}>
              {p.dcLymph >= 2 && <B a={{ type: 'attackLymph' }}>Attack from lymph node<small>{Math.floor(p.dcLymph / 2)}× need {LYMPH_NEED} · {pct(LYMPH_NEED, lmod)}{st.actionsUsed === 0 ? ' · free' : ''}</small></B>}
              {!rti && <B a={{ type: 'loadDC', amount: 4 }}>Load DC 4</B>}
              {!rti && <B a={{ type: 'loadDC', amount: 8 }}>Load DC 8</B>}
              {!rti && dir && <B a={{ type: 'loadDC', amount: 12 }}>Load DC 12</B>}
              {!rti && p.dcBlood > 0 && <B a={{ type: 'moveDC' }}>Move DC<small>{Math.floor(p.dcBlood / 2) + (dir ? 2 : 0)} → lymph node</small></B>}
              {supers('front') > 0 && <B a={{ type: 'moveSuper' }}>Super virus → infected</B>}
              <B a={{ type: 'endTurn' }} cls="ghost">End turn</B>
            </div>
          </div>
        );
      }
      case 'transition': {
        const pr = st.pendingRoll;
        if (pr) {
          return (
            <div>
              {head(`You rolled ${pr.roll}`, pr.options.length === 2 ? 'Free choice!' : `Your transition number is ${p.transitionNumber}.`)}
              <div className="btn-row">
                {pr.options.map((o) => <button key={o} className="btn primary" onClick={() => act({ type: 'transitionChoose', to: o })}>→ {o}</button>)}
                {dir && !pr.rerolled && <button className="btn" onClick={() => act({ type: 'transitionReroll' })}>Roll again <DirectorIcon size={16} /></button>}
              </div>
            </div>
          );
        }
        const mp = p.mutation.transition;
        return (
          <div>
            {head('Transition', `Number ${p.transitionNumber}${mp ? `, free choice ${p.transitionNumber - mp}–${p.transitionNumber + mp}` : ''} · actions left ${st.actionsLeft}`)}
            <div className="btn-row">
              <B a={{ type: 'transitionRoll' }} cls="primary">Roll for an infected cell</B>
              {supers('infected') > 0 && <B a={{ type: 'moveSuper' }}>Super virus → productive</B>}
              <B a={{ type: 'endTurn' }} cls="ghost">End turn</B>
            </div>
          </div>
        );
      }
      case 'production': {
        const mod = productionModifier(s, me);
        return (
          <div>
            {head('Production', <>Dice {sign(mod)}{dir && <> · best of 2 <DirectorIcon size={14} /></>} · actions left {st.actionsLeft}</>)}
            <div className="btn-row">
              <B a={{ type: 'produce' }} cls="primary">Produce viruses</B>
              {dir && <B a={{ type: 'focusMutation' }}>Focus on mutation<small>+3ⓜ, +1 virus</small></B>}
              {supers('productive') > 0 && <B a={{ type: 'moveSuper' }}>Super virus → front</B>}
              <B a={{ type: 'endTurn' }} cls="ghost">End turn</B>
            </div>
          </div>
        );
      }
      case 'superVirus': {
        const c = superCost(s, me);
        return (
          <div>
            {head('Build a super virus?', `Costs ${c.viruses} viruses + ${c.mutation} mutation points.`)}
            <div className="btn-row">
              <button className="btn primary" disabled={!canBuildSuper(s, me)} onClick={() => act({ type: 'buildSuper', build: true })}>Build ★</button>
              <button className="btn" onClick={() => act({ type: 'buildSuper', build: false })}>Skip</button>
            </div>
          </div>
        );
      }
    }
  }

  if (st.t === 'transmission' && myTurn) return <Bid s={s} me={me} act={act} />;

  const names = waiting.filter((id) => id !== me).map((id) => s.players[id].name);
  return <p className="prompt" style={{ color: 'var(--ink-soft)' }}>{names.length ? `${names.join(', ')} ${names.length > 1 ? 'are' : 'is'} thinking…` : '…'}</p>;
}

function ChooseTransitionNumber({ act }: { act: (a: Action) => void }) {
  const [n, setN] = useState(10);
  return (
    <div>
      <p className="prompt">Choose your transition number<small>Higher → infected cells become productive more easily; lower → more latent cells (victory points).</small></p>
      <div className="tnum-pick">
        <button className="btn" disabled={n <= 1} onClick={() => setN(n - 1)}>−</button>
        <input type="range" min={1} max={20} value={n} onChange={(e) => setN(Number(e.target.value))} aria-label="Transition number" />
        <button className="btn" disabled={n >= 20} onClick={() => setN(n + 1)}>+</button>
        <span className="val">{n}</span>
      </div>
      <div className="sticky-foot">
        <button className="btn primary" style={{ width: '100%' }} onClick={() => act({ type: 'chooseTransitionNumber', n })}>Take {n}</button>
      </div>
    </div>
  );
}

function PlaceMutation({ s, me, act }: { s: GameState; me: PlayerId; act: (a: Action) => void }) {
  const p = s.players[me];
  const total = mutTotal(p);
  const [alloc, setAlloc] = useState<MutationAlloc>({ ...p.mutation });
  useEffect(() => {
    // put new points on production by default
    const a = { ...p.mutation };
    a.production += p.mutationPending;
    setAlloc(a);
  }, [p.mutationPending, p.mutation]);
  const sum = BUBBLES.reduce((x, b) => x + alloc[b], 0);
  return (
    <div>
      <p className="prompt">Place your {total} mutation points<small>They boost a phase until you move them again (after your next production).</small></p>
      {BUBBLES.map((b) => (
        <div key={b} className="mut-row">
          <span>{b[0].toUpperCase() + b.slice(1)} <small style={{ color: 'var(--ink-soft)' }}>{b === 'production' ? '+2 each' : b === 'transition' ? '±1 each' : '+1 each'}</small></span>
          <StepperInline v={alloc[b]} onChange={(v) => setAlloc({ ...alloc, [b]: v })} max={alloc[b] + total - sum} />
        </div>
      ))}
      <div className="sticky-foot">
        <button className="btn primary" style={{ width: '100%' }} disabled={sum !== total} onClick={() => act({ type: 'placeMutation', alloc })}>
          {sum === total ? 'Confirm' : `${total - sum} left to place`}
        </button>
      </div>
    </div>
  );
}
function StepperInline({ v, onChange, max }: { v: number; onChange: (v: number) => void; max: number }) {
  return <Stepper value={v} min={0} max={max} onChange={onChange} />;
}

function Bid({ s, me, act }: { s: GameState; me: PlayerId; act: (a: Action) => void }) {
  const st = s.step;
  const p = s.players[me];
  const [amount, setAmount] = useState(0);
  if (st.t !== 'transmission') return null;
  if (st.stage === 'secondOffer') {
    return (
      <div>
        <p className="prompt">You did not win. Call a second auction?</p>
        <div className="btn-row">
          <button className="btn primary" onClick={() => act({ type: 'secondAuction', yes: true })}>Second auction</button>
          <button className="btn" onClick={() => act({ type: 'secondAuction', yes: false })}>No</button>
        </div>
      </div>
    );
  }
  const isDir = st.stage === 'directorBid';
  const others = s.players.filter((q) => q.id !== me);
  return (
    <div>
      <p className="prompt">{isDir ? 'Your bid as director' : 'Secret bid'}<small>{isDir ? 'You know the other bids:' : 'Hide viruses in your hand… Each mutation point on transmission adds +1 (if you bid ≥1).'}</small></p>
      {isDir && (
        <div className="stats" style={{ marginBottom: 6 }}>
          {others.map((q) => <span key={q.id}><b style={{ color: q.color }}>{q.name}</b> {st.bids[q.id] ?? 0} (={effectiveBid(s, q.id, st.bids[q.id] ?? 0)})</span>)}
        </div>
      )}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <Stepper value={amount} min={0} max={p.house} onChange={setAmount} />
        <span style={{ color: 'var(--ink-soft)' }}>= {effectiveBid(s, me, amount)} · house {p.house}</span>
      </div>
      <button className="btn primary" style={{ width: '100%', marginTop: 6 }} onClick={() => { act({ type: 'bid', amount }); setAmount(0); }}>
        {amount ? `Bid ${amount}` : 'Bid nothing'}
      </button>
    </div>
  );
}
