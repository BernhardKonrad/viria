// Test helper: what the neural bots think – their options with estimated win chances.
import type { Action, GameState, PlayerId } from '../engine/types';
import { initial } from './Sym';
import { aktionLabel, forward, isCoreDecision, legalMask, observe, stufeOf, toAction, type MLPWeights } from '../engine/rl';

/**
 * Win chance from a Q-value. In training the winner gets +1 and everyone else −1/(n−1), so
 * Q ≈ p·1 + (1−p)·(−1/(n−1))  ⇒  p ≈ ((n−1)·Q + 1) / n. Approximate: training discounts future rewards.
 */
export function winChance(q: number, n: number): number {
  return Math.max(0, Math.min(1, ((n - 1) * q + 1) / n));
}

/** p: win chance (value network, art 'werte') or how likely the bot plays this option (policy network, art 'politik') */
export interface Option { idx: number; label: string; q: number; p: number }
/** One decision as the network sees it: all legal options, best first. */
export interface Thought { pid: PlayerId; options: Option[]; art: 'werte' | 'politik' }

/** Win chance of `pid` now according to a critic V(s) (PPO value network, one output). */
export function kritikerChance(k: MLPWeights, s: GameState, pid: PlayerId): number {
  return winChance(forward(k, observe(s, pid, stufeOf(k)))[0], s.players.length);
}

/**
 * The network's view of the decision `pid` has to make now (null if it is not a decision of the network).
 * politik: the network is a policy (PPO) – its outputs are preferences, shown as the probability of each option.
 */
export function think(w: MLPWeights, s: GameState, pid: PlayerId, politik = false): Thought | null {
  const stufe = stufeOf(w);
  if (!isCoreDecision(s, pid, stufe)) return null;
  let mask: Uint8Array;
  try { mask = legalMask(s, pid, stufe); } catch { return null; }
  const q = forward(w, observe(s, pid, stufe));
  const n = s.players.length;
  const erlaubt = [...mask.keys()].filter((i) => mask[i]).sort((a, b) => q[b] - q[a]);
  if (!erlaubt.length) return null;
  if (politik) {   // softmax over the legal options = the probability the bot would play each one
    const top = q[erlaubt[0]];
    const e = erlaubt.map((i) => Math.exp(q[i] - top));
    const z = e.reduce((a, b) => a + b, 0);
    return { pid, art: 'politik', options: erlaubt.map((i, k) => ({ idx: i, label: aktionLabel(s, pid, i), q: q[i], p: e[k] / z })) };
  }
  return { pid, art: 'werte', options: erlaubt.map((i) => ({ idx: i, label: aktionLabel(s, pid, i), q: q[i], p: winChance(q[i], n) })) };
}

/** The option that corresponds to an action the player actually took (if the network knows it). */
export function matchOption(s: GameState, t: Thought, a: Action): Option | undefined {
  const key = stableKey(a);
  return t.options.find((o) => stableKey(toAction(s, t.pid, o.idx)) === key);
}

/**
 * Like matchOption, but for moves the network only knows in coarse steps (mutation splits, bids)
 * falls back to the nearest option of the same kind. `approx` tells whether it was not exact.
 */
export function matchNearest(s: GameState, t: Thought, a: Action): { o?: Option; approx: boolean } {
  const exakt = matchOption(s, t, a);
  if (exakt) return { o: exakt, approx: false };
  let best: Option | undefined, dist = Infinity;
  for (const o of t.options) {
    const b = toAction(s, t.pid, o.idx);
    let d = Infinity;
    if (a.type === 'placeMutation' && b?.type === 'placeMutation') {
      d = (['attack', 'transition', 'production', 'transmission'] as const).reduce((x, k) => x + Math.abs(a.alloc[k] - b.alloc[k]), 0);
    } else if (a.type === 'bid' && b?.type === 'bid') d = Math.abs(a.amount - b.amount);
    if (d < dist) { dist = d; best = o; }
  }
  return { o: best, approx: !!best };
}

/** JSON with sorted keys, so the same action from the UI and from the network compares equal. */
function stableKey(x: unknown): string {
  return JSON.stringify(x, (_k, v) => (v && typeof v === 'object' && !Array.isArray(v)
    ? Object.fromEntries(Object.entries(v).sort(([a], [b]) => a.localeCompare(b)))
    : v));
}

export const pctText = (p: number) => `${Math.round(p * 100)}%`;

/** Options as bars: the length is the win chance, the chosen/best option is bold. */
export function OptionBars({ options, max = 3, mark, art = 'werte' }: { options: Option[]; max?: number; mark?: number; art?: Thought['art'] }) {
  const best = options[0];
  return (
    <div className="obars">
      {options.slice(0, max).map((o) => (
        <div key={o.idx} className={`obar ${o.idx === (mark ?? best.idx) ? 'best' : ''}`}>
          <span className="ol">{o.label}</span>
          <span className="ot"><span style={{ width: pctText(o.p) }} /></span>
          <span className="op">{pctText(o.p)}</span>
        </div>
      ))}
      {art === 'werte' && options.length > 1 && options[0].p - options[1].p < 0.02 && <small className="close">close call</small>}
    </div>
  );
}

/**
 * The thoughts panel: on my decision a tip "what would the bot do" (opened on request, so it does not
 * spoil), otherwise the bot's last decision; below, how my last move compares and how the opponents
 * rated it (their estimate before my move → at their next decision).
 */
export function ThoughtPanel({ s, me, hasBrain, gedanke, tipp, tippOffen, onTipp, vergleich, meinungen, meineChance, inline = false }: {
  s: GameState; me: PlayerId; hasBrain: boolean; inline?: boolean;
  gedanke: (Thought & { vorher: boolean; gewaehlt?: number }) | null;
  tipp: Thought | null; tippOffen: boolean; onTipp: () => void;
  vergleich: { best: Option; mine?: Option; art: Thought['art'] } | null;
  /** my win chance now (strongest bot's estimate), if known */
  meineChance?: number;
  /** win chances of all players before and after my last move, in whole percent (each adds up to 100) */
  meinungen: { pid: PlayerId; vorher: number; nachher: number }[];
}) {
  if (!hasBrain) return <div className={`gedanke ${inline ? 'inline' : ''}`}>🧠 Bot thoughts need a neural opponent (Medium or Hard).</div>;
  const name = (pid: PlayerId) => <b style={{ color: s.players[pid].color }}>{pid === me ? 'You' : s.players[pid].name}</b>;
  return (
    <div className={`gedanke ${inline ? 'inline' : ''}`}>
      {tipp ? (
        tippOffen
          ? <><div className="gh">🧠 The bot in your place{tipp.art === 'politik' ? ' would play (how likely)' : ' (win chance after each move)'}:</div><OptionBars options={tipp.options} art={tipp.art} /></>
          : <button className="btn ghost tipp" onClick={onTipp}>🧠 What would the bot do?{meineChance !== undefined && <small> (your chance now ≈ {pctText(meineChance)})</small>}</button>
      ) : gedanke ? (
        <><div className="gh">{name(gedanke.pid)} {gedanke.vorher ? 'is weighing…' : 'weighed:'}<small> {gedanke.art === 'politik' ? 'how likely it plays each move' : 'win chance after each move'}</small></div>
          <OptionBars options={gedanke.options} mark={gedanke.gewaehlt} art={gedanke.art} /></>
      ) : <div className="gh">🧠 Waiting for the next bot decision…</div>}
      {vergleich && (
        <div className="vgl">
          Your last move: {vergleich.mine ? <><b>{vergleich.mine.label}</b> {pctText(vergleich.mine.p)}{vergleich.art === 'politik' && <small> (bot would play it)</small>}</> : <i>not one of the bot's options</i>}
          {(() => {
            const m = vergleich.mine, b = vergleich.best;
            if (m && m.idx === b.idx) return <> ✓ same as the bot</>;
            if (vergleich.art === 'werte' && m && b.p - m.p < 0.005) return <> ✓ as good as the bot's pick ({b.label})</>;
            return <> · bot: <b>{b.label}</b> {pctText(b.p)}</>;
          })()}
        </div>
      )}
      {meinungen.length > 0 && (
        <div className="vgl">
          Win chances after your move:{' '}
          {meinungen.map((m) => (
            <span key={m.pid} className="meinung">
              <span className="ptag" style={{ background: s.players[m.pid].color }}>{initial(s.players[m.pid].name)}</span>
              {m.vorher}→{m.nachher}%
              <span className={m.nachher < m.vorher ? 'down' : m.nachher > m.vorher ? 'up' : ''}>{m.nachher < m.vorher ? '▼' : m.nachher > m.vorher ? '▲' : '='}</span>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
