import type { Sym, SymIcon } from '../engine/types';

/** Drawings from the original board, used as icons. */
const IMG: Partial<Record<SymIcon, string>> = {
  virus: 'img/virus_icon.webp', infected: 'img/infected.webp', productive: 'img/productive.webp',
  latent: 'img/latent.webp', transmitted: 'img/transmission.webp', super: 'img/supervirus_icon.webp',
  mutation: 'img/mutation_icon.webp', dc: 'img/dendritic.webp', lymph: 'img/dendritic_lymph.webp',
  director: 'img/director_icon.webp',
};
const GLYPH: Partial<Record<SymIcon, string>> = { card: '🃏', treatment: '💊', ok: '✓', fail: '✗', win: '🏆' };
export const ICON_NAME: Record<SymIcon, string> = {
  virus: 'viruses', infected: 'infected T-cell', productive: 'productive T-cell', latent: 'latent T-cell',
  transmitted: 'transmitted virus', super: 'super virus', mutation: 'mutation points', dc: 'dendritic cell',
  lymph: 'lymph node', director: 'director', card: 'personal card', treatment: 'treatment', die: 'd20',
  ok: 'success', fail: 'fails', win: 'wins',
};

/** A small d20 with the rolled number. */
function Die({ n, color }: { n: number | string; color?: string }) {
  return (
    <svg className="sym-die" viewBox="0 0 64 64" aria-label={`rolls ${n}`}>
      <polygon points="32,2 60,18 60,46 32,62 4,46 4,18" fill="#fffdf8" stroke={color ?? 'var(--ink)'} strokeWidth="5" strokeLinejoin="round" />
      <text x="32" y="43" textAnchor="middle" fontSize="30" fontWeight="800" fill={color ?? 'var(--ink)'}>{n}</text>
    </svg>
  );
}

export function SymIconView({ i, n, color }: { i: SymIcon; n?: number | string; color?: string }) {
  if (i === 'die') return <Die n={n ?? '?'} color={color} />;
  const img = IMG[i];
  return (
    <span className={`sym sym-${i}`} title={ICON_NAME[i]}>
      {img ? <img src={img} alt={ICON_NAME[i]} /> : <span className="glyph">{GLYPH[i]}</span>}
      {n !== undefined && <b>{n}</b>}
    </span>
  );
}

/** A log event as a line of icons. `skipDice`: the dice are shown elsewhere (dice overlay). */
export function SymLine({ sym, color, skipDice = false }: { sym: Sym[]; color?: string; skipDice?: boolean }) {
  return (
    <span className="symline">
      {sym.map((x, k) =>
        typeof x === 'string'
          ? <span key={k} className="symtext">{x}</span>
          : skipDice && x.i === 'die' ? null : <SymIconView key={k} i={x.i} n={x.n} color={color} />)}
    </span>
  );
}

/** The director: always the drawing from the original board. */
export function DirectorIcon({ size = 18 }: { size?: number }) {
  return <img className="dir-ico" src="img/director_icon.webp" alt="director" title="director" style={{ width: size, height: size }} />;
}

/** Short tag for a player: last word's first letter ("Clade B" → B, "Isabell" → I). */
export const initial = (name: string) => (name.trim().split(/\s+/).at(-1) ?? '?').charAt(0).toUpperCase();
