import type { Sym } from '../engine/types';
import { SymLine } from './Sym';

export function D20({ value, color = '#2b2230' }: { value: number; color?: string }) {
  // flat icosahedron silhouette
  const pts = '32,2 60,18 60,46 32,62 4,46 4,18';
  return (
    <svg className="d20" viewBox="0 0 64 64" aria-label={`d20: ${value}`}>
      <polygon points={pts} fill="#fffdf8" stroke={color} strokeWidth="3" strokeLinejoin="round" />
      <polyline points="32,2 14,40 50,40 32,2" fill="none" stroke={color} strokeWidth="1.2" opacity=".45" />
      <path d="M4,18 L14,40 L4,46 M60,18 L50,40 L60,46 M14,40 L32,62 L50,40" fill="none" stroke={color} strokeWidth="1.2" opacity=".45" />
      <text x="32" y="37" textAnchor="middle" fontSize={value >= 10 ? 17 : 19} fill={color}>{value}</text>
    </svg>
  );
}

export function DiceOverlay({ dice, text, color, sym, who }: { dice: number[]; text: string; color?: string; sym?: Sym[]; who?: string }) {
  const shown = dice.slice(0, 8);
  return (
    <div className="dice-overlay">
      <div className="dice-box">
        <div className="dice-row">{shown.map((d, i) => <D20 key={i} value={d} color={color} />)}</div>
        {sym ? (
          <>
            <div className="dice-sym">{who && <span className="ptag big" style={{ background: color }}>{who}</span>}<SymLine sym={sym} color={color} /></div>
            <div className="dice-text small">{text}</div>
          </>
        ) : <div className="dice-text">{text}</div>}
      </div>
    </div>
  );
}
