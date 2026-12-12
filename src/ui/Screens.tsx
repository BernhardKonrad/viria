import type { Bestaetigen } from './PhaseSummary';
import { useState } from 'react';
import { GIFT } from '../gift';
import { VARIANTEN, type Variante } from '../engine/types';

export const PALETTE = [
  { name: 'Purple', c: '#8e24aa' }, { name: 'Yellow', c: '#d9a400' }, { name: 'Blue', c: '#1f4fd1' },
  { name: 'Grey', c: '#5f5f5f' }, { name: 'Green', c: '#2e7d32' },
];
export const BOT_NAMES = ['Clade B', 'Clade C', 'Clade D', 'Clade A'];

export interface Prefs {
  name: string; color: string; bots: number; targetVP: number; sound: boolean; speed: 'slow' | 'normal' | 'fast';
  botLevel: 'classic' | 'neural'; variante: Variante;
  /** chosen opponent per variant: 'regel' (rule bot) or a model file from models/index.json */
  gegner?: Partial<Record<Variante, string>>;
  /** test helper: show what the bot thinks */
  gedanken?: boolean;
  /** when the game waits for a confirmation (default: after each phase) */
  bestaetigen?: Bestaetigen;
}

/** One selectable opponent for a variant. */
export interface GegnerOption { id: string; label: string; info: string; ok: boolean }
export const DEFAULT_PREFS: Prefs = {
  name: GIFT.playerName, color: GIFT.playerColor, bots: 2, targetVP: 8, sound: true, speed: 'normal',
  botLevel: 'classic', variante: 'original',
};

export const VARIANTEN_INFO: Record<Variante, { titel: string; text: string }> = {
  minimal: { titel: 'Minimal', text: 'No personal cards and no treatments — pure strategy.' },
  basis2011: { titel: 'Basic 2011', text: 'The simplified version from the 2011 manual: no transmission, no dendritic cells.' },
  original: { titel: 'Original', text: 'The full 2011 rules with all 48 cards.' },
};

export function StartScreen({ canContinue, onContinue, onNew, onDedication, onPhotos, onRules, onNotizen, anzahlNotizen }: {
  canContinue: boolean; onContinue: () => void; onNew: () => void; onDedication: () => void; onPhotos: () => void; onRules: () => void;
  onNotizen: () => void; anzahlNotizen: number;
}) {
  return (
    <div className="screen">
      <img className="hero" src="img/supervirus.webp" alt="" />
      <div>
        <h1 className="logo">Viria</h1>
        <p className="tag">A board game about the trade-off of HIV — 2011, now digital.</p>
        <div className="menu">
          {canContinue && <button className="btn primary" onClick={onContinue}>Continue game</button>}
          <button className={`btn ${canContinue ? '' : 'primary'}`} onClick={onNew}>New game</button>
          <button className="btn" onClick={onRules}>How to play</button>
          <button className="btn" onClick={onPhotos}>Photos from 2011</button>
          <button className="btn" onClick={onNotizen}>Notes &amp; game records{anzahlNotizen ? ` (${anzahlNotizen})` : ''}</button>
          <button className="btn ghost" onClick={onDedication}>♥ {GIFT.dedicationTitle}</button>
        </div>
      </div>
    </div>
  );
}

export function Dedication({ onClose }: { onClose: () => void }) {
  return (
    <div className="screen" onClick={onClose}>
      <img className="hero" src="img/virus_icon.webp" alt="" style={{ maxHeight: 200 }} />
      <div className="dedication">
        <h1 className="logo" style={{ fontSize: 40 }}>{GIFT.dedicationTitle}</h1>
        <p>{GIFT.dedication}</p>
        <p style={{ fontSize: 17 }}>{GIFT.signature}</p>
        <button className="btn primary" onClick={onClose}>Let's play</button>
      </div>
    </div>
  );
}

export function Photos({ onClose }: { onClose: () => void }) {
  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal" style={{ maxWidth: 760 }} onClick={(e) => e.stopPropagation()}>
        <button className="close" onClick={onClose}>×</button>
        <h2>The first game, 2011</h2>
        <p>Paper houses for the hidden viruses, a wooden director, cloth bags and a d20.</p>
        <div className="photos">
          {[1, 2, 3].map((i) => <img key={i} src={`img/photo${i}.webp`} alt="" style={{ ['--rot' as string]: `${(i - 2) * 2}deg` }} />)}
        </div>
        <h2 style={{ marginTop: 14 }}>The original board</h2>
        <img src="img/board_original.webp" alt="Original Viria board" style={{ width: '100%', borderRadius: 8, border: '1.5px solid var(--rule)' }} />
      </div>
    </div>
  );
}

export function Setup({ prefs, onStart, onBack, gegnerOptionen }: {
  prefs: Prefs; onStart: (p: Prefs) => void; onBack: () => void; gegnerOptionen: (v: Variante) => GegnerOption[];
}) {
  const [p, setP] = useState<Prefs>({ ...prefs, variante: prefs.variante ?? 'original' });
  const optionen = gegnerOptionen(p.variante);
  const gewaehlt = p.gegner?.[p.variante];
  // default: the strongest trained network of this variant (listed last), otherwise the rule bot
  const aktiv = optionen.find((o) => o.id === gewaehlt && o.ok)?.id ?? optionen.filter((o) => o.ok).at(-1)?.id ?? 'regel';
  const waehle = (id: string) => setP({ ...p, gegner: { ...(p.gegner ?? {}), [p.variante]: id } });
  return (
    <div className="screen" style={{ alignItems: 'flex-start', overflowY: 'auto' }}>
      <div style={{ width: 'min(520px, 100%)' }}>
        <h1 className="logo" style={{ fontSize: 36 }}>New game</h1>
        <label className="field-label">Variant</label>
        <div className="seg">
          {VARIANTEN.map((v) => (
            <button key={v} className={`btn ${p.variante === v ? 'on' : ''}`} onClick={() => setP({ ...p, variante: v })}>
              {VARIANTEN_INFO[v].titel}<small>{VARIANTEN_INFO[v].text}</small>
            </button>
          ))}
        </div>
        <label className="field-label">Your name</label>
        <input className="text-input" value={p.name} maxLength={16} onChange={(e) => setP({ ...p, name: e.target.value })} />
        <label className="field-label">Your virus strain</label>
        <div className="colors">
          {PALETTE.map((c) => (
            <button key={c.c} aria-label={c.name} className={`color-dot ${p.color === c.c ? 'on' : ''}`} style={{ background: c.c }} onClick={() => setP({ ...p, color: c.c })} />
          ))}
        </div>
        <label className="field-label">Computer opponents</label>
        <div className="seg">
          {[1, 2, 3].map((n) => <button key={n} className={`btn ${p.bots === n ? 'on' : ''}`} onClick={() => setP({ ...p, bots: n })}>{n}</button>)}
        </div>
        <label className="field-label">Difficulty</label>
        <div className="seg">
          {optionen.map((o) => (
            <button key={o.id} className={`btn ${aktiv === o.id ? 'on' : ''}`} disabled={!o.ok} onClick={() => waehle(o.id)}>
              {o.label}<small>{o.info}</small>
            </button>
          ))}
        </div>
        <label className="field-label">Victory points to win</label>
        <div className="seg">
          {[5, 6, 8, 10].map((n) => <button key={n} className={`btn ${p.targetVP === n ? 'on' : ''}`} onClick={() => setP({ ...p, targetVP: n })}>{n}{n === 8 ? ' (original)' : ''}</button>)}
        </div>
        <label className="field-label">Bot speed</label>
        <div className="seg">
          {(['slow', 'normal', 'fast'] as const).map((n) => <button key={n} className={`btn ${p.speed === n ? 'on' : ''}`} onClick={() => setP({ ...p, speed: n })}>{n}</button>)}
        </div>
        <div className="btn-row" style={{ marginTop: 14 }}>
          <button className="btn ghost" onClick={onBack}>Back</button>
          <button className="btn primary" onClick={() => onStart({ ...p, name: p.name.trim() || 'You', gegner: { ...(p.gegner ?? {}), [p.variante]: aktiv } })}>Start infection</button>
        </div>
      </div>
    </div>
  );
}
