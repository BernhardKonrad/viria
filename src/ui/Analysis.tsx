// Post-game analysis: the whole game step by step on the open board (houses, hands and secret bids visible).
import { useEffect, useMemo, useRef, useState } from 'react';
import { PHASE_LABEL, mutTotal, victoryPoints } from '../engine/engine';
import { CARD_DEFS } from '../engine/cards';
import type { GameState, PlayerId } from '../engine/types';
import type { Aufzeichnung } from '../engine/replay';
import { URTEIL_INFO, WENDE, analysiere, type Analyse, type Referenz, type Schritt } from './analyse';
import { prozente, type Schaetzer } from './chances';
import { OptionBars } from './Thoughts';
import { Board } from './Board';
import { DirectorIcon, SymIconView, SymLine, initial } from './Sym';

const phaseName = (x: Schritt) => (x.phase === 'setup' ? 'Setup' : x.phase ? PHASE_LABEL[x.phase] : 'Cards');
const Tag = ({ s, pid }: { s: GameState; pid: PlayerId }) => (
  <span className="ptag" style={{ background: s.players[pid].color }}>{initial(s.players[pid].name)}</span>
);

/** One step as a line: who, and what happened (icons where the log has them). */
function Zeile({ x, alle = false }: { x: Schritt; alle?: boolean }) {
  const s = x.vor;
  if (x.text) return <><Tag s={s} pid={x.pid} /> <span className="st-t">{x.text}</span></>;
  const log = alle ? x.log : x.log.slice(0, 1);
  return (
    <>
      {log.map((e) => (
        <span key={e.n} className="st-e">
          {e.player !== undefined && <Tag s={s} pid={e.player} />}
          {e.sym ? <SymLine sym={e.sym} /> : <span className="st-t">{e.text}</span>}
        </span>
      ))}
    </>
  );
}

/** The chances of all players as one bar that is always full (100 %). */
function ChancenBalken({ s, c }: { s: GameState; c: number[] }) {
  const g = prozente(c);
  return (
    <div className="cbar" title="Win chance of every player (adds up to 100 %)">
      {s.players.map((p) => (
        <span key={p.id} style={{ flexGrow: Math.max(0.0001, c[p.id]), background: p.color }}>{g[p.id] >= 8 ? `${g[p.id]}%` : ''}</span>
      ))}
    </div>
  );
}

/** Stacked chances over the whole game; tap to jump. */
function Verlauf({ a, i, onPick }: { a: Analyse; i: number; onPick: (i: number) => void }) {
  const N = a.schritte.length, s = a.schritte[0].vor;
  const werte = [a.schritte[0].cVor, ...a.schritte.map((x) => x.cNach)];
  const flaechen = s.players.map((p) => {
    const unten = werte.map((c) => c.slice(0, p.id).reduce((x, y) => x + y, 0));
    const oben = werte.map((c, k) => unten[k] + c[p.id]);
    const pt = (k: number, v: number) => `${k},${(v * 100).toFixed(1)}`;
    return `M${oben.map((v, k) => pt(k, v)).join('L')}L${unten.map((v, k) => pt(k, v)).reverse().join('L')}Z`;
  });
  const ref = useRef<SVGSVGElement>(null);
  const waehle = (x: number) => {
    const b = ref.current!.getBoundingClientRect();
    onPick(Math.max(0, Math.min(N - 1, Math.round(((x - b.left) / b.width) * N) - 1)));
  };
  return (
    <svg ref={ref} className="verlauf" viewBox={`0 0 ${N} 100`} preserveAspectRatio="none" role="img" aria-label="Win chances over the game"
      onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); waehle(e.clientX); }}
      onPointerMove={(e) => { if (e.buttons) waehle(e.clientX); }}>
      {flaechen.map((d, k) => <path key={k} d={d} fill={s.players[k].color} />)}
      {a.wenden.map((k) => <line key={k} x1={k + 1} x2={k + 1} y1={0} y2={9} className="wende" />)}
      <line x1={i + 1} x2={i + 1} y1={0} y2={100} className="jetzt" />
    </svg>
  );
}

/** All players with everything open; values the step changed show old → new. */
function Offen({ x }: { x: Schritt }) {
  const g0 = prozente(x.cVor), g1 = prozente(x.cNach);
  const wert = (a: number, b: number) => (a === b ? <b>{b}</b> : <b className="neu">{a}→{b}</b>);
  return (
    <div className="offen">
      {x.nach.players.map((p) => {
        const v = x.vor.players[p.id], d = g1[p.id] - g0[p.id];
        return (
          <div key={p.id} className={`of ${x.pid === p.id ? 'am-zug' : ''}`} style={{ ['--pc' as string]: p.color }}>
            <div className="of-kopf">
              <Tag s={x.nach} pid={p.id} /> <span className="of-name">{p.name}</span>
              {x.vor.director === p.id && <DirectorIcon size={15} />}
              <span className="of-ch">{g1[p.id]}%{d !== 0 && <small className={d > 0 ? 'up' : 'down'}> {d > 0 ? '▲' : '▼'}{Math.abs(d)}</small>}</span>
            </div>
            <div className="of-werte">
              <span title="Victory points">VP {wert(victoryPoints(x.vor, p.id), victoryPoints(x.nach, p.id))}</span>
              <span title="Viruses in the house"><SymIconView i="virus" /> {wert(v.house, p.house)}</span>
              <span title="Mutation points"><SymIconView i="mutation" /> {wert(mutTotal(v), mutTotal(p))}</span>
            </div>
            {p.hand.length > 0 && <div className="of-hand" title="Personal cards in hand">🃏 {p.hand.map((k) => CARD_DEFS[k.kind].title).join(', ')}</div>}
          </div>
        );
      })}
    </div>
  );
}

export function AnalysisScreen({ rec, referenz, schaetzer, onClose }: {
  rec: Aufzeichnung; referenz: Referenz; schaetzer: Schaetzer; onClose: () => void;
}) {
  const [a, setA] = useState<Analyse | null>(null);
  const [fehler, setFehler] = useState('');
  const [prog, setProg] = useState(0);
  const [i, setI] = useState(0);
  const [laeuft, setLaeuft] = useState(false);
  useEffect(() => {
    let weg = false;
    analysiere(rec, referenz, schaetzer, (x) => !weg && setProg(x)).then((r) => !weg && setA(r)).catch((e) => !weg && setFehler(String(e)));
    return () => { weg = true; };
    // the record and networks are fixed while the screen is open
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rec]);

  const N = a?.schritte.length ?? 0;
  const gehe = (k: number) => { setLaeuft(false); setI(Math.max(0, Math.min(N - 1, k))); };
  useEffect(() => {
    if (!laeuft) return;
    if (i >= N - 1) { setLaeuft(false); return; }
    const t = setTimeout(() => setI(i + 1), 1400);
    return () => clearTimeout(t);
  }, [laeuft, i, N]);
  useEffect(() => {
    const taste = (e: KeyboardEvent) => {
      if (e.key === 'ArrowRight') gehe(i + 1);
      else if (e.key === 'ArrowLeft') gehe(i - 1);
      else if (e.key === 'Escape') onClose();
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', taste);
    return () => window.removeEventListener('keydown', taste);
  });
  // keep the current step visible in the list
  const liste = useRef<HTMLDivElement>(null);
  useEffect(() => { liste.current?.querySelector('.st.on')?.scrollIntoView({ block: 'nearest' }); }, [i, a]);

  // steps grouped by the turn of a director (round, phase)
  const gruppen = useMemo(() => {
    const g: { titel: string; von: number; bis: number }[] = [];
    a?.schritte.forEach((x, k) => {
      const titel = x.phase === 'setup' ? 'Setup' : `Round ${x.round} · ${phaseName(x)}`;
      const l = g.at(-1);
      if (l && l.titel === titel && a.schritte[k - 1].vor.director === x.vor.director) l.bis = k; else g.push({ titel, von: k, bis: k });
    });
    return g;
  }, [a]);

  if (fehler || (a && !N)) {
    return (
      <div className="overlay"><div className="modal"><button className="close" onClick={onClose}>×</button>
        <h2>{fehler ? 'Analysis failed' : 'Nothing to analyse yet'}</h2><p>{fehler || 'No move has been made in this game.'}</p></div></div>
    );
  }
  if (!a) {
    return (
      <div className="overlay">
        <div className="modal" style={{ width: 320, textAlign: 'center' }}>
          <h2>Analysing the game…</h2>
          <div className="an-prog"><span style={{ width: `${Math.round(prog * 100)}%` }} /></div>
        </div>
      </div>
    );
  }

  const x = a.schritte[i];
  const weiter = a.wenden.find((k) => k > i), zurueck = a.wenden.filter((k) => k < i).at(-1);
  return (
    <div className="analyse">
      <div className="ana-kopf">
        <h2>Game analysis</h2>
        <span className="ana-wo">{x.phase === 'setup' ? 'Setup' : <>Round {x.round} · {phaseName(x)}</>}</span>
        <div className="ana-nav">
          <button className="btn" disabled={zurueck === undefined} title={`Previous key moment (a chance changes by ${WENDE * 100} points or more)`} onClick={() => gehe(zurueck!)}>⏮</button>
          <button className="btn" disabled={i === 0} title="Previous step (←)" onClick={() => gehe(i - 1)}>‹</button>
          <button className="btn" title={laeuft ? 'Pause' : 'Play'} disabled={i >= N - 1} onClick={() => setLaeuft(!laeuft)}>{laeuft ? '⏸' : '▶'}</button>
          <button className="btn" disabled={i >= N - 1} title="Next step (→)" onClick={() => gehe(i + 1)}>›</button>
          <button className="btn" disabled={weiter === undefined} title={`Next key moment (a chance changes by ${WENDE * 100} points or more)`} onClick={() => gehe(weiter!)}>⏭</button>
          <span className="ana-nr">{i + 1}/{N}</span>
        </div>
        <button className="iconbtn" title="Close" onClick={onClose}>×</button>
      </div>
      <div className="ana-haupt">
        <div className="ana-liste" ref={liste}>
          {gruppen.map((g) => (
            <div key={g.von}>
              <div className="st-g">{g.titel}</div>
              {a.schritte.slice(g.von, g.bis + 1).map((y, k) => (
                <button key={g.von + k} className={`st ${g.von + k === i ? 'on' : ''} ${a.wenden.includes(g.von + k) ? 'wende' : ''}`} onClick={() => gehe(g.von + k)}>
                  <Zeile x={y} />
                  {y.urteil === 'nie' && <span className="rbadge r-mistake" title={URTEIL_INFO.nie.label}>?</span>}
                </button>
              ))}
            </div>
          ))}
        </div>
        <div className="ana-brett"><Board s={x.nach} phase={x.phase === 'setup' ? null : x.phase} onHint={() => {}} /></div>
        <div className="ana-info">
          <div className="ana-schritt"><Zeile x={x} alle /></div>
          <ChancenBalken s={x.nach} c={x.cNach} />
          <Offen x={x} />
          {x.options && x.chosen && x.urteil && (
            <div className="ana-bot">
              <div className="ana-u"><Tag s={x.vor} pid={x.pid} /> {x.chosen.label}<br /><span className={`rbadge ${URTEIL_INFO[x.urteil].cls}`}>{URTEIL_INFO[x.urteil].icon}</span> {URTEIL_INFO[x.urteil].label}</div>
              <div className="an-sub">{x.art === 'politik' ? 'How likely the strongest bot plays each move' : 'Estimated win chance after each move'} · bold: played</div>
              <OptionBars art={x.art} mark={x.chosen.idx}
                options={x.options.slice(0, 3).some((o) => o.idx === x.chosen!.idx) ? x.options.slice(0, 3) : [...x.options.slice(0, 3), x.chosen]} max={4} />
              {x.approx && <small className="an-sub">Compared with the nearest move the bot knows.</small>}
            </div>
          )}
        </div>
      </div>
      <Verlauf a={a} i={i} onPick={gehe} />
    </div>
  );
}
