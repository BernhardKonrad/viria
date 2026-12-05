// Post-game analysis screen: win-chance curve, ratings, key moments, decision by decision.
import { useEffect, useMemo, useState } from 'react';
import type { PlayerId } from '../engine/types';
import type { MLPWeights } from '../engine/rl';
import type { Aufzeichnung } from '../engine/replay';
import { GRENZEN, RATING_INFO, analysiere, schluesselmomente, type Analyse, type Entscheidung } from './analyse';
import { OptionBars, pctText } from './Thoughts';
import { MiniBoard } from './Decision';
import { SymLine, initial } from './Sym';

const pp = (x: number) => {
  const r = Math.round(x * 100);
  return r === 0 ? '±0' : `${r > 0 ? '+' : '−'}${Math.abs(r)}`;
};

function Badge({ e }: { e: Entscheidung }) {
  const r = RATING_INFO[e.rating];
  return <span className={`rbadge ${r.cls}`} title={r.label}>{r.icon}</span>;
}

/** Win chance of every player over the game; dots on the viewed player's notable decisions. */
function Kurve({ a, pid, onPick }: { a: Analyse; pid: PlayerId; onPick: (e: Entscheidung) => void }) {
  const W = 420, H = 150, L = 26, B = 14;
  const x = (zug: number) => L + (zug / Math.max(1, a.zuege)) * (W - L - 4);
  // zoom into the range in use (at least 20 points), so the early game is not a flat line
  const alleP = [1 / a.n, ...a.alle.map((e) => e.best.p), ...a.spieler.map((sp) => sp.ergebnis).filter((p) => !Number.isNaN(p))];
  let lo = Math.min(...alleP), hi = Math.max(...alleP);
  if (hi - lo < 0.2) { const m = (hi + lo) / 2; lo = m - 0.1; hi = m + 0.1; }
  lo = Math.max(0, Math.floor(lo * 20) / 20); hi = Math.min(1, Math.ceil(hi * 20) / 20);
  const y = (p: number) => 4 + ((hi - p) / (hi - lo)) * (H - B - 8);
  const ticks = [0, 1, 2, 3, 4].map((k) => lo + ((hi - lo) * k) / 4);
  const s = a.final;
  // round boundaries from the decisions
  const runden: { zug: number; r: number }[] = [];
  for (const e of a.alle) if (!runden.length || runden.at(-1)!.r !== e.round) runden.push({ zug: e.zug, r: e.round });
  return (
    <svg className="kurve" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
      {ticks.map((p) => (
        <g key={p}>
          <line x1={L} x2={W - 4} y1={y(p)} y2={y(p)} className="grid" />
          <text x={L - 3} y={y(p) + 3} textAnchor="end">{Math.round(p * 100)}%</text>
        </g>
      ))}
      {runden.filter((_, i) => i % Math.ceil(runden.length / 8) === 0).map((r) => (
        <text key={r.zug} x={x(r.zug)} y={H - 2} textAnchor="middle">R{r.r}</text>
      ))}
      <line x1={L} x2={W - 4} y1={y(1 / a.n)} y2={y(1 / a.n)} className="base" />
      {a.spieler.map((sp) => {
        const pts: [number, number][] = [[0, 1 / a.n], ...sp.entscheidungen.map((e) => [e.zug, e.best.p] as [number, number])];
        if (!Number.isNaN(sp.ergebnis)) pts.push([a.zuege, sp.ergebnis]);
        const d = pts.map(([z, p], i) => (i === 0 ? `M${x(z)},${y(p)}` : `H${x(z)}V${y(p)}`)).join('');
        return <path key={sp.pid} d={d} stroke={s.players[sp.pid].color} className={`linie ${sp.pid === pid ? 'dick' : ''}`} />;
      })}
      {a.spieler[pid].entscheidungen.filter((e) => ['great', 'mistake', 'blunder', 'inaccuracy'].includes(e.rating)).map((e) => (
        <circle key={e.zug} cx={x(e.zug)} cy={y(e.best.p)} r={e.rating === 'inaccuracy' ? 3 : 4.5}
          className={`punkt ${RATING_INFO[e.rating].cls}`} onClick={() => onPick(e)}>
          <title>{`Round ${e.round}: ${RATING_INFO[e.rating].label}`}</title>
        </circle>
      ))}
    </svg>
  );
}

function Detail({ a, e, onPrev, onNext }: { a: Analyse; e: Entscheidung; onPrev?: () => void; onNext?: () => void }) {
  const s = a.final;
  const r = RATING_INFO[e.rating];
  const seither = e.seither.filter((x) => x.sym).slice(-6);
  return (
    <div className="an-detail">
      <div className="an-dhead">
        <button className="btn ghost" disabled={!onPrev} onClick={onPrev}>‹</button>
        <div>
          <b>Round {e.round}</b> · <span style={{ color: s.players[e.pid].color }}>{s.players[e.pid].name}</span>{' '}
          <span className={`rbadge ${r.cls}`}>{r.icon}</span> {r.label}
          {e.chosen && e.rating !== 'equal' && e.loss * 100 >= 0.5 && <small> (−{Math.round(e.loss * 100)} pp)</small>}
        </div>
        <button className="btn ghost" disabled={!onNext} onClick={onNext}>›</button>
      </div>
      <div className="an-dbody">
        <div>
          <div className="an-sub">Options (win chance as the network sees it) · <b>bold</b> = chosen</div>
          <OptionBars options={e.options} max={5} mark={e.chosen?.idx ?? -1} />
          {!e.chosen && <small className="close">The move made is not one of the network's options.</small>}
          {e.approx && <small className="close">Your exact choice is not among the network's options – rated as the nearest one.</small>}
          {seither.length > 0 && (
            <>
              <div className="an-sub">Since the previous decision ({pp(e.glueck)} pp)</div>
              <div className="an-seither">
                {seither.map((x) => (
                  <div key={x.n} className="fe has-sym" style={{ borderLeftColor: x.player !== undefined ? s.players[x.player].color : 'var(--rule)' }}>
                    {x.player !== undefined && <span className="ptag" style={{ background: s.players[x.player].color }}>{initial(s.players[x.player].name)}</span>}
                    <SymLine sym={x.sym!} />
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
        <MiniBoard s={e.s} me={e.pid} />
      </div>
    </div>
  );
}

export function AnalysisScreen({ rec, w, me, onClose }: { rec: Aufzeichnung; w: MLPWeights; me: PlayerId; onClose: () => void }) {
  const [a, setA] = useState<Analyse | null>(null);
  const [fehler, setFehler] = useState('');
  const [prog, setProg] = useState(0);
  const [tab, setTab] = useState<'overview' | 'decisions'>('overview');
  const [pid, setPid] = useState<PlayerId>(me);
  const [nurWichtig, setNurWichtig] = useState(true);
  const [sel, setSel] = useState<number | null>(null); // move index
  useEffect(() => {
    let weg = false;
    analysiere(rec, w, (x) => !weg && setProg(x)).then((r) => !weg && setA(r)).catch((e) => !weg && setFehler(String(e)));
    return () => { weg = true; };
  }, [rec, w]);

  const liste = useMemo(() => {
    if (!a) return [];
    const es = a.spieler[pid].entscheidungen;
    return nurWichtig ? es.filter((e) => e.rating !== 'equal' && e.rating !== 'unknown') : es;
  }, [a, pid, nurWichtig]);

  if (fehler) return <div className="overlay"><div className="modal"><button className="close" onClick={onClose}>×</button><h2>Analysis failed</h2><p>{fehler}</p></div></div>;
  if (!a) {
    return (
      <div className="overlay">
        <div className="modal" style={{ width: 320, textAlign: 'center' }}>
          <h2>Analysing the game…</h2>
          <div className="an-prog"><span style={{ width: `${Math.round(prog * 100)}%` }} /></div>
          <p style={{ fontSize: 12, color: 'var(--ink-soft)' }}>Replaying every move and rating each decision.</p>
        </div>
      </div>
    );
  }

  const s = a.final;
  const zeige = (e: Entscheidung) => { setPid(e.pid); setNurWichtig(false); setSel(e.zug); setTab('decisions'); };
  const sp = a.spieler[pid];
  const km = schluesselmomente(a, pid);
  const aktuell = liste.find((e) => e.zug === sel) ?? liste[0];
  const pos = aktuell ? liste.indexOf(aktuell) : -1;
  const name = (p: PlayerId) => (p === me ? 'You' : s.players[p].name);
  const zaehl = (r: string) => sp.entscheidungen.filter((e) => e.rating === r).length;

  return (
    <div className="overlay">
      <div className="modal analysis">
        <button className="close" onClick={onClose}>×</button>
        <div className="an-head">
          <h2>Game analysis</h2>
          <div className="an-tabs">
            <button className={`btn ${tab === 'overview' ? 'primary' : 'ghost'}`} onClick={() => setTab('overview')}>Overview</button>
            <button className={`btn ${tab === 'decisions' ? 'primary' : 'ghost'}`} onClick={() => setTab('decisions')}>Decisions</button>
          </div>
          <div className="an-players">
            {s.players.map((p) => (
              <button key={p.id} className={`ptag big ${p.id === pid ? 'on' : ''}`} style={{ background: p.color }} title={p.name}
                onClick={() => { setPid(p.id); setSel(null); }}>{initial(p.name)}</button>
            ))}
          </div>
        </div>

        {tab === 'overview' ? (
          <div className="an-overview">
            <div>
              <div className="an-sub">Win chance over the game (network estimate at each decision) · dashed: even chance · dots: {pid === me ? 'your' : `${s.players[pid].name}'s`} notable moves</div>
              <Kurve a={a} pid={pid} onPick={zeige} />
              <table className="an-table">
                <thead><tr><th /><th title="Decisions that mattered and were rated good or better">Accuracy</th><th>Decisions</th><th title="Sum of the win chance lost against the network's best option">Own play</th><th title="Dice, cards and the opponents' moves">Luck &amp; opponents</th></tr></thead>
                <tbody>
                  {a.spieler.map((x) => (
                    <tr key={x.pid} className={x.pid === pid ? 'mine' : ''} onClick={() => setPid(x.pid)}>
                      <td><span className="ptag" style={{ background: s.players[x.pid].color }}>{initial(s.players[x.pid].name)}</span> <span className="an-name">{name(x.pid)}</span>{a.winner === x.pid && ' 🏆'}</td>
                      <td><b>{pctText(x.genauigkeit)}</b></td>
                      <td>{x.bewertet}/{x.entscheidungen.length}</td>
                      <td>{pp(x.koennen)} pp</td>
                      <td>{pp(x.glueck)} pp</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="an-side">
              <div className="an-counts">
                {(['great', 'best', 'good', 'inaccuracy', 'mistake', 'blunder'] as const).map((r) => (
                  <span key={r} className={RATING_INFO[r].cls}><span className="rbadge">{RATING_INFO[r].icon}</span> {zaehl(r)} <small>{RATING_INFO[r].label}</small></span>
                ))}
              </div>
              <div className="an-sub">Key moments for {name(pid)}</div>
              {km.toll && <button className="km" onClick={() => zeige(km.toll!)}><b className="r-great">Best move</b> R{km.toll.round}: {km.toll.chosen?.label}</button>}
              {km.fehler && <button className="km" onClick={() => zeige(km.fehler!)}><b className="r-blunder">Biggest mistake</b> R{km.fehler.round}: {km.fehler.chosen?.label} <small>(better: {km.fehler.best.label}, −{Math.round(km.fehler.loss * 100)} pp)</small></button>}
              {km.glueck && <button className="km" onClick={() => zeige(km.glueck!)}><b className="r-good">Luckiest stretch</b> before R{km.glueck.round}: {pp(km.glueck.glueck)} pp</button>}
              {km.pech && <button className="km" onClick={() => zeige(km.pech!)}><b className="r-mistake">Unluckiest stretch</b> before R{km.pech.round}: {pp(km.pech.glueck)} pp</button>}
              {!km.toll && !km.fehler && <p className="an-sub">No decision stood out.</p>}
              <p className="an-note">Rated against the network ({`<${GRENZEN.gut}`} pp good, {`<${GRENZEN.ungenau}`} inaccuracy, {`<${GRENZEN.fehler}`} mistake, more: blunder). Its estimates are approximate.</p>
            </div>
          </div>
        ) : (
          <div className="an-decisions">
            <div className="an-list">
              <label className="an-filter"><input type="checkbox" checked={nurWichtig} onChange={(ev) => setNurWichtig(ev.target.checked)} /> only decisions that mattered</label>
              {liste.map((e) => (
                <button key={e.zug} className={`an-row ${aktuell?.zug === e.zug ? 'on' : ''}`} onClick={() => setSel(e.zug)}>
                  <span className="an-r">R{e.round}</span>
                  <Badge e={e} />
                  <span className="an-l">{e.approx ? '≈ ' : ''}{e.chosen?.label ?? '–'}</span>
                </button>
              ))}
              {!liste.length && <p className="an-sub">No decisions.</p>}
            </div>
            {aktuell && (
              <Detail a={a} e={aktuell}
                onPrev={pos > 0 ? () => setSel(liste[pos - 1].zug) : undefined}
                onNext={pos < liste.length - 1 ? () => setSel(liste[pos + 1].zug) : undefined} />
            )}
          </div>
        )}
      </div>
    </div>
  );
}
