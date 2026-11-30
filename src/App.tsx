import { useEffect, useMemo, useRef, useState } from 'react';
import { applyAction, hasPlayableCard, newGame, PHASE_LABEL, RuleError, victoryPoints, waitingOn, mutTotal, liveSupers } from './engine/engine';
import { nextNeuralBotMove, type MLPWeights, OBS_SIZE_1, OBS_SIZE_2, N_ACTIONS_1, N_ACTIONS_2 } from './engine/rl';
import { varianteOf } from './engine/engine';
import { VARIANTEN, type Variante } from './engine/types';
import { CARD_DEFS } from './engine/cards';
import type { Action, Card, CardKind, GameState, LogEntry } from './engine/types';
import { Board, HINTS, type FieldKey } from './ui/Board';
import { Controls } from './ui/Controls';
import { CardModal, CardView } from './ui/CardModal';
import { DiceOverlay } from './ui/Dice';
import { BOT_NAMES, DEFAULT_PREFS, Dedication, PALETTE, Photos, Setup, StartScreen, VARIANTEN_INFO, type Prefs } from './ui/Screens';
import { setSoundEnabled, sfx } from './ui/sound';

const GAME_KEY = 'viria.game.v1';
const PREFS_KEY = 'viria.prefs.v1';
const SEEN_KEY = 'viria.dedicationSeen';
const load = <T,>(k: string): T | null => { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) as T : null; } catch { return null; } };
const save = (k: string, v: unknown) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };
const DELAY = { slow: 1500, normal: 900, fast: 380 };

type Screen = 'start' | 'dedication' | 'setup' | 'game';

export default function App() {
  const [prefs, setPrefs] = useState<Prefs>(() => ({ ...DEFAULT_PREFS, ...(load<Prefs>(PREFS_KEY) ?? {}) }));
  const [game, setGame] = useState<GameState | null>(() => load<GameState>(GAME_KEY));
  const [screen, setScreen] = useState<Screen>(() => (load<boolean>(SEEN_KEY) ? 'start' : 'dedication'));
  const [photos, setPhotos] = useState(false);
  const [hint, setHint] = useState<FieldKey | null>(null);
  const [cardOpen, setCardOpen] = useState<Card | null>(null);
  const [infoCard, setInfoCard] = useState<CardKind | null>(null);
  const [showLog, setShowLog] = useState(false);
  const [rules, setRules] = useState(false);
  const [dice, setDice] = useState<{ entry: LogEntry; until: number } | null>(null);
  const [ticker, setTicker] = useState<LogEntry | null>(null);
  const [error, setError] = useState('');
  const lastN = useRef<number>(game?.log.at(-1)?.n ?? 0);
  // one trained network per rule variant (public/models/<variante>.json), if available
  type Modell = MLPWeights & { meta?: Record<string, unknown> };
  const [models, setModels] = useState<Partial<Record<Variante, Modell>>>({});
  useEffect(() => {
    for (const v of VARIANTEN) {
      fetch(`models/${v}.json`)
        .then((r) => (r.ok ? r.json() : null))
        .then((m) => {
          const passt = m && ((m.obsSize === OBS_SIZE_1 && m.actions === N_ACTIONS_1) || (m.obsSize === OBS_SIZE_2 && m.actions === N_ACTIONS_2));
          if (passt) setModels((alt) => ({ ...alt, [v]: m }));
        })
        .catch(() => {});
    }
  }, []);
  const neuralInfo = (v: Variante) => {
    const m = models[v];
    return m ? `stage ${m.actions === N_ACTIONS_1 ? 1 : 2}, ${Number(m.meta?.spiele ?? 0).toLocaleString('en')} training games` : null;
  };
  const brain = prefs.botLevel === 'neural' && game ? models[varianteOf(game)] ?? null : null;

  const me = useMemo(() => game?.players.findIndex((p) => !p.isBot) ?? 0, [game]);
  useEffect(() => setSoundEnabled(prefs.sound), [prefs.sound]);
  useEffect(() => save(PREFS_KEY, prefs), [prefs]);
  useEffect(() => { if (game) save(GAME_KEY, game); }, [game]);

  // ---- react to new log entries: dice overlay, ticker, sounds
  useEffect(() => {
    if (!game) return;
    const fresh = game.log.filter((e) => e.n > lastN.current);
    lastN.current = game.log.at(-1)?.n ?? 0;
    if (!fresh.length || screen !== 'game') return;
    const withDice = fresh.filter((e) => e.dice?.length).at(-1);
    if (withDice) { setDice({ entry: withDice, until: Date.now() + 1500 }); sfx.dice(); }
    const last = fresh.at(-1)!;
    setTicker(last);
    if (fresh.some((e) => e.kind === 'win')) sfx.win();
    else if (fresh.some((e) => e.kind === 'bad')) sfx.bad();
    else if (fresh.some((e) => e.kind === 'card')) sfx.card();
  }, [game, screen]);
  useEffect(() => { if (!dice) return; const t = setTimeout(() => setDice(null), Math.max(0, dice.until - Date.now())); return () => clearTimeout(t); }, [dice]);
  useEffect(() => { if (!ticker) return; const t = setTimeout(() => setTicker(null), 2600); return () => clearTimeout(t); }, [ticker]);

  // ---- bot driver
  useEffect(() => {
    if (!game || screen !== 'game' || game.step.t === 'gameOver') return;
    const m = nextNeuralBotMove(game, brain);
    if (!m) {
      // auto-pass the card window when the human has no playable card
      const st = game.step;
      if (st.t === 'cardWindow' && game.director !== me && !st.humanReady.includes(me) && !hasPlayableCard(game, me)) {
        const t = setTimeout(() => setGame((g) => (g === game ? applyAction(game, me, { type: 'pass' }) : g)), 250);
        return () => clearTimeout(t);
      }
      return;
    }
    const wait = DELAY[prefs.speed] + (dice ? Math.max(0, dice.until - Date.now()) : 0);
    const t = setTimeout(() => {
      setGame((g) => {
        if (g !== game) return g;
        try { return applyAction(game, m.pid, m.action); } catch (e) { console.error('bot move failed', e, m); return g; }
      });
    }, wait);
    return () => clearTimeout(t);
  }, [game, screen, prefs.speed, me, dice, brain]);

  const act = (a: Action) => {
    if (!game) return;
    try { setGame(applyAction(game, me, a)); setError(''); sfx.click(); }
    catch (e) { if (e instanceof RuleError) setError(e.message); else throw e; }
  };

  const startGame = (p: Prefs) => {
    setPrefs(p);
    const botColors = PALETTE.map((c) => c.c).filter((c) => c !== p.color);
    const players = [
      { name: p.name, color: p.color, isBot: false },
      ...Array.from({ length: p.bots }, (_, i) => ({ name: BOT_NAMES[i], color: botColors[i], isBot: true })),
    ];
    const g = newGame({ players, targetVP: p.targetVP, variante: p.variante });
    lastN.current = g.log.at(-1)?.n ?? 0;
    setGame(g);
    setScreen('game');
  };

  // ---------------- screens
  if (screen === 'dedication') return <><Dedication onClose={() => { save(SEEN_KEY, true); setScreen('start'); }} /><Rotate /></>;
  if (screen === 'setup') return <><Setup prefs={prefs} neuralInfoFor={neuralInfo} onStart={startGame} onBack={() => setScreen('start')} /><Rotate /></>;
  if (screen === 'start' || !game) {
    return (
      <>
        <StartScreen
          canContinue={!!game && game.step.t !== 'gameOver'}
          onContinue={() => setScreen('game')}
          onNew={() => setScreen('setup')}
          onDedication={() => setScreen('dedication')}
          onPhotos={() => setPhotos(true)}
          onRules={() => setRules(true)}
        />
        {photos && <Photos onClose={() => setPhotos(false)} />}
        {rules && <RulesModal onClose={() => setRules(false)} />}
        <Rotate />
      </>
    );
  }

  // ---------------- game
  const s = game;
  const p = s.players[me];
  const st = s.step;
  const phaseInfo = st.t === 'phaseTurn' ? PHASE_LABEL[st.phase] : st.t === 'transmission' ? 'Transmission' : st.t === 'cardWindow' ? 'Personal cards' : '';
  const reactionForMe = st.t === 'reaction' && waitingOn(s).includes(me);
  const activeOn = (pid: number) => s.active.filter((a) => a.holder === pid || (a.owner === pid && a.card.kind === 'directorBonus'));

  return (
    <div className="app">
      <div className="topbar">
        <span className="title">Viria</span>
        <span className="info">{VARIANTEN_INFO[varianteOf(s)].titel} · Round {s.round} · 🎬 {s.players[s.director].name}{phaseInfo ? ` · ${phaseInfo}` : ''} · first to {s.settings.targetVP} VP</span>
        <button className="iconbtn" title="Game log" onClick={() => setShowLog(true)}>📜</button>
        <button className="iconbtn" title="Sound" onClick={() => setPrefs({ ...prefs, sound: !prefs.sound })}>{prefs.sound ? '🔊' : '🔇'}</button>
        <button className="iconbtn" title="Fullscreen" onClick={() => { void document.documentElement.requestFullscreen?.().catch(() => {}); }}>⛶</button>
        <button className="iconbtn" title="Menu" onClick={() => setScreen('start')}>☰</button>
      </div>
      <div className="main">
        <div style={{ position: 'relative', minHeight: 0, display: 'grid' }}>
          <Board s={s} onHint={setHint} />
          {ticker && !dice && <div className="ticker" key={ticker.n}>{ticker.text}</div>}
        </div>
        <div className="side">
          <div className="section">
            <div className="me">
              <div className="house" style={{ background: p.color }} title="Viruses in your house (hidden from others)">{p.house}</div>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                  <b>{p.name}{s.director === me ? ' 🎬' : ''}</b>
                  <span className="vp">{victoryPoints(s, me)} / {s.settings.targetVP} VP</span>
                </div>
                <div className="stats">
                  <span>ⓜ <b>{mutTotal(p)}</b></span>
                  <span>T# <b>{p.transitionNumber || '–'}</b></span>
                  <span>★ <b>{liveSupers(p).length}</b></span>
                  <span>bag <b>{35 - (p.house + p.dcBlood + p.dcLymph + p.infected + p.productive + p.latent + p.transmitted + p.superViruses.length)}</b></span>
                </div>
              </div>
            </div>
            <div className="chips">
              {activeOn(me).map((a) => (
                <span key={a.card.id} className={`chip ${['negAttack', 'negProduction', 'removeSuper'].includes(a.card.kind) ? 'bad' : ''}`} onClick={() => setInfoCard(a.card.kind)}>
                  {CARD_DEFS[a.card.kind].title}{a.bonusTokens !== undefined ? ` (${a.bonusTokens})` : ''}
                </span>
              ))}
            </div>
            <div className="hand-cards">
              {p.hand.length === 0 && <span style={{ color: 'var(--ink-soft)', fontSize: 11.5 }}>No cards yet — you draw one as director.</span>}
              {p.hand.map((c) => (
                <button key={c.id} className={`mini-card ${st.t === 'cardWindow' ? 'playable' : ''}`} onClick={() => setCardOpen(c)}>
                  <span className="k">personal card</span>
                  <span>{CARD_DEFS[c.kind].title}</span>
                </button>
              ))}
            </div>
          </div>
          <div className="section scroll">
            <Controls s={s} me={me} act={act} />
            <div className="error">{error}</div>
          </div>
          <div className="section opps">
            {s.players.filter((q) => q.id !== me).map((q) => (
              <div key={q.id} className={`opp ${s.director === q.id ? 'director' : ''}`}>
                <span className="dot" style={{ background: q.color }} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ display: 'flex', gap: 8, alignItems: 'baseline' }}>
                    <span className="name">{q.name}</span>
                    <span className="stats"><span>🂠 {q.hand.length}</span><span>ⓜ {mutTotal(q)}</span><span>★ {liveSupers(q).length}</span></span>
                    <span className="vp" style={{ fontSize: 15 }}>{victoryPoints(s, q.id)} VP</span>
                  </div>
                  <div className="chips">
                    {activeOn(q.id).map((a) => <span key={a.card.id} className="chip" onClick={() => setInfoCard(a.card.kind)}>{CARD_DEFS[a.card.kind].title}</span>)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {dice && <DiceOverlay dice={dice.entry.dice!} text={dice.entry.text} color={dice.entry.player !== undefined ? s.players[dice.entry.player].color : undefined} />}

      {reactionForMe && !dice && <ReactionModal s={s} me={me} act={act} onInfo={setInfoCard} />}

      {cardOpen && (
        <CardModal s={s} me={me} card={cardOpen} onClose={() => setCardOpen(null)}
          onPlay={(args) => { act({ type: 'playCard', cardId: cardOpen.id, args }); setCardOpen(null); }} />
      )}
      {infoCard && (
        <div className="overlay" onClick={() => setInfoCard(null)}>
          <div className={`modal card-modal ${CARD_DEFS[infoCard].treatment ? 'treatment' : ''}`} onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => setInfoCard(null)}>×</button>
            <CardView kind={infoCard} />
          </div>
        </div>
      )}
      {hint && (
        <div className="overlay" onClick={() => setHint(null)}>
          <div className="modal" style={{ maxWidth: 440 }} onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => setHint(null)}>×</button>
            <h2>{HINTS[hint].title}</h2>
            <p>{HINTS[hint].text}</p>
          </div>
        </div>
      )}
      {showLog && (
        <div className="overlay" onClick={() => setShowLog(false)}>
          <div className="modal" style={{ width: 520 }} onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => setShowLog(false)}>×</button>
            <h2>Game log</h2>
            <div className="log-list">
              {[...s.log].reverse().map((e) => (
                <div key={e.n} className={e.kind ?? ''} style={e.player !== undefined ? { borderLeft: `3px solid ${s.players[e.player].color}`, paddingLeft: 6 } : undefined}>{e.text}</div>
              ))}
            </div>
          </div>
        </div>
      )}
      {st.t === 'gameOver' && !dice && (
        <div className="overlay">
          <div className="modal" style={{ textAlign: 'center', width: 460 }}>
            <img src={st.winner === me ? 'img/supervirus.webp' : 'img/latent.webp'} alt="" style={{ height: 120, mixBlendMode: 'multiply' }} />
            <h2>{st.winner === me ? 'You win!' : `${s.players[st.winner].name} wins`}</h2>
            <p>{st.winner === me ? 'Your strain found the perfect balance between production and latency.' : 'Their strain outlasted yours this time.'}</p>
            <div className="stats" style={{ justifyContent: 'center', marginBottom: 10 }}>
              {s.players.map((q) => <span key={q.id}><b style={{ color: q.color }}>{q.name}</b> {victoryPoints(s, q.id)} VP</span>)}
            </div>
            <div className="btn-row">
              <button className="btn" onClick={() => setScreen('start')}>Menu</button>
              <button className="btn primary" onClick={() => setScreen('setup')}>Play again</button>
            </div>
          </div>
        </div>
      )}
      <Rotate />
    </div>
  );
}

function ReactionModal({ s, me, act, onInfo }: { s: GameState; me: number; act: (a: Action) => void; onInfo: (k: CardKind) => void }) {
  const top = s.stack.at(-1)!;
  const prot = s.players[me].hand.find((c) => c.kind === 'protection');
  const def = CARD_DEFS[top.card.kind];
  const who = s.players[top.player];
  const target = top.args.targetPlayer !== undefined ? s.players[top.args.targetPlayer] : null;
  return (
    <div className="overlay">
      <div className={`modal card-modal ${def.treatment ? 'treatment' : ''}`}>
        <p style={{ margin: 0, color: 'var(--ink-soft)' }}>{def.treatment ? `${who.name} drew a treatment:` : `${who.id === me ? 'You play' : `${who.name} plays`}${target ? ` on ${target.id === me ? 'you' : target.name}` : ''}:`}</p>
        <h2 onClick={() => onInfo(top.card.kind)}>{def.title}</h2>
        <p>{def.text}</p>
        {top.card.kind === 'takeover' && <p>Amounts: {Object.entries(top.args.takeover ?? {}).map(([k, v]) => `${v} from ${s.players[Number(k)].id === me ? 'you' : s.players[Number(k)].name}`).join(', ')}</p>}
        <p><b>Play Protection to nullify it?</b></p>
        <div className="btn-row">
          <button className="btn red" onClick={() => act({ type: 'react', cardId: prot!.id })}>Play Protection</button>
          <button className="btn" onClick={() => act({ type: 'react', cardId: null })}>Let it happen</button>
        </div>
      </div>
    </div>
  );
}

function RulesModal({ onClose }: { onClose: () => void }) {
  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal" style={{ maxWidth: 640 }} onClick={(e) => e.stopPropagation()}>
        <button className="close" onClick={onClose}>×</button>
        <h2>How to play Viria</h2>
        <p>Each player is one HIV strain in the same host. Infected T-cells either produce new viruses right away (and die) or go <b>latent</b> — hidden from drugs, but producing nothing. Find the best balance!</p>
        <p><b>Goal:</b> first to the target number of victory points. Points come from latent T-cells, transmitted viruses, super viruses and resistance mutations.</p>
        <p><b>Each turn</b> one player is the director 🎬: they draw a personal card (treatments in red happen immediately), everyone may play personal cards, then the director chooses a phase. Everyone plays that phase, the director with a bonus.</p>
        <p><b>The cycle:</b> Attack (viruses → infected T-cells) → Transition (infected → productive or latent) → Production (productive cells → new viruses + mutation points). Mutation points on a phase make you better in it.</p>
        <p>Tap any field on the board to see its exact rule.</p>
      </div>
    </div>
  );
}

function Rotate() {
  return (
    <div className="rotate">
      <img src="img/virus_icon.webp" alt="" />
      <p className="hand" style={{ fontSize: 22, margin: 0 }}>Please turn your phone sideways</p>
      <p style={{ color: 'var(--ink-soft)', margin: 0 }}>Viria is played in landscape, like the original board.</p>
    </div>
  );
}
