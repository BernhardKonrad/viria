import { useEffect, useMemo, useRef, useState } from 'react';
import { applyAction, hasPlayableCard, newGame, RuleError, victoryPoints, waitingOn } from './engine/engine';
import { nextNeuralBotMove, type MLPWeights, OBS_SIZE_1, OBS_SIZE_2, N_ACTIONS_1, N_ACTIONS_2 } from './engine/rl';
import { neueAufzeichnung, type Aufzeichnung } from './engine/replay';
import { varianteOf } from './engine/engine';
import { type Variante } from './engine/types';
import { CARD_DEFS } from './engine/cards';
import type { Action, Card, CardKind, GameState, LogEntry } from './engine/types';
import { Board, HINTS, ProdTable, type FieldKey } from './ui/Board';
import { EventFeed, PhaseBar, Scoreboard } from './ui/Hud';
import { CardsDecision, DirectorDecision, MiniBoard, MutationDecision } from './ui/Decision';
import { DirectorIcon, initial } from './ui/Sym';
import { OptionBars, ThoughtPanel, matchOption, think, type Option, type Thought } from './ui/Thoughts';
import { AnalysisScreen } from './ui/Analysis';
import { alleChancen, prozente } from './ui/chances';
import { BESTAETIGEN_INFO, PhaseSummary, haltNach, type Bestaetigen, type Halt } from './ui/PhaseSummary';
import type { Aufzeichnung as AufzeichnungT } from './engine/replay';
import { Controls } from './ui/Controls';
import { CardModal, CardView } from './ui/CardModal';
import { DiceOverlay } from './ui/Dice';
import { BOT_NAMES, DEFAULT_PREFS, Dedication, PALETTE, Photos, Setup, StartScreen, VARIANTEN_INFO, type GegnerOption, type Prefs } from './ui/Screens';
import { setSoundEnabled, sfx } from './ui/sound';

const GAME_KEY = 'viria.game.v1';
const PREFS_KEY = 'viria.prefs.v1';
const SEEN_KEY = 'viria.dedicationSeen';
const AUFZ_KEY = 'viria.aufzeichnung.v1';   // record of the current game (test helper)
const NOTIZ_KEY = 'viria.notizen.v1';       // notes with game state (test helper)
const GEGNER_KEY = 'viria.gegner.v1';       // which bot plays the current game

interface Notiz {
  zeit: string; text: string; runde: number; variante: Variante; gegner: string; zugNr: number;
  spielstand: GameState; aufzeichnung: Aufzeichnung | null;
}

/** Offer data as a file download (works on phones too). */
function herunterladen(name: string, daten: unknown) {
  const blob = new Blob([JSON.stringify(daten, null, 1)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
const stempel = () => new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
const load = <T,>(k: string): T | null => { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) as T : null; } catch { return null; } };
const save = (k: string, v: unknown) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };
/** Ask for fullscreen (needs a user gesture). */
function vollbild() { void document.documentElement.requestFullscreen?.().catch(() => {}); }
/** Phones and tablets: go fullscreen automatically when the game starts. */
const istTouch = () => window.matchMedia?.('(pointer: coarse)').matches ?? false;

/** How long a bot shows what it is weighing before it moves (bot thoughts on). */
const DENKZEIT = { slow: 2200, normal: 1500, fast: 900 };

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
  const [menuOffen, setMenuOffen] = useState(false);
  const [analyse, setAnalyse] = useState<AufzeichnungT | null>(null);   // record being analysed
  const [dice, setDice] = useState<{ entry: LogEntry; until: number } | null>(null);
  const [ticker, setTicker] = useState<LogEntry | null>(null);
  const [error, setError] = useState('');
  const lastN = useRef<number>(game?.log.at(-1)?.n ?? 0);
  // trained networks per rule variant, listed in public/models/index.json
  type Modell = MLPWeights & { meta?: Record<string, unknown> };
  // stufe = difficulty shown in the setup; entries are listed from easy to hard
  // werte: false = a policy network (PPO) – its outputs are move preferences, not win-chance estimates (Q-values)
  // rolle 'kritiker' = the critic V(s) of the strongest bot: no opponent, only the win-chance estimate
  type IndexEintrag = { datei: string; stufe: string; name: string; werte?: boolean; rolle?: 'kritiker' };
  const [modellIndex, setModellIndex] = useState<Partial<Record<Variante, IndexEintrag[]>>>({});
  const [models, setModels] = useState<Record<string, Modell>>({});
  useEffect(() => {
    fetch('models/index.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((ix: Partial<Record<Variante, IndexEintrag[]>> | null) => {
        if (!ix) return;
        setModellIndex(ix);
        for (const datei of new Set(Object.values(ix).flat().map((e) => e!.datei))) {
          fetch(`models/${datei}`)
            .then((r) => (r.ok ? r.json() : null))
            .then((m) => {
              const passt = m && ((m.obsSize === OBS_SIZE_1 && m.actions === N_ACTIONS_1) || (m.obsSize === OBS_SIZE_2 && m.actions === N_ACTIONS_2)
                || (m.obsSize === OBS_SIZE_2 && m.actions === 1 && m.meta?.rolle === 'kritiker'));
              if (passt) setModels((alt) => ({ ...alt, [datei]: m }));
            })
            .catch(() => {});
        }
      })
      .catch(() => {});
  }, []);
  const gegnerOptionen = (v: Variante): GegnerOption[] => [
    { id: 'regel', label: 'Easy', info: 'hand-written rules', ok: true },
    ...(modellIndex[v] ?? []).filter((e) => e.rolle !== 'kritiker').map((e) => {
      const m = models[e.datei];
      return { id: e.datei, label: e.stufe, info: m ? `${e.name}, ${Number(m.meta?.spiele ?? 0).toLocaleString('en')} training games` : 'loading…', ok: !!m };
    }),
  ];
  const [gegnerDatei, setGegnerDatei] = useState<string>(() => load<string>(GEGNER_KEY) ?? 'regel');
  const brain = game && gegnerDatei !== 'regel' ? models[gegnerDatei] ?? null : null;
  // the strongest loaded value network (Q-values) of a variant: rates options as win chances (post-game analysis)
  const werteNetz = (v: Variante) =>
    (modellIndex[v] ?? []).filter((e) => e.werte !== false && e.rolle !== 'kritiker').map((e) => models[e.datei]).filter(Boolean).at(-1) ?? null;
  // the critic of the strongest bot (PPO value network): the win chance shown in the game
  const kritiker = (v: Variante) => {
    const e = (modellIndex[v] ?? []).find((x) => x.rolle === 'kritiker');
    return e ? models[e.datei] ?? null : null;
  };
  // the bot thoughts always come from the bot being played against (a policy network shows its move preferences)
  const denker = brain;
  const denkerPolitik = !!game && (modellIndex[varianteOf(game)] ?? []).find((e) => e.datei === gegnerDatei)?.werte === false;
  /** what estimates the win chances: the strongest bot's critic, else the strongest value network */
  const schaetzer = (v: Variante) => ({ kritiker: kritiker(v), werte: werteNetz(v) });
  /** the strongest loaded bot of a variant: the analysis compares the moves with what it would have played */
  const referenz = (v: Variante) => {
    const e = (modellIndex[v] ?? []).filter((x) => x.rolle !== 'kritiker' && models[x.datei]).at(-1);
    return e ? { w: models[e.datei], politik: e.werte === false } : null;
  };

  // ---- test helpers: game record, notes, bot thoughts
  const gameRef = useRef(game);
  gameRef.current = game;
  const aufzRef = useRef<Aufzeichnung | null>(load<Aufzeichnung>(AUFZ_KEY));
  const [notizen, setNotizen] = useState<Notiz[]>(() => load<Notiz[]>(NOTIZ_KEY) ?? []);
  const [notizOffen, setNotizOffen] = useState(false);
  const [notizText, setNotizText] = useState('');
  const [notizListe, setNotizListe] = useState(false);
  // what the neural bots think (test helper, menu → Bot thoughts)
  type Gedanke = Thought & { vorher: boolean; gewaehlt?: number };
  const [gedanke, setGedanke] = useState<Gedanke | null>(null);                    // last bot decision
  const [gedankenLog, setGedankenLog] = useState<Record<number, Gedanke>>({});      // log n → thought behind it
  const [gedankeZeigen, setGedankeZeigen] = useState<Gedanke | null>(null);         // popup from the event feed
  const [chancen, setChancen] = useState<{ jetzt: number[]; vorher?: number[] } | null>(null); // all players, adds up to 1
  const vorMeinemZug = useRef<number[] | null>(null);
  const [meinungen, setMeinungen] = useState<{ pid: number; vorher: number; nachher: number }[]>([]);
  const [vergleich, setVergleich] = useState<{ best: Option; mine?: Option; art: Thought['art'] } | null>(null);
  const [tippOffen, setTippOffen] = useState(false);
  // the game waits until the player has read what happened (after each phase / bot move)
  const [halt, setHalt] = useState<Halt | null>(null);
  const haltVor = useRef<GameState | null>(null);    // position at the last stop
  const letztes = useRef<GameState | null>(null);    // position before the last move
  /** Apply a move and append it to the game record. */
  const ausfuehren = (g: GameState, pid: number, action: Action): GameState => {
    const neu = applyAction(g, pid, action);
    if (aufzRef.current) {
      aufzRef.current.zuege.push({ pid, action });
      save(AUFZ_KEY, aufzRef.current);
    }
    return neu;
  };
  const notizSpeichern = () => {
    if (!game || !notizText.trim()) { setNotizOffen(false); return; }
    const n: Notiz = {
      zeit: new Date().toISOString(), text: notizText.trim(), runde: game.round, variante: varianteOf(game), gegner: gegnerDatei,
      zugNr: aufzRef.current?.zuege.length ?? 0, spielstand: game, aufzeichnung: aufzRef.current ? structuredClone(aufzRef.current) : null,
    };
    const alle = [...notizen, n];
    setNotizen(alle);
    save(NOTIZ_KEY, alle);
    setNotizText('');
    setNotizOffen(false);
    setTicker({ n: -1, text: `Note saved (${alle.length} in total)` });
  };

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

  // ---- stop after a phase (or every bot move) until the player has seen the results
  const bestaetigen: Bestaetigen = prefs.bestaetigen ?? 'phase';
  useEffect(() => {
    if (!game || screen !== 'game') return;
    const alt = letztes.current;
    letztes.current = game;
    if (!alt || !haltVor.current || alt === game) { haltVor.current ??= game; return; }
    const h = haltNach(bestaetigen, haltVor.current, alt, game, me);
    if (h) setHalt(h);
    // without stops the summarised stretch still begins anew with every phase
    if ((h && h.art !== 'zug') || bestaetigen === 'nie') haltVor.current = game;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [game, screen]);

  // ---- win chances of all players after every move (bot thoughts on)
  useEffect(() => {
    if (!game || screen !== 'game' || !prefs.gedanken) return;
    const c = alleChancen(schaetzer(varianteOf(game)), game, chancen?.jetzt);
    if (!c) return;
    setChancen((x) => ({ jetzt: c, vorher: x?.jetzt }));
    const vor = vorMeinemZug.current;
    if (vor) {
      vorMeinemZug.current = null;
      const a = prozente(vor), b = prozente(c);
      setMeinungen(game.players.map((p) => ({ pid: p.id, vorher: a[p.id], nachher: b[p.id] })));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [game, screen, prefs.gedanken, models]);

  // ---- bot driver
  useEffect(() => {
    if (!game || screen !== 'game' || game.step.t === 'gameOver' || halt) return;
    const m = nextNeuralBotMove(game, brain);
    if (!m) {
      // auto-pass the card window when the human has no playable card
      const st = game.step;
      if (st.t === 'cardWindow' && game.director !== me && !st.humanReady.includes(me) && !hasPlayableCard(game, me)) {
        const t = setTimeout(() => { if (gameRef.current === game) setGame(ausfuehren(game, me, { type: 'pass' })); }, 250);
        return () => clearTimeout(t);
      }
      // no automatic production: keeping a productive cell for one's own director turn (Focus on Mutation)
      // is a real option – forcing production cost the Hard bot 4–9 points of win rate (05.12.2026)
      return;
    }
    const wait = DELAY[prefs.speed] + (dice ? Math.max(0, dice.until - Date.now()) : 0);
    // (a stage-1 net leaves card plays to the rule bot – then there is nothing of its own to show)
    const th = prefs.gedanken && denker && !(denker.actions === N_ACTIONS_1 && m.action.type === 'playCard')
      ? think(denker, game, m.pid, denkerPolitik) : null;
    const g: Gedanke | null = th ? { ...th, vorher: true, gewaehlt: matchOption(game, th, m.action)?.idx } : null;
    let t2: ReturnType<typeof setTimeout> | undefined;
    const ziehen = () => {
      if (gameRef.current !== game) return;
      const n = (game.log.at(-1)?.n ?? 0) + 1;
      try {
        const neu = ausfuehren(game, m.pid, m.action);
        setGame(neu);
        if (g) {
          setGedanke({ ...g, vorher: false });
          if (neu.log.some((e) => e.n === n)) setGedankenLog((l) => ({ ...l, [n]: { ...g, vorher: false } }));
        }
      } catch (e) { console.error('bot move failed', e, m); }
    };
    const t = setTimeout(() => {
      if (gameRef.current !== game) return;
      if (!g) return ziehen();
      // show what the bot is weighing, then make the move
      setGedanke(g);
      t2 = setTimeout(ziehen, DENKZEIT[prefs.speed]);
    }, wait);
    return () => { clearTimeout(t); if (t2) clearTimeout(t2); };
  }, [game, screen, prefs.speed, me, dice, brain, denker, prefs.gedanken, halt]);

  // the network's view of my own decision (shown on request), and my estimated chance
  const meinTipp = useMemo(() => {
    if (!game || !prefs.gedanken || !denker || screen !== 'game') return null;
    if (game.step.t === 'cardWindow' && (game.step.humanReady.includes(me) || (game.director !== me && !hasPlayableCard(game, me)))) return null;
    return think(denker, game, me, denkerPolitik);
  }, [game, denker, denkerPolitik, prefs.gedanken, me, screen]);
  useEffect(() => setTippOffen(false), [meinTipp]);

  const act = (a: Action) => {
    if (!game) return;
    if (meinTipp) {
      // compare my move with the bot's choice; remember the chances to see what my move changed
      setVergleich({ best: meinTipp.options[0], mine: matchOption(game, meinTipp, a), art: meinTipp.art });
      vorMeinemZug.current = chancen?.jetzt ?? null;
      setMeinungen([]);
    }
    try { setGame(ausfuehren(game, me, a)); setHalt(null); setError(''); sfx.click(); }
    catch (e) { if (e instanceof RuleError) setError(e.message); else throw e; }
  };

  const startGame = (p: Prefs) => {
    setPrefs(p);
    const botColors = PALETTE.map((c) => c.c).filter((c) => c !== p.color);
    const players = [
      { name: p.name, color: p.color, isBot: false },
      ...Array.from({ length: p.bots }, (_, i) => ({ name: BOT_NAMES[i], color: botColors[i], isBot: true })),
    ];
    const start = { players, targetVP: p.targetVP, variante: p.variante, seed: Math.floor(Math.random() * 2 ** 31) };
    const g = newGame(start);
    const gegner = p.gegner?.[p.variante] ?? 'regel';
    setGegnerDatei(gegner);
    save(GEGNER_KEY, gegner);
    aufzRef.current = neueAufzeichnung(start, gegner);
    save(AUFZ_KEY, aufzRef.current);
    setGedanke(null); setGedankenLog({}); setChancen(null); setMeinungen([]); setVergleich(null); vorMeinemZug.current = null;
    setHalt(null); haltVor.current = g; letztes.current = g;
    lastN.current = g.log.at(-1)?.n ?? 0;
    setGame(g);
    setScreen('game');
    if (istTouch()) vollbild();
  };

  // ---------------- screens
  if (screen === 'dedication') return <><Dedication onClose={() => { save(SEEN_KEY, true); setScreen('start'); }} /><Rotate /></>;
  if (screen === 'setup') return <><Setup prefs={prefs} gegnerOptionen={gegnerOptionen} onStart={startGame} onBack={() => setScreen('start')} /><Rotate /></>;
  if (screen === 'start' || !game) {
    return (
      <>
        <StartScreen
          canContinue={!!game && game.step.t !== 'gameOver'}
          onContinue={() => { setScreen('game'); if (istTouch()) vollbild(); }}
          onNew={() => setScreen('setup')}
          onDedication={() => setScreen('dedication')}
          onPhotos={() => setPhotos(true)}
          onRules={() => setRules(true)}
          onNotizen={() => setNotizListe(true)}
          anzahlNotizen={notizen.length}
        />
        {photos && <Photos onClose={() => setPhotos(false)} />}
        {notizListe && (
          <NotizListe
            notizen={notizen}
            onClose={() => setNotizListe(false)}
            onExport={() => herunterladen(`viria-notizen-${stempel()}.json`, notizen)}
            onAufzeichnung={aufzRef.current ? () => herunterladen(`viria-partie-${stempel()}.json`, aufzRef.current) : null}
            onLoeschen={() => { setNotizen([]); save(NOTIZ_KEY, []); }}
          />
        )}
        {rules && <RulesModal onClose={() => setRules(false)} />}
        <Rotate />
      </>
    );
  }

  // ---------------- game
  const s = game;
  const p = s.players[me];
  const st = s.step;
  const analyseNetz = referenz(varianteOf(s));
  const analyseStarten = () => { if (aufzRef.current) { setMenuOffen(false); setAnalyse(structuredClone(aufzRef.current)); } };
  const pz = chancen && prozente(chancen.jetzt), pzVor = chancen?.vorher && prozente(chancen.vorher);
  const chancenAnzeige = prefs.gedanken && brain && pz
    ? Object.fromEntries(pz.map((x, i) => [i, { p: x / 100, prev: pzVor ? pzVor[i] / 100 : undefined }])) : undefined;
  const reactionForMe = st.t === 'reaction' && waitingOn(s).includes(me);
  // decisions of the human that get their own view (the full board shrinks to a table)
  const decision = st.t === 'placeMutation' && waitingOn(s).includes(me) ? 'mutation'
    : st.t === 'cardWindow' && s.director === me ? 'director'
    : st.t === 'cardWindow' && !st.humanReady.includes(me) && hasPlayableCard(s, me) ? 'cards'
    : null;

  return (
    <div className="app">
      <div className="topbar">
        <PhaseBar s={s} />
        <button className="iconbtn" title="Game log" onClick={() => setShowLog(true)}>📜</button>
        <button className="iconbtn" title="Menu" onClick={() => setMenuOffen(true)}>☰</button>
      </div>
      <div className={`main ${decision ? 'focus' : ''}`}>
        <div className="left">
          <Scoreboard s={s} me={me} onInfo={setInfoCard} chancen={chancenAnzeige} />
          <EventFeed s={s} onOpen={() => setShowLog(true)} gedanken={prefs.gedanken ? gedankenLog : undefined} onThought={setGedankeZeigen} />
        </div>
        {decision && (
          <div className="decision-area">
            <MiniBoard s={s} me={me} />
            {decision === 'mutation' && <MutationDecision s={s} me={me} act={act} />}
            {decision === 'director' && <DirectorDecision s={s} me={me} act={act} onCard={setCardOpen} />}
            {decision === 'cards' && <CardsDecision s={s} me={me} act={act} onCard={setCardOpen} />}
            {prefs.gedanken && <ThoughtPanel inline s={s} me={me} hasBrain={!!brain} meineChance={chancenAnzeige?.[me].p} gedanke={gedanke} tipp={meinTipp} tippOffen={tippOffen}
              onTipp={() => setTippOffen(true)} vergleich={vergleich} meinungen={meinungen} />}
            <div className="error">{error}</div>
          </div>
        )}
        {!decision && <div style={{ position: 'relative', minHeight: 0, display: 'grid' }}>
          <Board s={s} onHint={setHint} />
          {ticker && ticker.n < 0 && !dice && <div className="ticker" key={ticker.n}>{ticker.text}</div>}
          {prefs.gedanken && <ThoughtPanel s={s} me={me} hasBrain={!!brain} meineChance={chancenAnzeige?.[me].p} gedanke={gedanke} tipp={meinTipp} tippOffen={tippOffen}
            onTipp={() => setTippOffen(true)} vergleich={vergleich} meinungen={meinungen} />}
        </div>}
        {!decision && <div className="side">
          {p.hand.length > 0 && (
            <div className="section">
              <div className="hand-cards">
                {p.hand.map((c) => (
                  <button key={c.id} className={`mini-card ${st.t === 'cardWindow' ? 'playable' : ''}`} onClick={() => setCardOpen(c)}>
                    <span className="k">personal card</span>
                    <span>{CARD_DEFS[c.kind].title}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
          <div className="section scroll">
            <Controls s={s} me={me} act={act} />
            <div className="error">{error}</div>
          </div>
        </div>}
      </div>

      {dice && <DiceOverlay dice={dice.entry.dice!} text={dice.entry.text} sym={dice.entry.sym}
        who={dice.entry.player !== undefined ? initial(s.players[dice.entry.player].name) : undefined}
        color={dice.entry.player !== undefined ? s.players[dice.entry.player].color : undefined} />}

      {halt && !dice && <PhaseSummary h={halt} me={me} onOk={() => setHalt(null)} />}
      {reactionForMe && !dice && !halt && <ReactionModal s={s} me={me} act={act} onInfo={setInfoCard} />}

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
            {hint === 'production' && <ProdTable />}
          </div>
        </div>
      )}
      {showLog && (
        <div className="overlay" onClick={() => setShowLog(false)}>
          <div className="modal" style={{ width: 520 }} onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => setShowLog(false)}>×</button>
            <h2>Game log</h2>
            <button className="btn ghost" style={{ marginBottom: 6 }} disabled={!aufzRef.current}
              onClick={() => herunterladen(`viria-partie-${stempel()}.json`, aufzRef.current)}>⬇ Download game record</button>
            <div className="log-list">
              {[...s.log].reverse().map((e) => (
                <div key={e.n} className={e.kind ?? ''} style={e.player !== undefined ? { borderLeft: `3px solid ${s.players[e.player].color}`, paddingLeft: 6 } : undefined}>{e.text}</div>
              ))}
            </div>
          </div>
        </div>
      )}
      {st.t === 'gameOver' && !dice && !analyse && (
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
              <button className="btn" disabled={!aufzRef.current} onClick={() => herunterladen(`viria-partie-${stempel()}.json`, aufzRef.current)}>⬇ Record</button>
              <button className="btn" disabled={!aufzRef.current || !analyseNetz} title={analyseNetz ? '' : 'Needs a trained network for this variant'} onClick={analyseStarten}>📊 Analyse</button>
              <button className="btn primary" onClick={() => setScreen('setup')}>Play again</button>
            </div>
          </div>
        </div>
      )}
      {analyse && analyseNetz && <AnalysisScreen rec={analyse} referenz={analyseNetz} schaetzer={schaetzer(varianteOf(s))} onClose={() => setAnalyse(null)} />}
      {gedankeZeigen && (
        <div className="overlay" onClick={() => setGedankeZeigen(null)}>
          <div className="modal" style={{ width: 400 }} onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => setGedankeZeigen(null)}>×</button>
            <h2><span style={{ color: s.players[gedankeZeigen.pid].color }}>{s.players[gedankeZeigen.pid].name}</span> weighed</h2>
            <p style={{ fontSize: 11.5, color: 'var(--ink-soft)', margin: '0 0 6px' }}>{gedankeZeigen.art === 'politik' ? 'How likely the bot plays each move (adds up to 100 %).' : 'Estimated chance to win the game after each move – not how likely the bot plays it.'}</p>
            <OptionBars options={gedankeZeigen.options} max={8} mark={gedankeZeigen.gewaehlt} art={gedankeZeigen.art} />
          </div>
        </div>
      )}
      {menuOffen && (
        <div className="overlay" onClick={() => setMenuOffen(false)}>
          <div className="modal" style={{ width: 300 }} onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => setMenuOffen(false)}>×</button>
            <h2>Menu</h2>
            <p style={{ fontSize: 12, color: 'var(--ink-soft)', margin: '0 0 8px' }}>{VARIANTEN_INFO[varianteOf(s)].titel} · first to {s.settings.targetVP} VP</p>
            <div className="menu-list">
              <button className="btn" onClick={() => { setMenuOffen(false); setRules(true); }}>How to play</button>
              <button className="btn" onClick={() => setPrefs({ ...prefs, sound: !prefs.sound })}>{prefs.sound ? '🔊 Sound on' : '🔇 Sound off'}</button>
              <button className="btn" onClick={() => setPrefs({ ...prefs, speed: prefs.speed === 'slow' ? 'normal' : prefs.speed === 'normal' ? 'fast' : 'slow' })}>
                Bot speed: {prefs.speed}
              </button>
              <button className="btn" onClick={() => setPrefs({ ...prefs, bestaetigen: bestaetigen === 'phase' ? 'zug' : bestaetigen === 'zug' ? 'nie' : 'phase' })}>
                Pause to confirm: {BESTAETIGEN_INFO[bestaetigen]}
              </button>
              <button className="btn" onClick={() => { setMenuOffen(false); vollbild(); }}>⛶ Fullscreen</button>
              <button className="btn" disabled={!aufzRef.current || !analyseNetz} onClick={analyseStarten}>📊 Analyse the game so far</button>
              <div className="menu-sep">Test helpers</div>
              <button className="btn" onClick={() => { setMenuOffen(false); setNotizOffen(true); }}>📝 Write a note</button>
              <button className="btn" onClick={() => { setPrefs({ ...prefs, gedanken: !prefs.gedanken }); setGedanke(null); }}>
                🧠 Bot thoughts: {prefs.gedanken ? 'on' : 'off'}
              </button>
              <button className="btn primary" onClick={() => { setMenuOffen(false); setScreen('start'); }}>Main menu</button>
            </div>
          </div>
        </div>
      )}
      {notizOffen && (
        <div className="overlay" onClick={() => setNotizOffen(false)}>
          <div className="modal" style={{ width: 460 }} onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => setNotizOffen(false)}>×</button>
            <h2>Note</h2>
            <p style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
              Saved together with the exact game situation (round {s.round}, move {aufzRef.current?.zuege.length ?? 0}),
              so it can be replayed and analysed later.
            </p>
            <textarea className="text-input" rows={4} autoFocus value={notizText} onChange={(e) => setNotizText(e.target.value)}
              placeholder="e.g. “Clade B did not attack although it had 12 viruses” or “button hard to find”" />
            <div className="btn-row" style={{ marginTop: 8 }}>
              <button className="btn ghost" onClick={() => setNotizOffen(false)}>Cancel</button>
              <button className="btn primary" onClick={notizSpeichern}>Save note</button>
            </div>
          </div>
        </div>
      )}
      {rules && <RulesModal onClose={() => setRules(false)} />}
      <Rotate />
    </div>
  );
}

function NotizListe({ notizen, onClose, onExport, onAufzeichnung, onLoeschen }: {
  notizen: Notiz[]; onClose: () => void; onExport: () => void; onAufzeichnung: (() => void) | null; onLoeschen: () => void;
}) {
  const [sicher, setSicher] = useState(false);
  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal" style={{ width: 560 }} onClick={(e) => e.stopPropagation()}>
        <button className="close" onClick={onClose}>×</button>
        <h2>Notes &amp; game records</h2>
        <div className="btn-row" style={{ marginBottom: 8 }}>
          <button className="btn primary" disabled={!notizen.length} onClick={onExport}>⬇ All notes ({notizen.length})</button>
          <button className="btn" disabled={!onAufzeichnung} onClick={() => onAufzeichnung?.()}>⬇ Last game record</button>
          {!sicher
            ? <button className="btn ghost" disabled={!notizen.length} onClick={() => setSicher(true)}>Delete notes…</button>
            : <button className="btn red" onClick={() => { onLoeschen(); setSicher(false); }}>Really delete all notes</button>}
        </div>
        <div className="log-list">
          {notizen.length === 0 && <p>No notes yet. During a game, tap 📝 to write one.</p>}
          {[...notizen].reverse().map((n, i) => (
            <div key={i}>
              <small style={{ color: 'var(--ink-soft)' }}>{n.zeit.slice(0, 16).replace('T', ' ')} · {VARIANTEN_INFO[n.variante].titel} · round {n.runde} · vs {n.gegner}</small><br />
              {n.text}
            </div>
          ))}
        </div>
      </div>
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
        <p><b>Each turn</b> one player is the director <DirectorIcon />: they draw a personal card (treatments in red happen immediately), everyone may play personal cards, then the director chooses a phase. Everyone plays that phase, the director with a bonus.</p>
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
