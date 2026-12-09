// Spielstil-Analyse fuer das Kapitel "Strategien" der Ausarbeitung (09.12.2026).
//
// Ein Auftrag = eine Aufstellung (ein Netz oder 'regel'/'zufall' je Rolle), N Partien. Die Rollen wandern reihum ueber
// die Sitze (Rolle r sitzt in Partie g auf Sitz (r+g) mod n), damit der Sitzvorteil herausfaellt. Gezaehlt wird je Rolle:
// Siege, Siegpunkte nach Herkunft, Transitionszahl, Phasenwahl als Regisseur, Angriffe (Groesse, Treffer), Gebote und
// Uebertragungen, Produktion, Mutationen, Karten, Viren- und Zellfluesse nach Ursache, Siegpunkte je Runde.
//
//   npx esbuild training/stil_analyse.ts --bundle --platform=node --format=esm --outfile=training/build/stil_analyse.mjs
//   node training/build/stil_analyse.mjs <modell-ordner> '<auftrag als JSON>'  -> eine JSON-Zeile auf stdout
//
// Auftrag: {"id": "...", "netze": ["ppohaupt1-bestes", "regel", ...], "spiele": 400, "seed": 1,
//           "ziel": 8, "zwang": {"0": 1}, "klammer": [5, 16], "protokoll": "datei.txt"}
//   zwang:    Rolle -> erzwungene Transitionszahl (Experiment "liegt es an der Zahl?")
//   klammer:  Regelvariante "Transitionszahl nur lo..hi" fuer ALLE (gewaehlte Zahl wird in den Bereich geschoben)
//   ziel:     Siegpunktziel (Regelvariante)
//   protokoll: erste Partie Zug fuer Zug in diese Datei
import { readFileSync, writeFileSync } from 'node:fs';
import { newGame, applyAction, victoryPoints } from '../src/engine/engine';
import {
  aktionLabel, besteErlaubte, forward, legalMask, nextDecision, observe, ruleMoveFor, stufeOf, toAction, type MLPWeights,
} from '../src/engine/rl';
import type { Action, GameState } from '../src/engine/types';

const [ordner, auftragText] = process.argv.slice(2);
const A = JSON.parse(auftragText) as {
  id: string; netze: string[]; spiele: number; seed: number; ziel?: number;
  zwang?: Record<string, number>; klammer?: [number, number]; protokoll?: string;
};
const n = A.netze.length;
const netze: (MLPWeights | null)[] = A.netze.map((x) =>
  x === 'regel' || x === 'zufall' ? null : JSON.parse(readFileSync(`${ordner}/${x}.json`, 'utf8')));
let rngState = A.seed || 1;
const rnd = () => { rngState = (rngState * 16807) % 2147483647; return rngState / 2147483647; };

const c: Record<string, number>[] = Array.from({ length: n }, () => ({}));
const plus = (r: number, k: string, v = 1) => { c[r][k] = (c[r][k] ?? 0) + v; };

function zug(s: GameState, pid: number, rolle: number): { action: Action; label: string } {
  const name = A.netze[rolle];
  if (name === 'zufall') {
    const m = legalMask(s, pid, 2); const erlaubt: number[] = [];
    m.forEach((x, i) => { if (x) erlaubt.push(i); });
    const idx = erlaubt[Math.floor(rnd() * erlaubt.length)];
    return { action: toAction(s, pid, idx)!, label: aktionLabel(s, pid, idx) };
  }
  const w = netze[rolle];
  if (!w) { const a = ruleMoveFor(s, pid, rnd); return { action: a, label: a.type }; }
  const idx = besteErlaubte(s, pid, forward(w, observe(s, pid, stufeOf(w))), stufeOf(w));
  return { action: toAction(s, pid, idx)!, label: aktionLabel(s, pid, idx) };
}

const protokoll: string[] = [];
for (let g = 0; g < A.spiele; g++) {
  const rolleVon = (sitz: number) => (sitz - g % n + n) % n;      // Sitz -> Rolle
  let s = newGame({
    seed: A.seed * 1_000_003 + g, targetVP: A.ziel ?? 8, variante: 'original',
    players: Array.from({ length: n }, (_, sitz) => ({ name: `${A.netze[rolleVon(sitz)]}#${sitz}`, color: '#000', isBot: true })),
  });
  const voll = g === 0 && !!A.protokoll;
  let gesehen = 0, runde = s.round;
  for (let schritt = 0; schritt < 8000 && s.round <= 50; schritt++) {
    const d = nextDecision(s, rnd, 2);
    if (d.kind === 'over') break;
    const pid = d.pid, r = rolleVon(pid), st = s.step.t;
    let action: Action, label = '';
    if (d.kind === 'auto') action = d.action;
    else {
      ({ action, label } = zug(s, pid, r));
      if (action.type === 'chooseTransitionNumber') {
        let z = A.zwang?.[String(r)] ?? action.n;
        if (A.klammer) z = Math.min(A.klammer[1], Math.max(A.klammer[0], z));
        action = { ...action, n: z };
        plus(r, `tz=${z}`);
      }
      if (voll) protokoll.push(`      [${s.players[pid].name}] ${st}: ${label}`);
      plus(r, `akt:${action.type}@${st}`);
      const dir = pid === s.director;
      switch (action.type) {
        case 'choosePhase': plus(r, `phase:${action.phase}`); break;
        case 'bid': plus(r, dir ? 'gebote_dir' : 'gebote'); plus(r, dir ? 'gebot_summe_dir' : 'gebot_summe', action.amount);
          if (action.amount === 0) plus(r, dir ? 'gebot0_dir' : 'gebot0'); break;
        case 'placeMutation': for (const [b, v] of Object.entries(action.alloc)) if (v) plus(r, `mut:${b}`, v); break;
        case 'playCard': { const k = s.players[pid].hand.find((x) => x.id === action.cardId)?.kind ?? '?'; plus(r, `karte:${k}`); break; }
        case 'transitionChoose': plus(r, `tchoose:${action.to}`); break;
        case 'react': plus(r, action.cardId === null ? 'react:nein' : 'react:schutz'); break;
        default: break;
      }
    }
    const vorher = s.players.map((p) => ({ h: p.house, i: p.infected, pr: p.productive, l: p.latent, t: p.transmitted, sv: p.superViruses.length }));
    const karte = action.type === 'playCard' ? s.players[pid].hand.find((x) => x.id === (action as { cardId: number }).cardId)?.kind : '';
    s = applyAction(s, pid, action);
    s.players.forEach((p, i) => {
      const ri = rolleVon(i);
      const ursache = (i === pid ? '' : 'durch ') + action.type + (karte ? ':' + karte : '');
      const dh = p.house - vorher[i].h;
      if (dh) plus(ri, `v${dh > 0 ? '+' : '-'}:${ursache}`, dh);
      for (const [k, v] of [['inf', p.infected - vorher[i].i], ['prod', p.productive - vorher[i].pr], ['lat', p.latent - vorher[i].l]] as const)
        if (v) plus(ri, `z:${k}${v > 0 ? '+' : '-'}:${ursache}`, v);
      if (p.transmitted > vorher[i].t) { plus(ri, 'uebertragung'); plus(ri, 'uebertragung_kosten', -Math.min(0, dh)); }
      if (action.type === 'attackDirect' && i === pid) {
        plus(ri, `angriff:${action.size}`);
        if (p.infected > vorher[i].i) plus(ri, `treffer:${action.size}`);
      }
    });
    if (s.round !== runde) {          // Siegpunkte am Ende jeder Runde
      for (let i = 0; i < n; i++) { plus(rolleVon(i), `vp_r${runde}`, victoryPoints(s, i)); plus(rolleVon(i), `n_r${runde}`); }
      runde = s.round;
      if (voll) protokoll.push(`--- Runde ${runde}: ` + s.players.map((p) =>
        `${p.name} VP ${victoryPoints(s, p.id)} (lat ${p.latent} trans ${p.transmitted} sup ${p.superViruses.length}) Haus ${p.house} inf ${p.infected} prod ${p.productive}`).join(' | '));
    }
    if (voll) for (const e of s.log) { if (e.n > gesehen) { gesehen = e.n; protokoll.push(`   ${e.text}`); } }
    if (!voll && s.log.length > 20) s.log = s.log.slice(-5);
  }
  const st = s.step;
  const sieger = st.t === 'gameOver' ? st.winner : -1;
  for (let i = 0; i < n; i++) {
    const r = rolleVon(i), p = s.players[i];
    const sup = p.superViruses.length, vp = victoryPoints(s, i);
    plus(r, 'partien'); plus(r, 'runden', s.round);
    plus(r, 'vp', vp); plus(r, 'vp_latent', p.latent); plus(r, 'vp_uebertragen', p.transmitted);
    plus(r, 'vp_super', sup); plus(r, 'vp_resistenz', vp - p.latent - p.transmitted - sup);
    if (i === sieger) {
      plus(r, 'siege'); plus(r, 'sieg_latent', p.latent); plus(r, 'sieg_uebertragen', p.transmitted);
      plus(r, 'sieg_super', sup); plus(r, 'sieg_resistenz', vp - p.latent - p.transmitted - sup);
    }
    if (sieger < 0) plus(r, 'abbruch');
  }
}
if (A.protokoll) writeFileSync(A.protokoll, protokoll.join('\n') + '\n');
process.stdout.write(JSON.stringify({ ...A, protokoll: undefined, rollen: A.netze.map((x, r) => ({ netz: x, c: c[r] })) }) + '\n');
