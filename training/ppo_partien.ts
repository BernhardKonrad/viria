// Partien Netz gegen Netz Zug fuer Zug ansehen (09.12.2026): Warum sind Partien unter PPO-Netzen so kurz?
//
//   npx esbuild training/ppo_partien.ts --bundle --platform=node --format=esm --outfile=training/build/ppo_partien.mjs
//   node training/build/ppo_partien.mjs <partien> <seed> <protokolle> <netz.json> [<netz.json> ...]   (ein Netz je Sitz)
//
// Ausgabe: die ersten <protokolle> Partien komplett (Spiel-Log + jede Netz-Entscheidung), danach je Partie eine
// JSON-Zeile (Runden, Sieger, Siegpunkte nach Herkunft, Haeufigkeit der Entscheidungen je Sitz).
import { readFileSync } from 'node:fs';
import { newGame, applyAction, victoryPoints } from '../src/engine/engine';
import { aktionLabel, besteErlaubte, forward, nextDecision, observe, stufeOf, toAction, type MLPWeights } from '../src/engine/rl';

const [partien, seed0, protokolle] = process.argv.slice(2, 5).map(Number);
const pfade = process.argv.slice(5);
const netze: MLPWeights[] = pfade.map((p) => JSON.parse(readFileSync(p, 'utf8')));
const namen = pfade.map((p) => p.split(/[\\/]/).pop()!.replace(/\.json$/, '').replace(/-bestes$/, ''));
const n = netze.length;
let rngState = seed0 || 1;
const rnd = () => { rngState = (rngState * 16807) % 2147483647; return rngState / 2147483647; };
const aus = (t: string) => process.stdout.write(t + '\n');

for (let g = 0; g < partien; g++) {
  let s = newGame({
    seed: seed0 * 1_000_003 + g, targetVP: 8, variante: 'original',
    players: Array.from({ length: n }, (_, i) => ({ name: `${namen[i]}#${i}`, color: '#000', isBot: true })),
  });
  const voll = g < protokolle;
  if (voll) aus(`\n==================== Partie ${g} (${namen.join(' / ')}) ====================`);
  const zaehler: Record<string, number>[] = Array.from({ length: n }, () => ({}));
  let gesehen = 0, runde = 0;
  // Viren im Haus: Zu- und Abgaenge je Sitz nach Ursache (eigene Aktion bzw. "durch <Aktion>" eines anderen Sitzes)
  const viren: Record<string, number>[] = Array.from({ length: n }, () => ({}));
  const zellen: Record<string, number>[] = Array.from({ length: n }, () => ({}));
  for (let schritt = 0; schritt < 8000 && s.round <= 50; schritt++) {
    const d = nextDecision(s, rnd, 2);
    if (d.kind === 'over') break;
    let action;
    if (d.kind === 'auto') action = d.action;
    else {
      const w = netze[d.pid];
      const idx = besteErlaubte(s, d.pid, forward(w, observe(s, d.pid, stufeOf(w))), stufeOf(w));
      const label = aktionLabel(s, d.pid, idx);
      const art = label.replace(/\d+/g, '#');
      zaehler[d.pid][art] = (zaehler[d.pid][art] ?? 0) + 1;
      if (voll) aus(`      [${s.players[d.pid].name}] ${s.step.t}: ${label}`);
      action = toAction(s, d.pid, idx)!;
      // ZAHL=<sitz>:<n> erzwingt fuer einen Sitz eine Transitionszahl (Experiment: liegt die Staerke nur an der Zahl?)
      const zw = process.env.ZAHL?.split(':').map(Number);
      if (zw && d.pid === zw[0] && action.type === 'chooseTransitionNumber') action = { ...action, n: zw[1] };
    }
    const vorher = s.players.map((p) => ({ h: p.house, i: p.infected, pr: p.productive, l: p.latent }));
    const pid0 = d.pid;
    const karte = action.type === 'playCard' ? s.players[pid0].hand.find((c) => c.id === (action as { cardId: number }).cardId)?.kind : '';
    s = applyAction(s, d.pid, action);
    s.players.forEach((p, i) => {
      const ursache = (i === pid0 ? '' : 'durch ') + action.type + (karte ? ':' + karte : '');
      const dh = p.house - vorher[i].h;
      if (dh) viren[i][(dh > 0 ? '+ ' : '- ') + ursache] = (viren[i][(dh > 0 ? '+ ' : '- ') + ursache] ?? 0) + dh;
      for (const [k, v] of [['inf', p.infected - vorher[i].i], ['prod', p.productive - vorher[i].pr], ['lat', p.latent - vorher[i].l]] as const)
        if (v) zellen[i][`${k}${v > 0 ? '+' : '-'} ${ursache}`] = (zellen[i][`${k}${v > 0 ? '+' : '-'} ${ursache}`] ?? 0) + v;
    });
    if (voll && s.round !== runde) {
      runde = s.round;
      aus(`--- Runde ${runde}: ` + s.players.map((p) =>
        `${p.name} VP ${victoryPoints(s, p.id)} (lat ${p.latent} trans ${p.transmitted} sup ${p.superViruses.length}) Haus ${p.house} inf ${p.infected} prod ${p.productive}`).join(' | '));
    }
    for (const e of s.log) {
      if (e.n <= gesehen) continue;
      gesehen = e.n;
      if (voll) aus(`   ${e.text}`);
    }
  }
  const st = s.step;
  aus(JSON.stringify({
    g, runden: s.round, sieger: st.t === 'gameOver' ? st.winner : -1,
    vp: s.players.map((p) => victoryPoints(s, p.id)),
    latent: s.players.map((p) => p.latent), transmitted: s.players.map((p) => p.transmitted),
    supers: s.players.map((p) => p.superViruses.length), zaehler, viren, zellen,
  }));
}
