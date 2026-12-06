// Daten fuer das Kapitel "Zufall" (Ausarbeitung, 05.12.2026): Wie sehr entscheiden die Wuerfel?
//
// Gleich starke Spieler (lauter Regel-Bots) – je Partie und Spieler das "Wuerfelglueck": mittlere Abweichung der
// Angriffs- und Produktionswuerfe vom Erwartungswert (bei beiden ist hoeher besser). Ausgabe: eine JSON-Zeile je Partie.
//
//   npx esbuild training/glueck_daten.ts --bundle --platform=node --format=esm --outfile=training/build/glueck_daten.mjs
//   node training/build/glueck_daten.mjs <partien> <spieler> <seed>
import { newGame, applyAction, victoryPoints } from '../src/engine/engine';
import { nextDecision, ruleMoveFor } from '../src/engine/rl';

const [partien, spieler, seed0] = process.argv.slice(2).map(Number);
let rngState = seed0 || 1;
const rnd = () => { rngState = (rngState * 16807) % 2147483647; return rngState / 2147483647; };
const E_MAX2 = 13.825;          // Erwartungswert des groesseren von zwei W20 (Director produziert mit zwei Wuerfeln)
const zeilen: string[] = [];

for (let g = 0; g < partien; g++) {
  let s = newGame({
    seed: seed0 * 1_000_003 + g, targetVP: 8, variante: 'original',
    players: Array.from({ length: spieler }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })),
  });
  const summe = Array(spieler).fill(0), anzahl = Array(spieler).fill(0);
  const angriffe = Array(spieler).fill(0), treffer = Array(spieler).fill(0);
  let gesehen = 0;
  for (let schritt = 0; schritt < 8000 && s.round <= 50; schritt++) {
    const d = nextDecision(s, rnd, 2);
    if (d.kind === 'over') break;
    const action = d.kind === 'auto' ? d.action : ruleMoveFor(s, d.pid, rnd);
    s = applyAction(s, d.pid, action);
    for (const e of s.log) {
      if (e.n <= gesehen) continue;
      gesehen = e.n;
      if (e.kind !== 'dice' || e.player === undefined || !e.dice || !e.sym) continue;
      const a = e.sym[0] as { i?: string }, b = e.sym[1] as { i?: string };
      if (a?.i === 'virus' && b?.i === 'die') {            // Angriff aus dem Haus: ein W20, hoeher ist besser
        summe[e.player] += e.dice[0] - 10.5; anzahl[e.player]++;
        angriffe[e.player]++; treffer[e.player] += e.sym.some((x) => typeof x === 'string' && x.includes('≥')) ? 1 : 0;
      } else if (a?.i === 'productive' && e.text.includes('produces')) {   // Produktion: ein oder zwei W20 (Maximum zaehlt)
        const r = Math.max(...e.dice);
        summe[e.player] += r - (e.dice.length === 2 ? E_MAX2 : 10.5); anzahl[e.player]++;
      }
    }
    if (s.log.length > 50) s.log = s.log.slice(-10);
  }
  const st = s.step;
  zeilen.push(JSON.stringify({
    g, spieler, runden: s.round, sieger: st.t === 'gameOver' ? st.winner : -1,
    glueck: summe.map((x, i) => (anzahl[i] ? x / anzahl[i] : 0)), wuerfe: anzahl, angriffe, treffer,
    vp: s.players.map((p) => victoryPoints(s, p.id)),
  }));
}
process.stdout.write(zeilen.join('\n') + '\n');
