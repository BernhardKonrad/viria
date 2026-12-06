// Daten fuer das Kapitel "Verdeckte Information" (Ausarbeitung, 05.12.2026).
//
// Spielt Partien mit Regel-Bots und schreibt bei jeder k-ten Entscheidung eine Zeile:
// was das Netz sieht (observe, Stufe 2) und die WAHREN Haeuser der Gegner (in Sitzreihenfolge nach mir,
// so wie observe sie auflistet). Damit misst verdeckt_analyse.py, wie viel vom Haus der anderen man
// aus der aktuellen Sicht schaetzen kann – und wie viel nur ein Gedaechtnis wuesste.
//
//   npx esbuild training/verdeckt_daten.ts --bundle --platform=node --format=esm --outfile=training/build/verdeckt_daten.mjs
//   node training/build/verdeckt_daten.mjs <partien> <spieler> <jede_k_te> <seed> > daten.jsonl
import { newGame, applyAction } from '../src/engine/engine';
import { nextDecision, observe, ruleMoveFor } from '../src/engine/rl';

const [partien, spieler, jede, seed0] = process.argv.slice(2).map(Number);
let rngState = seed0 || 1;
const rnd = () => { rngState = (rngState * 16807) % 2147483647; return rngState / 2147483647; };
const out: string[] = [];
let zaehler = 0;

for (let g = 0; g < partien; g++) {
  let s = newGame({
    seed: seed0 * 1_000_003 + g, targetVP: 8, variante: 'original',
    players: Array.from({ length: spieler }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })),
  });
  for (let schritt = 0; schritt < 8000 && s.round <= 50; schritt++) {
    const d = nextDecision(s, rnd, 2);
    if (d.kind === 'over') break;
    let pid: number, action;
    if (d.kind === 'auto') { pid = d.pid; action = d.action; }
    else {
      pid = d.pid;
      if (zaehler++ % jede === 0) {
        const n = s.players.length;
        const haeuser = Array.from({ length: n - 1 }, (_, k) => s.players[(pid + 1 + k) % n].house);
        out.push(JSON.stringify({ g, runde: s.round, art: s.step.t, obs: observe(s, pid, 2).map((x) => Math.round(x * 1e4) / 1e4),
          haeuser, eigenes: s.players[pid].house }));
      }
      action = ruleMoveFor(s, pid, rnd);
    }
    s = applyAction(s, pid, action);
    if (s.log.length > 4) s.log = s.log.slice(-4);
  }
  if (out.length > 2000) { process.stdout.write(out.join('\n') + '\n'); out.length = 0; }
}
if (out.length) process.stdout.write(out.join('\n') + '\n');
