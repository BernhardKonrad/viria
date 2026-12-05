// Experiment (05.12.2026): Is "End turn" instead of "Produce" in the production phase ever good?
// Hard network (stage 2) plays itself. Mode "freq": count how often the net ends its turn while it could
// produce, with the Q gap and the situation. Mode "ab": in each game ONE seat (rotating) may not end its
// turn while "produce" is legal in the production phase; same seed for all rotations.
//   node training/build/produktion_test.mjs <modell.json> <spieler> <spiele> <seed> [ab|freq]
// Output: one JSON line at the end.
import * as fs from 'node:fs';
import { applyAction, newGame, supply, productionModifier, victoryPoints, hasActive } from '../src/engine/engine';
import { forward, nextDecision, observe, toAction, besteErlaubte, stufeOf, type MLPWeights } from '../src/engine/rl';
import type { GameState, PlayerId } from '../src/engine/types';

Error.stackTraceLimit = 0;
const [pfad, nStr, spieleStr, seedStr, modus = 'ab'] = process.argv.slice(2);
const w = JSON.parse(fs.readFileSync(pfad, 'utf8')) as MLPWeights;
const stufe = stufeOf(w);
const N = Number(nStr), SPIELE = Number(spieleStr), SEED = Number(seedStr);
const END = 15, PROD = 20;

interface Fall { prod: number; dir: boolean; supply: number; mod: number; house: number; vp: number; maxGegnerVp: number; runde: number; protease: boolean; q: number; schonProduziert: boolean }
const faelle: Fall[] = [];   // net chose endTurn while produce was legal
let prodEntscheidungen = 0, endGewaehlt = 0, erzwungen = 0;
const qLuecken: number[] = [];   // q(produce) - q(endTurn) at every such decision

function spiele(seed: number, maskSeat: number): { winner: number; runden: number } {
  let s: GameState = newGame({ seed, targetVP: 8, variante: 'original',
    players: Array.from({ length: N }, (_, i) => ({ name: `P${i}`, color: '#000', isBot: true })) });
  for (let k = 0; k < 8000; k++) {
    if (s.step.t === 'gameOver') return { winner: s.step.winner, runden: s.round };
    if (s.round > 50) return { winner: -1, runden: s.round };
    const d = nextDecision(s, Math.random, stufe);
    if (d.kind === 'over') return { winner: (s.step as { winner: number }).winner, runden: s.round };
    if (d.kind === 'auto') { s = applyAction(s, d.pid, d.action); continue; }
    const pid = d.pid as PlayerId;
    const q0 = forward(w, observe(s, pid, stufe));
    const q = Float64Array.from(q0);
    const st = s.step;
    const prodLegal = st.t === 'phaseTurn' && st.phase === 'production' && s.players[pid].productive > 0
      && (() => { try { applyAction(s, pid, { type: 'produce' }); return true; } catch { return false; } })();
    if (prodLegal && st.t === 'phaseTurn') {
      prodEntscheidungen++;
      qLuecken.push(q[PROD] - q[END]);
      if (pid === maskSeat) q[END] = -Infinity;
    }
    let idx = besteErlaubte(s, pid, q, stufe);
    if (prodLegal && st.t === 'phaseTurn' && maskSeat < 0) {
      // frequency mode: did the net end its turn although it could produce?
      if (idx === END) {
        endGewaehlt++;
        const p = s.players[pid];
        faelle.push({ prod: p.productive, dir: pid === s.director, supply: supply(s, p), mod: productionModifier(s, pid),
          house: p.house, vp: victoryPoints(s, pid), maxGegnerVp: Math.max(...s.players.filter((x) => x.id !== pid).map((x) => victoryPoints(s, x.id))),
          runde: s.round, protease: hasActive(s, 'protease'), q: q[PROD] - q[END], schonProduziert: st.didMain });
      }
    }
    if (prodLegal && pid === maskSeat && besteErlaubte(s, pid, q0, stufe) === END) erzwungen++;
    s = applyAction(s, pid, toAction(s, pid, idx)!);
    if (s.log.length > 4) s.log = s.log.slice(-4);
  }
  return { winner: -1, runden: s.round };
}

const t0 = Date.now();
if (modus === 'freq') {
  let unentschieden = 0;
  for (let g = 0; g < SPIELE; g++) if (spiele(SEED * 1_000_003 + g, -1).winner < 0) unentschieden++;
  qLuecken.sort((a, b) => a - b);
  console.log(JSON.stringify({ modus, N, spiele: SPIELE, prodEntscheidungen, endGewaehlt, unentschieden,
    qMedian: qLuecken[qLuecken.length >> 1], faelle, sek: (Date.now() - t0) / 1000 }));
} else {
  // ab: every seed is played N times, the masked seat rotates; wins of the masked seat vs expected 1/N
  let siegeMaske = 0, partien = 0, ohneSieger = 0;
  const siegeProSitz = Array(N).fill(0);
  for (let g = 0; g < SPIELE; g++) {
    const seed = SEED * 1_000_003 + g;
    for (let m = 0; m < N; m++) {
      const r = spiele(seed, m);
      partien++;
      if (r.winner < 0) ohneSieger++;
      else { siegeProSitz[r.winner]++; if (r.winner === m) siegeMaske++; }
    }
  }
  console.log(JSON.stringify({ modus, N, seeds: SPIELE, partien, siegeMaske, ohneSieger, siegeProSitz, erzwungen,
    prodEntscheidungen, sek: (Date.now() - t0) / 1000 }));
}
