# Viria – Reinforcement Learning

Lernende Bot-Gegner für Viria. Aufbauend auf `TicTacToe_RL_Review/korrigiert`
(numpy-MLP mit Adam, Ringpuffer, Double-DQN).

```
TypeScript-Engine (src/engine)  ──  env_server.ts (Node, viele Partien parallel)
                                         │  JSON-Zeilen über stdin/stdout
Python (training/)              ──  viria_env.py → train_dqn.py (Double-DQN, Self-Play)
                                         │  Gewichte als JSON
App (src/engine/rl.ts)          ──  NeuralBot: gleicher Merkmalsvektor, Forward-Pass im Browser
```

Die Spielregeln existieren nur einmal (in der Engine). Merkmale (`observe`), Aktionskatalog
(`ACTIONS`, 42 Aktionen) und Legalitätsmaske (`legalMask`) stehen in `src/engine/rl.ts` und
werden von Training und App gemeinsam benutzt.

## Ablauf
```
npm run build:env                      # Viria-Ordner: Umgebungsserver bauen
cd training
python train_dqn.py --spiele 20000     # trainieren; misst regelmäßig gegen die Regel-Bots
```
Das beste Modell landet in `public/models/viria-dqn.json` und erscheint in der App unter
„Opponent brain → Neural“. Lernkurve: `ergebnisse/verlauf.csv`.

## Stufe 1 (jetzt)
Das Netz trifft die Kernentscheidungen: Phasenwahl als Director, alle Aktionen in den Phasen,
Gebote. Karten, Protection, Mutationsverteilung und Transitionszahl macht weiter der Regel-Bot.

Training: reines Self-Play (alle Sitze = dasselbe Netz, ε-greedy). Die Regel-Bots dienen nur
als Messlatte (Siegquote eines Netz-Spielers gegen Regel-Bots; Zufall = 1/n).
