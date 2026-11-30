"""Double-DQN im Self-Play fuer Viria (Stufe 1: Kern-Entscheidungen).

Was gegenueber TicTacToe (c_dqn_selfplay.py) anders ist – Details in der Ausarbeitung:

1. Mehrspieler statt Zwei-Personen-Nullsummenspiel
   -> kein Negamax-Trick (y = r - max Q(-s')). Jeder Sitz hat seine EIGENE Trajektorie:
      Uebergang = (meine Beobachtung, meine Aktion, Belohnung, meine NAECHSTE Beobachtung).
      Alles, was dazwischen passiert (Zuege der anderen, Wuerfel, Karten), gehoert zur Umgebung.
      Ziel: y = r + gamma * (1 - done) * Q_target(s', argmax_legal Q_online(s'))
2. Zufall und verdeckte Information -> der Agent sieht nur seine Sicht (observe() in rl.ts).
3. Belohnung erst am Spielende (+1 Sieg, -1/(n-1) sonst). Damit das Signal schneller
   zurueckfliesst: potentialbasiertes Shaping F = gamma*Phi(s') - Phi(s), Phi = k * VP/Ziel.
   (Ng, Harada, Russell 1999: aendert die optimale Strategie NICHT.)
4. Legalitaetsmaske: illegale Aktionen bekommen -inf, bei Auswahl UND im Ziel.

Aufruf (im Ordner training/):
    python train_dqn.py --spiele 20000
Messung: Siegquote eines Agenten gegen Regel-Bots (Zufall waere 1/n).
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from nn import MLP
from replay import ReplayBuffer
from viria_env import VieleViria

HIER = os.path.dirname(os.path.abspath(__file__))
ERG = os.path.join(HIER, 'ergebnisse')
MODELL_APP = os.path.join(ERG, 'bestes.json')   # in die App kommt ein Modell nur per modell_uebernehmen.py


def maskiere(Q, M):
    return np.where(M, Q, -np.inf)


def berechne_ziel(online, target, R, S2, M2, D, gamma):
    """Double-Q: Online-Netz WAEHLT die beste legale Aktion in s', Target-Netz BEWERTET sie."""
    a_stern = maskiere(online.forward(S2), M2).argmax(axis=1)
    v = target.forward(S2)[np.arange(len(S2)), a_stern]
    return R + gamma * (1.0 - D) * v


def bewerte(online, spiele=150, spieler=3, seed=999):
    """Greedy-Agent auf Sitz 0 gegen Regel-Bots. Liefert Siegquote."""
    env = VieleViria(envs=min(spiele, 50), spieler=spieler, seed=seed, lerner=[0])
    anfragen, _ = env.reset()
    siege = gespielt = 0
    runden = []
    while gespielt < spiele:
        X = np.stack([a['obs'] for a in anfragen])
        M = np.stack([a['mask'] for a in anfragen])
        aktionen = maskiere(online.forward(X), M).argmax(axis=1)
        anfragen, beendet = env.step(aktionen)
        for e in beendet:
            gespielt += 1
            siege += e['winner'] == 0
            runden.append(e['rounds'])
    env.close()
    return siege / gespielt, float(np.mean(runden))


def trainiere(spiele=20000, envs=64, spieler=(2, 3, 4), groessen=(128, 128), lr=5e-4, gamma=0.99,
              batch=256, schritte_pro_zug=1, sync_alle=1000, eps_start=1.0, eps_ende=0.05,
              shaping=0.5, puffer_groesse=200_000, aufwaermen=5000, bewerte_alle=1000,
              bewertungs_spiele=150, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(ERG, exist_ok=True)
    env = VieleViria(envs=envs, spieler=list(spieler), seed=seed + 1)
    anfragen, _ = env.reset()
    obs_dim, n_akt = env.obs_dim, env.n_aktionen
    online = MLP((obs_dim, *groessen, n_akt), lr=lr, seed=seed)
    target = MLP((obs_dim, *groessen, n_akt), seed=seed)
    target.kopiere_von(online)
    puffer = ReplayBuffer(puffer_groesse, obs_dim, n_akt, seed=seed)

    offen = {}             # (env, pid) -> (obs, aktion, phi)
    gespielt, schritte, t0 = 0, 0, time.time()
    naechste_bewertung, beste = bewerte_alle, -1.0
    verlauf = []
    phi = lambda a: shaping * a['vp'] / a['target']
    leer_obs, leer_mask = np.zeros(obs_dim, np.float32), np.ones(n_akt, bool)

    while gespielt < spiele:
        eps = max(eps_ende, eps_start - (eps_start - eps_ende) * gespielt / (0.5 * spiele))
        X = np.stack([a['obs'] for a in anfragen])
        M = np.stack([a['mask'] for a in anfragen])
        gierig = maskiere(online.forward(X), M).argmax(axis=1)
        aktionen = []
        for k, a in enumerate(anfragen):
            if rng.random() < eps:
                aktionen.append(int(rng.choice(np.flatnonzero(a['mask']))))
            else:
                aktionen.append(int(gierig[k]))
        # vorherige Entscheidung desselben Sitzes abschliessen (nicht-terminaler Uebergang)
        for a, akt in zip(anfragen, aktionen):
            key = (a['env'], a['pid'])
            if key in offen:
                s0, a0, phi0 = offen[key]
                puffer.add(s0, a0, gamma * phi(a) - phi0, a['obs'], a['mask'], False)
            offen[key] = (a['obs'], akt, phi(a))

        anfragen, beendet = env.step(aktionen)

        # Spielende: fuer jeden Sitz terminaler Uebergang mit Endbelohnung (Phi(Ende) = 0)
        for e in beendet:
            gespielt += 1
            for pid in range(e['players']):
                key = (e['env'], pid)
                if key in offen:
                    s0, a0, phi0 = offen.pop(key)
                    puffer.add(s0, a0, e['rewards'][pid] - phi0, leer_obs, leer_mask, True)

        if len(puffer) >= aufwaermen:
            for _ in range(schritte_pro_zug):
                S, A, R, S2, M2, D = puffer.sample(batch)
                Y = berechne_ziel(online, target, R, S2, M2, D, gamma)
                online.trainiere_aktionen(S, A, Y)
                schritte += 1
                if schritte % sync_alle == 0:
                    target.kopiere_von(online)

        if gespielt >= naechste_bewertung:
            naechste_bewertung += bewerte_alle
            quote3, runden = bewerte(online, spiele=bewertungs_spiele, spieler=3)
            quote2, _ = bewerte(online, spiele=bewertungs_spiele, spieler=2, seed=777)
            q0 = online.forward(X[:1])[0][M[0]]
            zeile = dict(spiele=gespielt, sekunden=round(time.time() - t0), eps=round(eps, 3),
                         sieg_3sp=round(quote3, 3), sieg_2sp=round(quote2, 3), runden=round(runden, 1),
                         q_bereich=f'{q0.min():+.2f}..{q0.max():+.2f}', puffer=len(puffer), gradschritte=schritte)
            verlauf.append(zeile)
            print('  ' + ', '.join(f'{k} {v}' for k, v in zeile.items()), flush=True)
            if quote3 + quote2 > beste:
                beste = quote3 + quote2
                online.speichern(os.path.join(ERG, 'viria_dqn_bestes.npz'))
                os.makedirs(os.path.dirname(MODELL_APP), exist_ok=True)
                online.exportiere_json(MODELL_APP, meta=dict(spiele=gespielt, sieg_3sp=quote3, sieg_2sp=quote2,
                                                             algorithmus='Double-DQN Self-Play, Stufe 1'))
    env.close()
    with open(os.path.join(ERG, 'verlauf.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(verlauf[0].keys()))
        w.writeheader()
        w.writerows(verlauf)
    online.speichern(os.path.join(ERG, 'viria_dqn_letztes.npz'))
    return online, verlauf


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--spiele', type=int, default=20000)
    p.add_argument('--envs', type=int, default=64)
    p.add_argument('--bewerte-alle', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    trainiere(spiele=a.spiele, envs=a.envs, bewerte_alle=a.bewerte_alle, seed=a.seed)
