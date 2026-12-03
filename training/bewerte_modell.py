"""Ein gespeichertes Modell in einer Spielvariante gegen Regel-Bots (oder ein anderes Modell) messen.

    python training/bewerte_modell.py <modell.json> [--variante minimal] [--spiele 300] [--gegner regel|<modell.json>]

Ausgabe: Siegquote eines Netz-Spielers (Sitz ausgelost, gierig) bei 2, 3 und 4 Spielern, mit Vergleich zum Zufall
und einem 95-%-Intervall (Normalnaeherung).
"""
import argparse
import math

import numpy as np

from nn import MLP
from train_dqn import maskiere
from viria_env import MehrereProzesse


def miss(netz, n, spiele=300, gegner='regel', variante='original', prozesse=4, seed=777, abbruch_datei=None):
    """Siegquote des Netzes (ein ausgeloster Sitz, gierig) gegen n-1 Gegner. -> (quote, 95%-Halbbreite, mittlere Runden)

    Unverzerrt (seit 03.12.2026): jede parallele Partie-Bahn spielt genau k Partien, gezaehlt werden genau diese.
    Frueher zaehlten die ersten `spiele` fertigen Partien aller Bahnen; kurze Partien waren dadurch ueberrepraesentiert.
    Es werden mindestens `spiele` Partien (auf ein Vielfaches der Bahnen aufgerundet)."""
    stufe = 1 if netz.groessen[-1] == 42 else 2
    k = max(1, math.ceil(spiele / (prozesse * 32)))           # Partien je Bahn
    envs = max(1, math.ceil(spiele / (prozesse * k)))         # Bahnen je Prozess
    env = MehrereProzesse(prozesse, envs, spieler=n, seed=seed + n,
                          lerner='zufall1', stufe=stufe, gegner=gegner, variante=variante,
                          pool=[(gegner, 1)], abbruch_datei=abbruch_datei)   # Sitz ausgelost: der erste Platz hat einen Vorteil
    anfragen, _ = env.reset()
    gezaehlt = [0] * (prozesse * envs)
    siege, runden = 0, []
    while min(gezaehlt) < k:
        X = np.stack([q['obs'] for q in anfragen])
        M = np.stack([q['mask'] for q in anfragen])
        anfragen, beendet = env.step(maskiere(netz.forward(X), M).argmax(axis=1))
        for e in beendet:
            if gezaehlt[e['env']] < k:
                gezaehlt[e['env']] += 1
                siege += e['winner'] in e['lerner']
                runden.append(e['rounds'])
    env.close()
    q = siege / len(runden)
    return q, 1.96 * math.sqrt(q * (1 - q) / len(runden)), float(np.mean(runden))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('modell')
    p.add_argument('--variante', choices=['minimal', 'basis2011', 'original'], default='original')
    p.add_argument('--spiele', type=int, default=300)
    p.add_argument('--gegner', default='regel')
    p.add_argument('--prozesse', type=int, default=4)
    a = p.parse_args()
    netz = MLP.aus_json(a.modell)
    stufe = 1 if netz.groessen[-1] == 42 else 2
    print(f'{a.modell}  (Stufe {stufe})  Variante {a.variante}  gegen {a.gegner}')
    for n in (2, 3, 4):
        q, pm, runden = miss(netz, n, a.spiele, a.gegner, a.variante, a.prozesse)
        print(f'  {n} Spieler: {100 * q:5.1f} % ± {100 * pm:.0f}  (Zufall {100 / n:.0f} %), im Mittel {runden:.1f} Runden',
              flush=True)

if __name__ == '__main__':
    main()
