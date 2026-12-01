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
        env = MehrereProzesse(a.prozesse, max(1, min(32, a.spiele // a.prozesse)), spieler=n, seed=777 + n,
                              lerner='zufall1', stufe=stufe, gegner=a.gegner, variante=a.variante,
                              pool=[(a.gegner, 1)])   # Sitz ausgelost: der erste Platz hat einen Vorteil
        anfragen, _ = env.reset()
        siege, runden = 0, []
        while len(runden) < a.spiele:
            X = np.stack([q['obs'] for q in anfragen])
            M = np.stack([q['mask'] for q in anfragen])
            anfragen, beendet = env.step(maskiere(netz.forward(X), M).argmax(axis=1))
            for e in beendet:
                if len(runden) < a.spiele:
                    siege += e['winner'] in e['lerner']
                    runden.append(e['rounds'])
        env.close()
        q = siege / a.spiele
        pm = 1.96 * math.sqrt(q * (1 - q) / a.spiele)
        print(f'  {n} Spieler: {100 * q:5.1f} % ± {100 * pm:.0f}  (Zufall {100 / n:.0f} %), im Mittel {np.mean(runden):.1f} Runden',
              flush=True)


if __name__ == '__main__':
    main()
