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
    """Siegquote des Netzes (ein ausgeloster Sitz, gierig) gegen n-1 Gegner. -> (quote, 95%-Halbbreite, mittlere Runden)"""
    stufe = 1 if netz.groessen[-1] == 42 else 2
    env = MehrereProzesse(prozesse, max(1, min(32, spiele // prozesse)), spieler=n, seed=seed + n,
                          lerner='zufall1', stufe=stufe, gegner=gegner, variante=variante,
                          pool=[(gegner, 1)], abbruch_datei=abbruch_datei)   # Sitz ausgelost: der erste Platz hat einen Vorteil
    anfragen, _ = env.reset()
    siege, runden = 0, []
    while len(runden) < spiele:
        X = np.stack([q['obs'] for q in anfragen])
        M = np.stack([q['mask'] for q in anfragen])
        anfragen, beendet = env.step(maskiere(netz.forward(X), M).argmax(axis=1))
        for e in beendet:
            if len(runden) < spiele:
                siege += e['winner'] in e['lerner']
                runden.append(e['rounds'])
    env.close()
    q = siege / spiele
    return q, 1.96 * math.sqrt(q * (1 - q) / spiele), float(np.mean(runden))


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
