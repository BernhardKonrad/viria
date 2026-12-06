"""Direktvergleiche als Cloud-Lauf (GitHub Actions / Kaggle / Modal), statt auf dem Laptop.

Wird wie ein Trainingslauf gestartet (--skript duell_lauf.py), Modelle kommen ueber --zusatz ins Paket (modelle/<name>.json):

    python -E training/gha/gha_lauf.py starten --name duell1 --skript duell_lauf.py --zusatz a.json b.json \
        --paar "a gegen b=modelle/a.json,modelle/b.json" --spiele 800

    # wie auswerten.py: ein Modell gegen eine Liste (App-Netz, alle Ausbeuter), je 300 Partien
    ... --gegen modelle/a.json --liste modelle/app.json modelle/ausbeuter1.json ... --spiele 300

Ergebnis: ergebnisse/<name>/duelle.csv (eine Zeile je Paarung und Spielerzahl) und log.txt.
Urteil je Zeile wie auswerten.py: "besser"/"schlechter" = 95-%-Intervall ganz ueber/unter 1/n, sonst "gleich auf".
"""
import argparse
import csv
import math
import os
import sys
import time
from datetime import datetime

from bewerte_modell import miss
from nn import MLP

HIER = os.path.dirname(os.path.abspath(__file__))


def name_von(pfad):
    return os.path.basename(pfad)[:-5] if pfad.endswith('.json') else pfad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--paar', action='append', default=[], help='"Titel=modell.json,gegner.json" (mehrfach)')
    p.add_argument('--gegen', help='ein Modell gegen jeden Eintrag aus --liste')
    p.add_argument('--liste', nargs='*', default=[])
    p.add_argument('--spiele', type=int, default=800, help='Partien je Paarung und Spielerzahl')
    p.add_argument('--spieler', default='2,3,4')
    p.add_argument('--variante', default='original')
    p.add_argument('--prozesse', type=int, default=4)
    p.add_argument('--seed', type=int, default=777)
    a, _ = p.parse_known_args()          # --stunden, --stufe, --ohne-app-export ... vom Startskript: ohne Wirkung

    paare = []
    for x in a.paar:
        titel, modelle = x.split('=', 1)
        m, g = modelle.split(',')
        paare.append((titel.strip(), m.strip(), g.strip()))
    if a.gegen:
        paare += [(f'{name_von(a.gegen)} gegen {name_von(g)}', a.gegen, g) for g in a.liste]
    if not paare:
        sys.exit('keine Paarungen (--paar oder --gegen/--liste)')

    ordner = os.path.join(HIER, 'ergebnisse', a.name)
    os.makedirs(ordner, exist_ok=True)
    logdatei = open(os.path.join(ordner, 'log.txt'), 'a', encoding='utf-8')

    def log(t):
        z = f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {t}'
        print(z, flush=True)
        logdatei.write(z + '\n')
        logdatei.flush()

    spielerzahlen = [int(x) for x in a.spieler.split(',')]
    log(f'{len(paare)} Paarungen x {spielerzahlen} Spieler x {a.spiele} Partien, {a.prozesse} Prozesse')
    neu = not os.path.exists(os.path.join(ordner, 'duelle.csv'))
    with open(os.path.join(ordner, 'duelle.csv'), 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if neu:
            w.writerow(['titel', 'spieler', 'quote', 'pm', 'z', 'runden', 'urteil', 'spiele', 'modell', 'gegner'])
        for titel, m, g in paare:
            netz = MLP.aus_json(m)
            zs = []
            for n in spielerzahlen:
                t0 = time.time()
                q, pm, runden = miss(netz, n, a.spiele, g, a.variante, a.prozesse, seed=a.seed)
                se = math.sqrt((1 / n) * (1 - 1 / n) / a.spiele)
                z = (q - 1 / n) / se
                zs.append(z)
                urteil = 'besser' if q - pm > 1 / n else 'schlechter' if q + pm < 1 / n else 'gleich auf'
                w.writerow([titel, n, round(q, 4), round(pm, 4), round(z, 2), round(runden, 1), urteil, a.spiele,
                            name_von(m), name_von(g)])
                f.flush()
                log(f'{titel}: {n} Sp {100 * q:5.1f} % +/-{100 * pm:.0f} (Zufall {100 / n:.0f} %) z={z:+.1f} '
                    f'{urteil}, {runden:.1f} Runden, {time.time() - t0:.0f} s')
            log(f'{titel}: kombiniert z={sum(zs) / math.sqrt(len(zs)):+.2f}')
    log('Fertig.')


if __name__ == '__main__':
    main()
