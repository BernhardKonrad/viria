"""Morgenroutine: einen Trainingslauf holen, gegen alle wichtigen Gegner messen, Urteil und Register.

    python -E training/auswerten.py <lauf> [--holen] [--spiele 300] [--modell <pfad.json>] [--gegner a.json,b.json]

Gemessen wird ergebnisse/<lauf>/bestes.json (oder --modell) in seiner Variante (aus den Metadaten) gegen
  - das aktuelle App-Netz der Variante (public/models/<variante>.json)  -> Erfolgskriterium
  - alle Ausbeuter aus modelle_archiv/ausbeuter*.json (nur Original)      -> Ausnutzbarkeit
  - den Regel-Bot nur mit --mit-regel (zu schwach als Massstab)            -> Grundniveau
jeweils zu zweit, zu dritt und zu viert (Sitz ausgelost).

Urteil je Zeile: "besser" = 95-%-Intervall ganz ueber dem Zufallsanteil 1/n, "schlechter" = ganz darunter,
sonst "gleich auf". Uebernahme-Empfehlung: gegen das App-Netz zu zweit UND zu dritt "besser", nirgends "schlechter".

Ergebnisse: Tabelle auf dem Bildschirm, ergebnisse/<lauf>/auswertung.txt und je Messung eine Zeile in
modelle_archiv/register.csv (Quelle fuer Ausarbeitung und spaetere Elo-Liste). Uebernimmt nichts in die App.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime

from bewerte_modell import miss
from nn import MLP

HIER = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(HIER)
ARCHIV = os.path.join(HIER, 'modelle_archiv')
REGISTER = os.path.join(ARCHIV, 'register.csv')
FELDER = ['datum', 'lauf', 'modell', 'partien', 'variante', 'stufe', 'gegner', 'spieler', 'spiele', 'quote', 'pm',
          'runden', 'urteil']


def fingerabdruck(pfad):
    with open(pfad, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()[:12]


def rel(pfad):
    return os.path.relpath(pfad, WURZEL).replace('\\', '/')


def urteil(q, pm, n):
    if q - pm > 1 / n:
        return 'besser'
    if q + pm < 1 / n:
        return 'schlechter'
    return 'gleich auf'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('lauf')
    p.add_argument('--holen', action='store_true', help='vorher von Kaggle holen (kaggle_lauf.py holen)')
    p.add_argument('--modell', help='statt ergebnisse/<lauf>/bestes.json')
    p.add_argument('--gegner', help='zusaetzliche Gegner (Kommaliste von .json)')
    p.add_argument('--mit-regel', action='store_true', help='auch gegen den Regel-Bot messen')
    p.add_argument('--spiele', type=int, default=300)
    p.add_argument('--spieler', default='2,3,4')
    p.add_argument('--prozesse', type=int, default=4)
    a = p.parse_args()

    if a.holen:
        subprocess.run([sys.executable, '-E', os.path.join(HIER, 'kaggle', 'kaggle_lauf.py'), 'holen', '--name', a.lauf],
                       check=True)
    modell = a.modell or os.path.join(HIER, 'ergebnisse', a.lauf, 'bestes.json')
    if not os.path.exists(modell):
        sys.exit(f'{modell} fehlt (noch nicht geholt? --holen)')
    with open(modell, encoding='utf-8') as f:
        meta = json.load(f).get('meta', {})
    variante = meta.get('variante', 'original')
    netz = MLP.aus_json(modell)
    stufe = 1 if netz.groessen[-1] == 42 else 2

    gegner = []                                   # (bezeichnung, pfad|'regel', ist_app)
    app = os.path.join(WURZEL, 'public', 'models', f'{variante}.json')
    if os.path.exists(app):
        gegner.append((f'App ({variante}.json)', app, True))
    if variante == 'original':
        gegner += [(os.path.basename(g)[:-5], g, False) for g in sorted(glob.glob(os.path.join(ARCHIV, 'ausbeuter*.json')))]
    if a.gegner:
        gegner += [(os.path.basename(g)[:-5], g, False) for g in a.gegner.split(',')]
    if a.mit_regel:
        gegner.append(('Regel-Bot', 'regel', False))
    eigen = fingerabdruck(modell)
    ist_app_netz = os.path.exists(app) and fingerabdruck(app) == eigen
    gegner = [g for g in gegner if g[1] == 'regel' or fingerabdruck(g[1]) != eigen]   # nicht gegen sich selbst

    spielerzahlen = [int(x) for x in a.spieler.split(',')]
    kopf = (f'Auswertung {a.lauf}: {rel(modell)}  (Stufe {stufe}, {variante}, {meta.get("spiele", "?")} Partien, '
            f'{meta.get("erstellt", "?")})\n{a.spiele} Partien je Zeile, Sitz ausgelost, +/- = 95-%-Intervall\n')
    print(kopf, flush=True)
    zeilen, app_urteile = [kopf], {}
    neu = not os.path.exists(REGISTER)
    os.makedirs(ARCHIV, exist_ok=True)
    with open(REGISTER, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, FELDER)
        if neu:
            w.writeheader()
        for name, pfad, ist_app in gegner:
            for n in spielerzahlen:
                q, pm, runden = miss(netz, n, a.spiele, pfad, variante, a.prozesse,
                                     abbruch_datei=os.path.join(os.path.dirname(modell), 'abbrueche.jsonl'))
                u = urteil(q, pm, n)
                if ist_app:
                    app_urteile[n] = u
                z = (f'  gegen {name:<24} {n} Spieler: {100 * q:5.1f} % +/-{100 * pm:2.0f}  '
                     f'(Zufall {100 / n:2.0f} %)  {u:<10}  {runden:4.1f} Runden')
                print(z, flush=True)
                zeilen.append(z)
                w.writerow(dict(datum=datetime.now().strftime('%Y-%m-%d %H:%M'), lauf=a.lauf, modell=rel(modell),
                                partien=meta.get('spiele', ''), variante=variante, stufe=stufe,
                                gegner=pfad if pfad == 'regel' else rel(pfad), spieler=n, spiele=a.spiele,
                                quote=round(q, 4), pm=round(pm, 4), runden=round(runden, 1), urteil=u))
                f.flush()

    if app_urteile:
        if app_urteile.get(2) == 'besser' and app_urteile.get(3) == 'besser' and 'schlechter' not in app_urteile.values():
            fazit = 'EMPFEHLUNG: uebernehmen (gegen das App-Netz zu zweit und zu dritt deutlich besser).'
        elif 'schlechter' in app_urteile.values():
            fazit = 'NICHT uebernehmen: gegen das App-Netz bei mindestens einer Spielerzahl schlechter.'
        else:
            fazit = 'Kein klarer Fortschritt gegen das App-Netz (im Rauschen) -> nicht uebernehmen oder mit mehr Partien nachmessen.'
    elif ist_app_netz:
        fazit = 'Dieses Modell IST das aktuelle App-Netz.'
    else:
        fazit = 'Kein App-Netz fuer diese Variante vorhanden.'
    print('\n' + fazit)
    zeilen.append('\n' + fazit)
    ziel = os.path.join(os.path.dirname(modell), 'auswertung.txt')
    with open(ziel, 'w', encoding='utf-8') as f:
        f.write('\n'.join(zeilen) + '\n')
    print(f'gespeichert: {rel(ziel)}, Register: {rel(REGISTER)}')
    print(f'uebernehmen: python -E training/modell_uebernehmen.py {rel(modell)} {variante}')


if __name__ == '__main__':
    main()
