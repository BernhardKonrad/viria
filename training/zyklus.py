"""Liga-Zyklus fuer lange Laeufe: Ausbeuter und Hauptnetz im Wechsel, mit Fortschrittspruefung.

    python -E training/zyklus.py --name zyklus1 --start-modell public/models/original.json --stunden 11
           [--ausbeuter training/modelle_archiv/ausbeuter1.json ...] [--haupt-minuten 180] [--ausbeuter-minuten 60]

Ein Zyklus (Phasen sind normale train_nacht.py-Laeufe in Unterordnern von ergebnisse/<name>/):
  A  Ausbeuter: eine Kopie des Champions lernt NUR gegen den Champion (zu zweit).
     Seine Siegquote gegen den Champion = Ausnutzbarkeit (50 % = nicht ausnutzbar). Er kommt in die Liga.
  B  Hauptphase: der Champion trainiert gegen die Liga (Champion, eigene Generationen, fruehere Champions,
     feste Gegner aus --liga-gegner, alle Ausbeuter – der neueste am staerksten). Ohne Regel-Bot (zu schwach).
     Doppelte Eintraege in --spieler gewichten das Training (2,3,4,4 = jede zweite Partie zu viert).
  C  Pruefung mit frischen Partien: Kandidat gegen Champion fuer jede Spielerzahl (--spieler); dazu Kandidat gegen
     jeden --liga-gegner, verglichen mit dem, was der Champion gegen ihn erreicht.
     Uebernommen wird nur, wenn er insgesamt signifikant besser ist (kombiniertes z > --z-schwelle, einseitig)
     UND in keiner Einzelpruefung deutlich schlechter (z < -einzel-schwelle), siehe pruefung().
     Seit 04.12.2026 ist die Einzelschwelle 2.33 statt 1.64: bei 9 Einzeltests scheiterte sonst auch ein gleich
     guter Kandidat in rund 37 % der Faelle (mit 2.33: rund 9 %).
     Sonst: zurueck zum Champion, Lernrate halbieren. Nach --geduld Fehlschlaegen in Folge endet der Lauf
     regulaer (spart Rechenzeit; Kaggle speichert dann trotzdem alles).

Ausgaben in ergebnisse/<name>/: bestes.json (= aktueller Champion), champions/champ_NN.json (alle Champions,
z.B. als Spielstaerken fuer die App), zyklus.csv (eine Zeile je Zyklus), log.txt, Unterordner aNN/ und hNN/.
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta

from bewerte_modell import miss
from nn import MLP
from train_nacht import Protokoll, wach_bleiben

HIER = os.path.dirname(os.path.abspath(__file__))


def pruefung(quoten, spiele, schwelle, vergleiche=None, einzel_schwelle=None):
    """quoten: {spielerzahl: Siegquote gegen den Champion}.
    vergleiche: {schluessel: (Quote des Kandidaten, Quote des Champions)} gegen denselben dritten Gegner.
    -> (angenommen, kombiniertes z, {spielerzahl oder schluessel: z})"""
    z = {n: (q - 1 / n) / math.sqrt((1 / n) * (1 - 1 / n) / spiele) for n, q in quoten.items()}
    for k, (neu, alt) in (vergleiche or {}).items():
        mitte = (neu + alt) / 2
        z[k] = (neu - alt) / math.sqrt(max(mitte * (1 - mitte), 1e-9) * 2 / spiele)
    gesamt = sum(z.values()) / math.sqrt(len(z))
    einzel = schwelle if einzel_schwelle is None else einzel_schwelle
    return gesamt > schwelle and min(z.values()) > -einzel, gesamt, z


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--start-modell', required=True, help='erster Champion')
    p.add_argument('--vergleichs-modell', help='(wird ignoriert: Messlatte ist immer der aktuelle Champion)')
    p.add_argument('--ausbeuter', nargs='*', default=[], help='bereits vorhandene Ausbeuter fuer die Liga')
    p.add_argument('--liga-gegner', nargs='*', default=[], help='feste Gegner fuer Liga und Pruefung, z.B. das App-Netz')
    p.add_argument('--breite', help='versteckte Schichten des Start-Champions vorher verbreitern, z.B. 512,512 '
                                    '(verhaelt sich anfangs exakt wie vorher, siehe MLP.verbreitert)')
    p.add_argument('--stunden', type=float, default=11.0)
    p.add_argument('--haupt-minuten', type=float, default=180,
                   help='jede Phase verliert anfangs an Staerke (leerer Puffer) und braucht ~1 h, bis sie wieder steigt')
    p.add_argument('--ausbeuter-minuten', type=float, default=60)
    p.add_argument('--lr', type=float, default=1e-4, help='Lernrate der Hauptphase (wird bei Fehlschlag halbiert)')
    p.add_argument('--lr-min', type=float, default=1.5e-5)
    p.add_argument('--lr-ausbeuter', type=float, default=3e-5)
    p.add_argument('--haupt-bewertungen', type=int, default=5,
                   help='so oft wird in einer Hauptphase gemessen; der beste Stand wird Kandidat')
    p.add_argument('--phasen-spiele', type=int, default=300, help='Partien je Spielerzahl bei diesen Messungen')
    p.add_argument('--pruef-spiele', type=int, default=400, help='Partien je Pruefung (Kandidat gegen Champion)')
    p.add_argument('--z-schwelle', type=float, default=1.64, help='kombiniertes z: 1.64 = einseitig 95 %%')
    p.add_argument('--einzel-schwelle', type=float, default=2.33,
                   help='keine Einzelpruefung darf unter -diesem Wert liegen (2.33 = einseitig 99 %%)')
    p.add_argument('--geduld', type=int, default=2, help='so viele Fehlschlaege in Folge beenden den Lauf')
    p.add_argument('--spieler', default='2,3,4', help='Doppelte gewichten das Training, z.B. 2,3,4,4')
    p.add_argument('--stufe', type=int, default=2)
    p.add_argument('--variante', default='original')
    p.add_argument('--prozesse', type=int, default=4)
    p.add_argument('--envs', type=int, default=32)
    p.add_argument('--reserve-minuten', type=float, default=30)
    # Partien-Budgets (A/B-Tests, z.B. Architektur): Kaggle-Rechner sind unterschiedlich schnell (04.12.2026).
    # Mit Budget endet jede Phase nach festen Partien statt nach Minuten; --stunden ist nur noch die Obergrenze.
    p.add_argument('--ausbeuter-spiele', type=int, default=0, help='Ausbeuter-Phase nach so vielen Partien beenden (0 = nach Minuten)')
    p.add_argument('--haupt-spiele', type=int, default=0, help='Hauptphase nach so vielen Partien beenden (0 = nach Minuten)')
    p.add_argument('--zyklen', type=int, default=0, help='hoechstens so viele Zyklen (0 = bis die Zeit um ist)')
    p.add_argument('--n-schritte', type=int, default=1, help='n-step-Ziel in allen Phasen (siehe train_nacht.py)')
    p.add_argument('--backend', choices=['numpy', 'torch'], default='numpy', help='Lernen in den Phasen (torch = GPU)')
    p.add_argument('--puffer', type=int, default=0, help='Replay-Puffer je Phase (0 = Standard von train_nacht.py, 500.000)')
    p.add_argument('--seed', type=int, help='Seed fuer alle Phasen (Zyklus z bekommt seed + z)')
    p.add_argument('--ohne-app-export', action='store_true', help='(ohne Wirkung, fuer kaggle_start.py)')
    a = p.parse_args()

    ordner = os.path.join(HIER, 'ergebnisse', a.name)
    champ_ordner = os.path.join(ordner, 'champions')
    os.makedirs(champ_ordner, exist_ok=True)
    log = Protokoll(os.path.join(ordner, 'log.txt'))
    ende = datetime.now() + timedelta(hours=a.stunden)
    reserve = timedelta(minutes=a.reserve_minuten)   # Pruefung + Puffer am Ende
    min_haupt = min(90, a.haupt_minuten)      # kuerzer lohnt nicht (siehe --haupt-minuten)

    spielerzahlen = sorted({int(x) for x in a.spieler.split(',')})
    liga_gegner = [os.path.abspath(x) for x in a.liga_gegner]
    champion = os.path.join(champ_ordner, 'champ_00.json')
    shutil.copyfile(a.start_modell, champion)
    if a.breite:
        breiten = tuple(int(x) for x in a.breite.split(','))
        netz = MLP.aus_json(champion)
        if tuple(netz.groessen[1:-1]) != breiten:
            with open(champion, encoding='utf-8') as f:
                meta = json.load(f).get('meta', {})
            meta['verbreitert_von'] = list(netz.groessen)
            netz.verbreitert(breiten, seed=1).exportiere_json(champion, meta=meta)
    ausbeuter = [os.path.abspath(x) for x in a.ausbeuter]
    for x in ausbeuter + liga_gegner:
        if not os.path.exists(x):
            sys.exit(f'Modell nicht gefunden: {x}')
    lr, fehlschlaege, n_champ = a.lr, 0, 0
    csv_pfad = os.path.join(ordner, 'zyklus.csv')
    log(f'Zyklus-Lauf {a.name}: Start {a.start_modell} (Netz {MLP.aus_json(champion).groessen}), {len(ausbeuter)} Ausbeuter, '
        f'Ende spaetestens {ende:%H:%M}')

    def partien(unter):
        """Partien, die eine Phase gespielt hat (letzte Zeile ihrer verlauf.csv)."""
        try:
            with open(os.path.join(ordner, unter, 'verlauf.csv'), encoding='utf-8') as f:
                zeilen = [z.split() for z in f if z.strip()]
            return int(zeilen[-1][zeilen[0].index('spiele')])
        except (OSError, ValueError, IndexError):
            return 0

    def phase(unter, minuten, extra):
        """Ein train_nacht.py-Lauf als Unterordner; liefert den Pfad zu bestes.json oder None."""
        name = f'{a.name}/{unter}'
        befehl = [sys.executable, '-u', os.path.join(HIER, 'train_nacht.py'), '--name', name,
                  '--stunden', f'{minuten / 60:.3f}', '--stufe', str(a.stufe), '--variante', a.variante,
                  '--prozesse', str(a.prozesse), '--envs', str(a.envs), '--neu',
                  '--lerner', 'zufall1', '--eps-start', '0.05', '--eps-spiele', '1', '--ohne-regel-bewertung', '--n-schritte', str(a.n_schritte),
                  '--backend', a.backend, *extra]
        if a.puffer:
            befehl += ['--puffer', str(a.puffer)]
        if a.seed is not None:
            befehl += ['--seed', str(a.seed + int(unter[1:]))]
        log(f'Phase {unter}: {minuten:.0f} min  ' + ' '.join(extra))
        r = subprocess.run(befehl, cwd=HIER)
        ziel = os.path.join(ordner, unter, 'bestes.json')
        if r.returncode != 0:
            log(f'Phase {unter}: Fehler (Rueckgabe {r.returncode})')
        return ziel if os.path.exists(ziel) else None

    def messe(netz_pfad, gegner, n, seed):
        q, pm, _ = miss(MLP.aus_json(netz_pfad), n, a.pruef_spiele, gegner, a.variante, a.prozesse, seed=seed,
                        abbruch_datei=os.path.join(ordner, 'abbrueche.jsonl'))
        return q, pm

    def champion_veroeffentlichen():
        with open(champion, encoding='utf-8') as f:
            d = json.load(f)
        d.setdefault('meta', {}).update(variante=a.variante, stufe=a.stufe, lauf=a.name, champion=n_champ,
                                         algorithmus='Double-DQN, Liga-Zyklus mit Ausbeutern',
                                         erstellt=f'{datetime.now():%Y-%m-%d %H:%M}')
        with open(os.path.join(ordner, 'bestes.json'), 'w', encoding='utf-8') as f:
            json.dump(d, f)

    champ_quoten = {}             # (Champion, Gegner, Spielerzahl) -> Quote (Vergleichswert der Pruefung, einmal gemessen)

    def champion_gegen(gegner, n):
        k = (champion, gegner, n)
        if k not in champ_quoten:
            champ_quoten[k] = messe(champion, gegner, n, seed=6000)[0]
        return champ_quoten[k]

    champion_veroeffentlichen()
    wach_bleiben(True)
    if a.ausbeuter_spiele or a.haupt_spiele:
        log(f'Partien-Budgets: Ausbeuter {a.ausbeuter_spiele or "nach Minuten"}, Hauptphase {a.haupt_spiele or "nach Minuten"}'
            + (f', hoechstens {a.zyklen} Zyklen' if a.zyklen else ''))
    z = 0
    try:
        while True:
            z += 1
            if a.zyklen and z > a.zyklen:
                log(f'{a.zyklen} Zyklen fertig')
                break
            rest = ende - datetime.now() - reserve
            # mit Budget: die Minuten-Optionen dienen nur als Schaetzung, ob noch ein Zyklus passt
            if rest < timedelta(minutes=a.ausbeuter_minuten + min_haupt):
                log('Zu wenig Zeit fuer einen weiteren Zyklus')
                break
            zeile = dict(zyklus=z, start=f'{datetime.now():%H:%M}', champion=n_champ, lr=lr)

            # ---- A: Ausbeuter gegen den Champion
            if a.ausbeuter_spiele:
                a_minuten = rest.total_seconds() / 60 - min_haupt          # Obergrenze; endet nach den Partien
                a_takt = ['--max-spiele', str(a.ausbeuter_spiele),
                          '--bewerte-alle-spiele', str(max(1, a.ausbeuter_spiele // 3))]
            else:
                a_minuten, a_takt = a.ausbeuter_minuten, ['--bewerte-minuten', str(max(1, a.ausbeuter_minuten / 3))]
            a_pfad = phase(f'a{z:02d}', a_minuten,
                           ['--start-modell', champion, '--vergleichs-modell', champion, '--spieler', '2',
                            '--liga', 'regel:0,stufe1:1,generationen:0', '--lr', str(a.lr_ausbeuter), *a_takt,
                            '--bewertungs-spiele', str(a.phasen_spiele),
                            '--generation-minuten', '9999'])
            zeile['spiele_a'] = partien(f'a{z:02d}')
            if a.ausbeuter_spiele and zeile['spiele_a'] < a.ausbeuter_spiele:
                log(f'Zyklus {z}: Ausbeuter-Phase vor dem Budget beendet ({zeile["spiele_a"]} von {a.ausbeuter_spiele} Partien)')
            if a_pfad:
                q, pm = messe(a_pfad, champion, 2, seed=9000 + 10 * z)
                zeile.update(ausnutzbarkeit=round(q, 3), ausnutzbarkeit_pm=round(pm, 3))
                log(f'Zyklus {z}: Ausbeuter a{z:02d} gegen Champion {n_champ}: {100 * q:.1f} % +/-{100 * pm:.0f} '
                    f'(50 % = nicht ausnutzbar)')
                kopie = os.path.join(ordner, f'ausbeuter_{z:02d}.json')
                shutil.copyfile(a_pfad, kopie)
                if q - pm > 0.5:
                    ausbeuter.append(kopie)
                else:
                    log(f'Zyklus {z}: Ausbeuter nicht signifikant erfolgreich -> nicht in die Liga')

            # ---- B: Hauptphase gegen die Liga
            rest = ende - datetime.now() - reserve
            minuten = rest.total_seconds() / 60 if a.haupt_spiele else min(a.haupt_minuten, rest.total_seconds() / 60)
            if minuten < min_haupt:
                log('Zu wenig Zeit fuer eine Hauptphase')
                break
            liga = {'regel': 0.0, 'stufe1': 0.2, 'generationen': 0.2}
            for x in liga_gegner:
                liga[x] = 0.2 / len(liga_gegner)
            frueher = [os.path.join(champ_ordner, f'champ_{i:02d}.json') for i in range(max(0, n_champ - 3), n_champ)]
            for x in frueher:
                liga[x] = 0.1 / len(frueher)
            if ausbeuter:
                anteil = 0.3 if frueher else 0.4
                if len(ausbeuter) == 1:
                    liga[ausbeuter[0]] = anteil
                else:
                    liga[ausbeuter[-1]] = anteil / 2
                    for x in ausbeuter[:-1][-4:]:
                        liga[x] = anteil / 2 / len(ausbeuter[:-1][-4:])
            else:
                liga['generationen'] += 0.3 if frueher else 0.4
            liga_text = ','.join(f'{k}:{v:.4f}' for k, v in liga.items())
            if a.haupt_spiele:
                h_takt = ['--max-spiele', str(a.haupt_spiele),
                          '--generation-spiele', str(max(1, a.haupt_spiele // 4)),
                          '--bewerte-alle-spiele', str(max(1, a.haupt_spiele // a.haupt_bewertungen))]
            else:
                h_takt = ['--generation-minuten', str(max(1, minuten / 4)),
                          '--bewerte-minuten', str(max(1, minuten / a.haupt_bewertungen))]
            h_pfad = phase(f'h{z:02d}', minuten,
                           ['--start-modell', champion, '--vergleichs-modell', champion, '--spieler', a.spieler,
                            '--modell-spieler', ','.join(map(str, spielerzahlen)),
                            '--liga', liga_text, '--lr', str(lr), *h_takt,
                            '--bewertungs-spiele', str(a.phasen_spiele)])
            zeile['spiele_h'] = partien(f'h{z:02d}')
            if a.haupt_spiele and zeile['spiele_h'] < a.haupt_spiele:
                # unvollstaendige Hauptphase waere mit anderen Laeufen nicht vergleichbar -> nicht pruefen
                log(f'Zyklus {z}: Hauptphase vor dem Budget beendet ({zeile["spiele_h"]} von {a.haupt_spiele} Partien) '
                    f'-> keine Pruefung, Lauf endet')
                zeile['entscheidung'] = 'unvollstaendig'
                h_pfad = None

            # ---- C: Pruefung mit frischen Partien
            if not h_pfad:
                fehlschlaege += 1
                zeile.setdefault('entscheidung', 'Fehler')
            else:
                ergebnisse = {}
                for n in spielerzahlen:
                    q, pm = messe(h_pfad, champion, n, seed=7000 + 10 * z)
                    ergebnisse[n] = q
                    zeile[f'vs_champion_{n}sp'] = round(q, 3)
                vergleiche = {}
                for g in liga_gegner:
                    for n in spielerzahlen:
                        q, _ = messe(h_pfad, g, n, seed=7500 + 10 * z)
                        alt = champion_gegen(g, n)
                        kurz = f'{os.path.basename(g)[:-5]}_{n}sp'
                        vergleiche[kurz] = (q, alt)
                        zeile[f'kandidat_vs_{kurz}'], zeile[f'champion_vs_{kurz}'] = round(q, 3), round(alt, 3)
                angenommen, zwert, zs = pruefung(ergebnisse, a.pruef_spiele, a.z_schwelle, vergleiche, a.einzel_schwelle)
                zeile['z'] = round(zwert, 2)
                if ausbeuter:
                    q, _ = messe(ausbeuter[-1], h_pfad, 2, seed=8000 + 10 * z)
                    zeile['neuester_ausbeuter_vs_kandidat'] = round(q, 3)
                if angenommen:
                    n_champ += 1
                    champion = os.path.join(champ_ordner, f'champ_{n_champ:02d}.json')
                    shutil.copyfile(h_pfad, champion)
                    champion_veroeffentlichen()
                    fehlschlaege = 0
                    zeile['entscheidung'] = f'neuer Champion {n_champ}'
                else:
                    fehlschlaege += 1
                    lr = max(a.lr_min, lr / 2)
                    zeile['entscheidung'] = 'verworfen'
                log(f'Zyklus {z}: Pruefung Kandidat h{z:02d} gegen Champion: '
                    + ', '.join(f'{n} Sp {100 * q:.1f} % (z={zs[n]:.1f})' for n, q in ergebnisse.items())
                    + ''.join(f', {k} {100 * neu:.1f} statt {100 * alt:.1f} % (z={zs[k]:.1f})'
                              for k, (neu, alt) in vergleiche.items())
                    + f', gesamt z={zwert:.2f} -> {zeile["entscheidung"]}')

            neu = not os.path.exists(csv_pfad)
            felder = ['zyklus', 'start', 'champion', 'lr', 'spiele_a', 'spiele_h', 'ausnutzbarkeit', 'ausnutzbarkeit_pm', *[f'vs_champion_{n}sp' for n in spielerzahlen],
                      *[f'{w}_vs_{os.path.basename(g)[:-5]}_{n}sp' for g in liga_gegner for n in spielerzahlen
                        for w in ('kandidat', 'champion')], 'z', 'neuester_ausbeuter_vs_kandidat', 'entscheidung']
            with open(csv_pfad, 'a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, felder, delimiter=' ', restval='')
                if neu:
                    w.writeheader()
                w.writerow({k: str(v).replace(' ', '_') for k, v in zeile.items()})
            if zeile.get('entscheidung') == 'unvollstaendig':
                break
            if fehlschlaege >= a.geduld:
                log(f'Kein Fortschritt in {fehlschlaege} Zyklen in Folge -> Lauf endet vorzeitig')
                break
    finally:
        wach_bleiben(False)
    log(f'Fertig. Champion {n_champ} (Start = 0) in {os.path.join(ordner, "bestes.json")}; '
        f'alle Champions in {champ_ordner}')


if __name__ == '__main__':
    main()
