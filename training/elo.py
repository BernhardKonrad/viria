"""Elo-Rangliste aller gemessenen Viria-Netze (L2, 09.12.2026).

    python training/elo.py            -> training/ergebnisse/elo.csv und elo.md (nur lokal, Ergebnisse sind nicht in git)

Quellen: modelle_archiv/register.csv (Messungen von auswerten/zyklus), ergebnisse/duelle_05-12.csv,
ergebnisse/*/duelle.csv (Cloud-Duelle) und ergebnisse/*/pruefung.txt (Endpruefungen der PPO-Laeufe).

Jede Messung: Modell auf einem Platz gegen n-1 Kopien des Gegners, Siegquote q aus `spiele` Partien.
Modell: P(Sieg) = s_m / (s_m + (n-1) s_g) mit s = 10^(Elo/400) (Bradley-Terry fuer n Spieler; bei Gleichstand 1/n).
Getrennte Wertungen je Spielerzahl (2/3/4) und eine gemeinsame. Anker: Regel-Bot (Easy) = 1000.

Gleiche Netze unter verschiedenen Namen (Archiv-Kopie, App-Datei, Laufordner) werden ueber den Dateiinhalt
zusammengefuehrt. Die App-Datei public/models/original.json zu einem Datum ist der Stand, der damals in der App war
(Archiv-Schnappschuesse original-<Zeitpunkt>.json entstehen beim Ersetzen).
"""
import ast
import csv
import glob
import hashlib
import math
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
VIRIA = os.path.dirname(HIER)
ARCHIV = os.path.join(HIER, 'modelle_archiv')
ERG = os.path.join(HIER, 'ergebnisse')
SKALA = 400 / math.log(10)


def _hash(pfad):
    with open(pfad, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


class Namen:
    """Datei -> kanonischer Name (gleicher Inhalt = gleicher Name)."""

    def __init__(self):
        self.nach_hash = {}
        # Vorrang: sprechende Archivnamen, dann Laufordner, App-Schnappschuesse zuletzt
        kandidaten = []
        for p in sorted(glob.glob(os.path.join(ARCHIV, '*.json'))):
            n = os.path.basename(p)[:-5]
            app = re.match(r'original(-medium)?-\d{8}-\d{6}$', n) is not None
            kandidaten.append((2 if app else 0, re.sub(r'-bestes$', '', n), p))
        for p in sorted(glob.glob(os.path.join(ERG, '*', 'bestes.json'))):
            kandidaten.append((1, os.path.basename(os.path.dirname(p)), p))
        for p in sorted(glob.glob(os.path.join(ERG, '*', 'champions', 'champ_*.json'))):
            lauf = os.path.basename(os.path.dirname(os.path.dirname(p)))
            kandidaten.append((1, f'{lauf}-{os.path.basename(p)[:-5].replace("_", "")}', p))
        for p in glob.glob(os.path.join(VIRIA, 'public', 'models', '*.json')):
            if not p.endswith('index.json'):
                kandidaten.append((3, 'app-' + os.path.basename(p)[:-5], p))
        for rang, name, p in sorted(kandidaten):
            self.nach_hash.setdefault(_hash(p), name)
        # App-Schnappschuesse: (Zeitpunkt des Ersetzens, Datei) je App-Datei
        self.schnapp = defaultdict(list)
        for p in glob.glob(os.path.join(ARCHIV, 'original*-2026*.json')):
            m = re.match(r'(original(?:-medium)?)-(\d{8}-\d{6})\.json$', os.path.basename(p))
            if m:
                self.schnapp[m.group(1)].append((datetime.strptime(m.group(2), '%Y%m%d-%H%M%S'), p))
        for v in self.schnapp.values():
            v.sort()

    def datei(self, pfad):
        if pfad and os.path.exists(pfad):
            return self.nach_hash.get(_hash(pfad))
        return None

    def von(self, ref, datum=None, lauf=None):
        """ref: Pfad (relativ zu Viria), Kurzname aus Cloud-Duellen oder 'regel'."""
        ref = ref.strip()
        if ref in ('regel', 'Regel'):
            return 'regel'
        b = os.path.basename(ref)
        m = re.match(r'(original(?:-medium)?)\.json$', b)
        if m and 'public/models' in ref.replace('\\', '/'):
            if datum is None:
                return None
            for t, p in self.schnapp.get(m.group(1), []):
                if t > datum:
                    return self.datei(p)
            return self.datei(os.path.join(VIRIA, 'public', 'models', b))
        for p in (os.path.join(VIRIA, ref), os.path.join(HIER, ref), os.path.join(ARCHIV, b),
                  os.path.join(ARCHIV, b if b.endswith('.json') else b + '.json'),
                  os.path.join(ARCHIV, re.sub(r'(\.json)?$', '-bestes.json', b, count=1))):
            n = self.datei(p)
            if n:
                return n
        if lauf and b == 'bestes.json':
            return self.datei(os.path.join(ERG, lauf, 'bestes.json'))
        return None


def messungen(namen):
    """Liste (modell, gegner, n, spiele, quote, quelle)."""
    out, fehlt = [], defaultdict(int)

    def neu(m, g, n, spiele, q, quelle):
        if m and re.match(r'(rauch|ppotest)', m) or g and re.match(r'(rauch|ppotest)', g):
            return                                  # Rauchtests (winzige Laeufe) nicht werten
        if m and g and m != g:
            out.append((m, g, int(n), int(spiele), float(q), quelle))
        else:
            fehlt[quelle] += 1

    for z in csv.DictReader(open(os.path.join(ARCHIV, 'register.csv'), encoding='utf-8')):
        if z.get('variante', 'original') != 'original':
            continue
        d = datetime.strptime(z['datum'], '%Y-%m-%d %H:%M')
        neu(namen.von(z['modell'], d, z['lauf']), namen.von(z['gegner'], d), z['spieler'], z['spiele'], z['quote'], 'register')
    p = os.path.join(ERG, 'duelle_05-12.csv')
    if os.path.exists(p):
        for z in csv.DictReader(open(p, encoding='utf-8')):
            m, g = namen.von(z['modell']), namen.von(z['gegner'])
            for n in (2, 3, 4):
                if z.get(f'q{n}'):
                    neu(m, g, n, 800, z[f'q{n}'], 'duelle_05-12')
    for p in glob.glob(os.path.join(ERG, '*', 'duelle.csv')):
        if 'rauch' in p:
            continue
        for z in csv.DictReader(open(p, encoding='utf-8')):
            neu(namen.von(z['modell']), namen.von(z['gegner']), z['spieler'], z['spiele'], z['quote'], 'cloud-duelle')
    for p in glob.glob(os.path.join(ERG, '*', 'pruefung.txt')):
        lauf = os.path.basename(os.path.dirname(p))
        m = namen.datei(os.path.join(ERG, lauf, 'bestes.json'))
        spiele = 300
        bp = os.path.join(ERG, lauf, 'befehl.txt')
        if os.path.exists(bp):
            try:
                spiele = ast.literal_eval(open(bp).readline()).get('pruef_spiele', 300)
            except (ValueError, SyntaxError):
                pass
        for zeile in open(p, encoding='utf-8'):
            r = re.match(r'Pruefung gegen (\S+), (\d) Spieler:\s+([\d.]+) %', zeile)
            if r and r.group(1) != 'start_modell.json':      # Startmodell ist lokal nicht eindeutig bekannt
                neu(m, namen.von(r.group(1)), r.group(2), spiele, float(r.group(3)) / 100, 'pruefung')
    return out, fehlt


def schaetze(daten, spieler, prior=0.02, schritte=4000):
    """Maximum-Likelihood (mit schwachem Prior gegen Unendlich bei nur Siegen) per Gradientenaufstieg."""
    namen = sorted({x for d in daten for x in d[:2]})
    idx = {n: i for i, n in enumerate(namen)}
    d = [x for x in daten if x[2] in spieler]
    if not d:
        return {}
    a = np.array([idx[x[0]] for x in d])
    b = np.array([idx[x[1]] for x in d])
    n1 = np.array([x[2] - 1 for x in d], float)
    w = np.array([x[3] for x in d], float)
    q = np.array([x[4] for x in d])
    r = np.zeros(len(namen))
    anker = idx.get('regel')
    lr = 0.5 / max(1.0, np.bincount(np.concatenate([a, b]), weights=np.concatenate([w, w])).max() / 800)
    for _ in range(schritte):
        p = 1 / (1 + n1 * np.exp(r[b] - r[a]))
        g = w * (q - p)                         # dLogL / d(r_a); fuer r_b das Negative
        grad = np.bincount(a, g, len(r)) - np.bincount(b, g, len(r)) - prior * r
        r += lr * grad / 100
        if anker is not None:
            r -= r[anker]
    partien = np.bincount(a, w, len(r)) + np.bincount(b, w, len(r))
    return {n: (1000 + SKALA * r[i], int(partien[i])) for n, i in idx.items() if partien[i] > 0}


def main():
    namen = Namen()
    daten, fehlt = messungen(namen)
    wertung = {'gesamt': schaetze(daten, (2, 3, 4))}
    for n in (2, 3, 4):
        wertung[n] = schaetze(daten, (n,))
    alle = sorted(wertung['gesamt'], key=lambda x: -wertung['gesamt'][x][0])
    app = {k: namen.datei(os.path.join(VIRIA, 'public', 'models', f'{k}.json')) for k in ('original', 'original-medium')}
    rolle = {app['original']: 'App Hard', app['original-medium']: 'App Medium', 'regel': 'App Easy'}
    with open(os.path.join(ERG, 'elo.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['rang', 'netz', 'elo', 'elo2', 'elo3', 'elo4', 'partien', 'rolle'])
        for i, n in enumerate(alle, 1):
            w.writerow([i, n, round(wertung['gesamt'][n][0]), *(round(wertung[k][n][0]) if n in wertung[k] else '' for k in (2, 3, 4)),
                        wertung['gesamt'][n][1], rolle.get(n, '')])
    zeilen = ['| Rang | Netz | Elo | 2 Sp | 3 Sp | 4 Sp | Partien | |', '|---|---|---|---|---|---|---|---|']
    for i, n in enumerate(alle, 1):
        e = [f'{wertung[k][n][0]:.0f}' if n in wertung[k] else '' for k in (2, 3, 4)]
        zeilen.append(f'| {i} | {n} | {wertung["gesamt"][n][0]:.0f} | {" | ".join(e)} | {wertung["gesamt"][n][1]} | {rolle.get(n, "")} |')
    kopf = (f'# Elo-Rangliste Viria (original), {datetime.now():%d.%m.%Y %H:%M}\n\n'
            f'{len(daten)} Messungen, {sum(d[3] for d in daten)} Partien; Regel-Bot = 1000. '
            f'Nicht zuordenbar: {dict(fehlt)}.\n'
            '+100 Elo heisst zu zweit ~64 % statt 50 %, zu viert ~37 % statt 25 % gegen das andere Netz.\n\n')
    open(os.path.join(ERG, 'elo.md'), 'w', encoding='utf-8').write(kopf + '\n'.join(zeilen) + '\n')
    print(kopf + '\n'.join(zeilen[:32]))


if __name__ == '__main__':
    main()
