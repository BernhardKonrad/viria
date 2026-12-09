"""Auftragslisten fuer die Spielstil-Analyse (Kapitel "Strategien", 09.12.2026) und Start auf GitHub Actions.

    python -E training/stil_auftraege.py            # schreibt training/build/stil_<gruppe>.json und startet 4 Laeufe
    python -E training/stil_auftraege.py --nur-schreiben

Gruppen (je 400 Partien je Auftrag, Rollen wandern ueber die Sitze):
  A stil      jedes Netz gegen sich selbst, zu 2/3/4                       -> Spielstil-Profil
  B matrix    X gegen (n-1) x Y fuer 8 Vertreter, zu 2/3/4                 -> wer schlaegt wen (Ausnutzbarkeit)
  C zwang     Transitionszahl erzwungen (1..20) fuer ein Netz in fremdem Feld -> beste Antwort auf das Feld
  D regeln    Regelvarianten (Transitionszahl begrenzt, hoeheres Ziel)     -> wuerde eine Regel den Wettlauf bremsen?
"""
import argparse
import json
import os
import subprocess

HIER = os.path.dirname(os.path.abspath(__file__))
VIRIA = os.path.dirname(HIER)
ARCHIV = os.path.join(HIER, 'modelle_archiv')

DQN = ['original-stufe2-ligaB-77321-spiele', 'zyklus1-champ02', 'zyklus2-champ03', 'zyklus3a-champ03', 'h5b512-champ04', 'taglr05-champ02']
PPO = ['ppostart-bestes', 'pponacht-bestes', 'ppodqn2-bestes', 'hpent03-bestes', 'ppohaupt1-bestes']
AUSB = ['ausbeuter_zyklus3a_04', 'ausbppo4-bestes']
ALLE = ['regel', 'zufall'] + DQN + PPO + AUSB
VERTRETER = ['regel', 'zyklus2-champ03', 'h5b512-champ04', 'taglr05-champ02', 'ppostart-bestes', 'ppodqn2-bestes', 'hpent03-bestes', 'ppohaupt1-bestes']
SPIELE = 400


def gruppen():
    A, B, C, D = [], [], [], []
    for x in ALLE:
        for k in (2, 3, 4):
            A.append(dict(id=f'stil|{x}|{k}', netze=[x] * k, spiele=SPIELE, seed=100 + k,
                          protokoll=f'{x}_{k}.txt' if k in (2, 4) else None))
    for x in VERTRETER:
        for y in VERTRETER:
            if x != y:
                for k in (2, 3, 4):
                    B.append(dict(id=f'matrix|{x}|{y}|{k}', netze=[x] + [y] * (k - 1), spiele=SPIELE, seed=200 + k))
    for f in ('ppohaupt1-bestes', 'h5b512-champ04', 'regel'):
        for feld in ('h5b512-champ04', 'ppohaupt1-bestes'):
            for k in (3, 4):
                for z in (1, 2, 3, 5, 8, 10, 12, 15, 18, 20):
                    C.append(dict(id=f'zwang|{f}|{feld}|{k}|{z}', netze=[f] + [feld] * (k - 1), spiele=SPIELE, seed=300 + k, zwang={'0': z}))
    varianten = {'basis': {}, 'klammer5-16': {'klammer': [5, 16]}, 'klammer3-18': {'klammer': [3, 18]}, 'ziel10': {'ziel': 10}, 'ziel12': {'ziel': 12}}
    for v, opt in varianten.items():
        for k in (2, 3, 4):
            for x in ('ppohaupt1-bestes', 'h5b512-champ04', 'ppodqn2-bestes', 'regel'):
                D.append(dict(id=f'regeln|{v}|{x}|{k}', netze=[x] * k, spiele=SPIELE, seed=400 + k, **opt))
            D.append(dict(id=f'regeln|{v}|ppohaupt1-gegen-h5b512|{k}', netze=['ppohaupt1-bestes'] + ['h5b512-champ04'] * (k - 1),
                          spiele=SPIELE, seed=400 + k, **opt))
            D.append(dict(id=f'regeln|{v}|h5b512-gegen-ppohaupt1|{k}', netze=['h5b512-champ04'] + ['ppohaupt1-bestes'] * (k - 1),
                          spiele=SPIELE, seed=400 + k, **opt))
    return {'a': A, 'b': B, 'c': C, 'd': D}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nur-schreiben', action='store_true')
    p.add_argument('--gruppen', default='abcd')
    a = p.parse_args()
    subprocess.run('npx esbuild training/stil_analyse.ts --bundle --platform=node --format=esm '
                   '--outfile=training/build/stil_analyse.mjs --log-level=warning', cwd=VIRIA, shell=True, check=True)
    modelle = [os.path.join(ARCHIV, m + '.json') for m in ALLE if m not in ('regel', 'zufall')]
    for m in modelle:
        assert os.path.exists(m), m
    for g, liste in gruppen().items():
        if g not in a.gruppen:
            continue
        for x in liste:
            if x.get('protokoll') is None:
                x.pop('protokoll', None)
        datei = os.path.join(HIER, 'build', f'stil_{g}.json')
        json.dump(liste, open(datei, 'w', encoding='utf-8'))
        print(f'Gruppe {g}: {len(liste)} Auftraege -> {datei}')
        if a.nur_schreiben:
            continue
        befehl = ['python', '-E', os.path.join(HIER, 'gha', 'gha_lauf.py'), 'starten', '--name', f'stil{g}', '--stunden', '5',
                  '--skript', 'modelle/stil_lauf.py',
                  '--zusatz', *modelle, os.path.join(HIER, 'stil_lauf.py'), os.path.join(HIER, 'build', 'stil_analyse.mjs'), datei,
                  '--auftraege', f'modelle/stil_{g}.json']
        subprocess.run(befehl, cwd=VIRIA, check=True)


if __name__ == '__main__':
    main()
