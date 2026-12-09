"""Tempo-Vergleich von PPO-Varianten auf DERSELBEN Maschine (Cloud-Lauf, --skript tempo_vergleich.py).

Jede Variante ist ein kurzer train_ppo.py-Lauf mit festem Partien-Budget; gemessen werden Partien/h und Schritte/s.
Formen (--form): 'name|zusatzargumente|server' (server leer = aktueller Build, sonst Pfad zu einem anderen env_server.mjs).

    ... --skript tempo_vergleich.py --zusatz env_server_alt.mjs ppohaupt1-ppo.zip ppohaupt1-bestes.json \
        --form "alt|--ohne-ueberlappung|modelle/env_server_alt.mjs" --form "t5|--ohne-ueberlappung|" --form "t5t8||" \
        --basis "--fortsetzen modelle/ppohaupt1-ppo.zip --pool modelle/ppohaupt1-bestes.json:1" --spiele 15000 --runden 2

Ergebnis: ergebnisse/<name>/tempo.csv (variante, runde, partien, minuten, partien_h, schritte_s).
"""
import argparse
import csv
import os
import shlex
import subprocess
import sys
import time

HIER = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--form', action='append', required=True, help="'name|zusatzargumente|server'")
    p.add_argument('--basis', default='', help='Argumente fuer alle Varianten')
    p.add_argument('--spiele', type=int, default=15000)
    p.add_argument('--runden', type=int, default=1, help='Varianten abwechselnd so oft wiederholen')
    p.add_argument('--torch-threads', type=int, default=2)
    a, _ = p.parse_known_args()
    ordner = os.path.join(HIER, 'ergebnisse', a.name)
    os.makedirs(ordner, exist_ok=True)
    ergebnis = os.path.join(ordner, 'tempo.csv')
    with open(ergebnis, 'w', newline='') as f:
        csv.writer(f).writerow(['variante', 'runde', 'partien', 'minuten', 'partien_h', 'schritte_s'])
    for runde in range(a.runden):
        for v in a.form:
            vname, zusatz, server = (v.split('|') + ['', ''])[:3]
            lauf = f'{a.name}_{vname}_{runde}'
            umgebung = dict(os.environ)
            if server:
                umgebung['VIRIA_ENV_SERVER'] = os.path.abspath(server)
            befehl = [sys.executable, '-u', os.path.join(HIER, 'train_ppo.py'), '--name', lauf, '--max-spiele', str(a.spiele),
                      '--torch-threads', str(a.torch_threads), '--pruef-gegner', '--stufe', '2', '--minuten', '120',
                      *shlex.split(a.basis), *shlex.split(zusatz)]
            print('>>', vname, runde, ' '.join(befehl[2:]), flush=True)
            t0 = time.time()
            subprocess.run(befehl, env=umgebung, check=True)
            dauer = time.time() - t0
            with open(os.path.join(HIER, 'ergebnisse', lauf, 'verlauf.csv')) as f:
                zeilen = list(csv.DictReader(f))
            z = zeilen[-1]
            minuten, partien, schritte = float(z['zeit_min']), int(z['partien']), int(z['schritte'])
            zeile = [vname, runde, partien, round(minuten, 2), round(partien / minuten * 60), round(schritte / (minuten * 60))]
            print('== ', zeile, f'(Prozess {dauer / 60:.1f} min)', flush=True)
            with open(ergebnis, 'a', newline='') as f:
                csv.writer(f).writerow(zeile)


if __name__ == '__main__':
    main()
