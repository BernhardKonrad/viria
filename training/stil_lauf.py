"""Spielstil-Analyse als Cloud-Lauf (GitHub Actions): arbeitet eine Auftragsliste mit stil_analyse.mjs ab.

Gestartet ueber gha_lauf.py; Skript, gebuendeltes stil_analyse.mjs und Auftragsliste kommen per --zusatz ins Paket
(dort unter modelle/), siehe training/stil_auftraege.py. Ergebnis: ergebnisse/<name>/stil.jsonl (eine Zeile je Auftrag)
und protokolle/<id>.txt (erste Partie eines Auftrags Zug fuer Zug, wo verlangt).
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HIER = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--auftraege', required=True, help='JSON-Datei mit einer Liste von Auftraegen')
    p.add_argument('--modelle', default='modelle')
    p.add_argument('--mjs', default='modelle/stil_analyse.mjs')
    p.add_argument('--prozesse', type=int, default=os.cpu_count() or 4)
    a, _ = p.parse_known_args()          # --stunden, --ohne-app-export ... vom Startskript: ohne Wirkung

    basis = os.getcwd()
    ordner = os.path.join(basis, 'ergebnisse', a.name)
    os.makedirs(os.path.join(ordner, 'protokolle'), exist_ok=True)
    auftraege = json.load(open(a.auftraege, encoding='utf-8'))
    for x in auftraege:
        if x.get('protokoll'):
            x['protokoll'] = os.path.join(ordner, 'protokolle', x['protokoll'])
    ziel = os.path.join(ordner, 'stil.jsonl')
    fertig = set()
    if os.path.exists(ziel):
        fertig = {json.loads(z)['id'] for z in open(ziel, encoding='utf-8') if z.strip()}
    offen = [x for x in auftraege if x['id'] not in fertig]
    t0 = time.time()
    print(f'{len(offen)} Auftraege ({len(fertig)} schon fertig), {a.prozesse} Prozesse', flush=True)

    def einer(x):
        r = subprocess.run(['node', a.mjs, a.modelle, json.dumps(x)], capture_output=True, text=True, encoding='utf-8')
        if r.returncode:
            return x['id'], None, r.stderr[-500:]
        return x['id'], r.stdout.strip(), ''

    with open(ziel, 'a', encoding='utf-8') as f, ThreadPoolExecutor(a.prozesse) as pool:
        for i, fut in enumerate(as_completed([pool.submit(einer, x) for x in offen]), 1):
            aid, zeile, fehler = fut.result()
            if zeile:
                f.write(zeile + '\n'); f.flush()
            else:
                print(f'FEHLER {aid}: {fehler}', flush=True)
            if i % 10 == 0 or i == len(offen):
                print(f'{i}/{len(offen)} fertig, {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
