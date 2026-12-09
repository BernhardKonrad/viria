"""Packt alles fuer Kaggle in EINE Zip-Datei: training/kaggle/viria-training.zip

    python training/kaggle/pack.py                      # neuer Lauf auf Kaggle
    python training/kaggle/pack.py --checkpoint nacht   # setzt dort den lokalen Lauf "nacht" fort

Enthalten: der gebuendelte Umgebungsserver (eine .mjs-Datei, keine node_modules noetig),
die Python-Trainingsdateien und kaggle_start.py. Auf Kaggle braucht es nur Python + numpy + Node.
"""
import argparse
import os
import shutil
import subprocess
import zipfile

HIER = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HIER)
VIRIA = os.path.dirname(TRAINING)
DATEIEN = ['nn.py', 'replay.py', 'viria_env.py', 'train_dqn.py', 'train_nacht.py', 'bewerte_modell.py', 'zyklus.py', 'nn_torch.py', 'tempo_bench.py', 'viria_gym.py', 'train_ppo.py', 'duell_lauf.py', 'ppo_tempo.py', 'tempo_vergleich.py']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', help='Name eines lokalen Laufs (training/ergebnisse/<name>/checkpoint.npz) zum Fortsetzen')
    p.add_argument('--ziel', default=os.path.join(HIER, 'viria-training.zip'))
    p.add_argument('--modell', help='Modell-JSON, das als start_modell.json mitkommt (Startpunkt/Vergleich fuer Stufe 2)')
    p.add_argument('--zusatz', nargs='*', default=[], help='weitere Modell-JSONs -> im Paket unter modelle/<name>.json')
    a = p.parse_args()

    print('Baue Umgebungsserver aus der aktuellen Engine ...')
    subprocess.run('npm run --silent build:env', cwd=VIRIA, shell=True, check=True)

    with zipfile.ZipFile(a.ziel, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in DATEIEN:
            z.write(os.path.join(TRAINING, f), f)
        z.write(os.path.join(TRAINING, 'build', 'env_server.mjs'), 'build/env_server.mjs')
        z.write(os.path.join(HIER, 'kaggle_start.py'), 'kaggle_start.py')
        for f in a.zusatz:
            z.write(f, 'modelle/' + os.path.basename(f))
            print('Zusatzmodell eingepackt:', 'modelle/' + os.path.basename(f))
        if a.modell:
            z.write(a.modell, 'start_modell.json')
            print('Startmodell eingepackt:', a.modell)
        if a.checkpoint:
            ckpt = os.path.join(TRAINING, 'ergebnisse', a.checkpoint, 'checkpoint.npz')
            if not os.path.exists(ckpt):
                raise SystemExit(f'Kein Checkpoint unter {ckpt}')
            z.write(ckpt, 'checkpoint.npz')
            print('Checkpoint eingepackt:', ckpt)
    groesse = os.path.getsize(a.ziel) / 1e6
    print(f'Fertig: {a.ziel} ({groesse:.1f} MB)')


if __name__ == '__main__':
    main()
