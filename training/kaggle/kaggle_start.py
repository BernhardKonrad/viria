"""Startet das Viria-Training auf Kaggle (oder jedem Linux-Rechner).

Im Kaggle-Notebook genuegt eine Zelle:
    !python /kaggle/input/viria-training/kaggle_start.py --stunden 11

Was das Skript tut:
  1. Node.js finden – oder (falls nicht vorhanden) die offizielle Linux-Version von nodejs.org laden.
     Dafuer muss im Notebook "Internet" eingeschaltet sein (Kaggle verlangt dafuer eine Telefon-Verifizierung).
  2. Den Trainingscode nach /kaggle/working/training kopieren.
  3. Einen Checkpoint fortsetzen, falls einer unter /kaggle/input/... liegt (z.B. die Ausgabe eines
     frueheren Laufs als Eingabe hinzugefuegt).
  4. train_nacht.py mit allen freien Kernen starten.
  5. Ergebnisse nach /kaggle/working/ergebnisse legen – Kaggle speichert diesen Ordner als "Output".

Lokal testen: KAGGLE_INPUT und KAGGLE_WORKING auf eigene Ordner setzen.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request

PAKET = os.path.dirname(os.path.abspath(__file__))
INPUT = os.environ.get('KAGGLE_INPUT', '/kaggle/input')
WORKING = os.environ.get('KAGGLE_WORKING', '/kaggle/working')
NODE_VERSION = 'v22.11.0'


def node_bereitstellen():
    if shutil.which('node'):
        print('Node gefunden:', subprocess.run(['node', '--version'], capture_output=True, text=True).stdout.strip())
        return
    ziel = os.path.join(WORKING, 'node')
    bin_dir = os.path.join(ziel, f'node-{NODE_VERSION}-linux-x64', 'bin')
    if not os.path.exists(os.path.join(bin_dir, 'node')):
        url = f'https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-linux-x64.tar.xz'
        print('Node nicht vorhanden – lade', url)
        os.makedirs(ziel, exist_ok=True)
        archiv = os.path.join(ziel, 'node.tar.xz')
        try:
            urllib.request.urlretrieve(url, archiv)
        except Exception as e:
            sys.exit(f'Download fehlgeschlagen ({e}). Im Notebook rechts unter "Settings" -> "Internet" einschalten.')
        with tarfile.open(archiv) as t:
            t.extractall(ziel, filter='data')
        os.remove(archiv)
    os.environ['PATH'] = bin_dir + os.pathsep + os.environ['PATH']
    print('Node bereit:', subprocess.run(['node', '--version'], capture_output=True, text=True).stdout.strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stunden', type=float, default=11.0, help='Kaggle erlaubt 12 h; Rest ist Puffer')
    p.add_argument('--name', default='kaggle')
    p.add_argument('--prozesse', type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument('--skript', default='train_nacht.py', help='train_nacht.py oder zyklus.py')
    p.add_argument('--blas-threads', type=int, default=1,
                   help='Threads fuer numpy; 1 (Standard) ist auf Kaggle fast doppelt so schnell wie frei (Messung 04.12.2026), 0 = frei')
    a, weitere = p.parse_known_args()       # alles Unbekannte geht an train_nacht.py
    a.weitere = weitere

    node_bereitstellen()

    # Code an einen beschreibbaren Ort kopieren (Kaggle-Inputs sind schreibgeschuetzt)
    arbeit = os.path.join(WORKING, 'training')
    if os.path.exists(arbeit):
        shutil.rmtree(arbeit)
    shutil.copytree(PAKET, arbeit, ignore=shutil.ignore_patterns('checkpoint*.npz', '__pycache__'))

    # Ergebnisse direkt in den Output-Ordner (bleibt nach dem Lauf erhalten)
    ergebnisse = os.path.join(WORKING, 'ergebnisse', a.name)
    os.makedirs(ergebnisse, exist_ok=True)
    os.makedirs(os.path.join(arbeit, 'ergebnisse'), exist_ok=True)
    quelle = os.path.join(arbeit, 'ergebnisse', a.name)     # dort schreibt train_nacht.py
    try:
        os.symlink(ergebnisse, quelle, target_is_directory=True)   # Linux/Kaggle: direkt in den Output
    except OSError:
        os.makedirs(quelle, exist_ok=True)                  # sonst am Ende kopieren
    ziel_ckpt = os.path.join(quelle, 'checkpoint.npz')

    # Checkpoint fortsetzen: im Paket oder in irgendeinem anderen Input
    if not os.path.exists(ziel_ckpt):
        kandidaten = sorted(glob.glob(os.path.join(PAKET, 'checkpoint*.npz')) +
                            glob.glob(os.path.join(INPUT, '**', 'checkpoint.npz'), recursive=True),
                            key=os.path.getmtime)
        if kandidaten:
            shutil.copyfile(kandidaten[-1], ziel_ckpt)
            print('Setze fort von', kandidaten[-1])
        else:
            print('Kein Checkpoint gefunden – neuer Lauf')

    print(f'Starte Training: {a.stunden} h, {a.prozesse} Prozesse, Ergebnisse in {ergebnisse}', flush=True)
    befehl = [sys.executable, '-u', a.skript, '--stunden', str(a.stunden), '--prozesse', str(a.prozesse),
              '--name', a.name, '--ohne-app-export', *a.weitere]
    umgebung = dict(os.environ)
    if a.blas_threads:
        for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            umgebung[k] = str(a.blas_threads)
    r = subprocess.run(befehl, cwd=arbeit, env=umgebung)
    if os.path.realpath(quelle) != os.path.realpath(ergebnisse):
        shutil.copytree(quelle, ergebnisse, dirs_exist_ok=True)
    print('\nFertig. Herunterladen: Output-Tab -> ergebnisse/' + a.name + '/ (bestes.json, verlauf.csv, log.txt, checkpoint.npz)')
    sys.exit(r.returncode)


if __name__ == '__main__':
    main()
