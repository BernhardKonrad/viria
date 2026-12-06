"""Viria-Training auf Kaggle steuern – vom eigenen Rechner aus (offizielles Kaggle-CLI).

Einmalig einrichten (siehe ANLEITUNG.md):  pip install kaggle   +   API-Token nach %USERPROFILE%\\.kaggle\\kaggle.json

    python training/kaggle/kaggle_lauf.py starten [--stunden 11] [--checkpoint nacht]
    python training/kaggle/kaggle_lauf.py status
    python training/kaggle/kaggle_lauf.py holen

starten:  packt Code + Umgebungsserver, laedt sie als PRIVATES Dataset "viria-training" hoch und startet
          ein PRIVATES Kaggle-Script "viria-training-run" (CPU, Internet an fuer Node).
holen:    laedt bestes.json, verlauf.csv, log.txt, checkpoint.npz nach training/ergebnisse/kaggle/.
          Ein spaeteres "starten" setzt dann automatisch von diesem Checkpoint fort (--checkpoint kaggle).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

HIER = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HIER)
def namen(name):
    """Jeder Lauf hat sein eigenes Dataset und seinen eigenen Kernel -> mehrere Laeufe parallel moeglich.
    'kaggle' behaelt die alten Namen (erster Lauf)."""
    if name == 'kaggle':
        return 'viria-training', 'viria-training-run'
    # Kaggle leitet die Adresse aus dem Titel ab ("Viria Training Run <name>") -> genau so benennen
    return f'viria-training-{name.lower()}', f'viria-training-run-{name.lower()}'


def kaggle(*args, check=True):
    # "python -m kaggle" funktioniert auch, wenn der Scripts-Ordner nicht im PATH ist
    umgebung = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')   # Windows: sonst cp1252-Fehler
    r = subprocess.run([sys.executable, '-m', 'kaggle', *args], capture_output=True, text=True,
                       encoding='utf-8', errors='replace', env=umgebung)
    r.stdout, r.stderr = r.stdout or '', r.stderr or ''
    if 'No module named kaggle' in r.stderr:
        sys.exit('Kaggle-CLI fehlt:  pip install kaggle   (siehe training/kaggle/ANLEITUNG.md)')
    if check and r.returncode != 0:
        sys.exit(f'kaggle {" ".join(args)} fehlgeschlagen:\n{r.stdout}\n{r.stderr}')
    return r


BENUTZER_DATEI = os.path.join(HIER, 'kaggle_benutzer.txt')   # nur der Benutzername, kein Geheimnis


def benutzer():
    """Kaggle-Benutzername: Umgebungsvariable, kaggle.json (altes Format) oder kaggle_benutzer.txt."""
    if os.environ.get('KAGGLE_USERNAME'):
        return os.environ['KAGGLE_USERNAME']
    alt = os.path.join(os.path.expanduser('~'), '.kaggle', 'kaggle.json')
    if os.path.exists(alt):
        with open(alt) as f:
            return json.load(f)['username']
    if os.path.exists(BENUTZER_DATEI):
        return open(BENUTZER_DATEI).read().strip()
    sys.exit('Kaggle-Benutzername unbekannt:  python training/kaggle/kaggle_lauf.py einrichten --benutzer DEINNAME')


def einrichten(a):
    """Benutzernamen merken und pruefen, ob die Anmeldung funktioniert."""
    if a.benutzer:
        with open(BENUTZER_DATEI, 'w') as f:
            f.write(a.benutzer.strip())
    u = benutzer()
    r = kaggle('datasets', 'list', '--mine', check=False)
    if r.returncode != 0:
        sys.exit('Anmeldung bei Kaggle klappt noch nicht:\n' + (r.stderr or r.stdout).strip()[-600:])
    print(f'Verbunden als {u}. Bereit:  python training/kaggle/kaggle_lauf.py starten')


def starten(a):
    if not re.fullmatch(r'[a-z0-9-]+', a.name):
        sys.exit('Kaggle-Laufname nur aus Kleinbuchstaben, Ziffern und - (Unterstrich: Dataset wird nicht verknuepft, 06.12.2026)')
    u = benutzer()
    DATASET, KERNEL = namen(a.name)
    with tempfile.TemporaryDirectory() as tmp:
        # 1) Dataset: der entpackte Inhalt von viria-training.zip
        zip_pfad = os.path.join(tmp, 'paket.zip')
        befehl = [sys.executable, os.path.join(HIER, 'pack.py'), '--ziel', zip_pfad]
        if a.checkpoint:
            befehl += ['--checkpoint', a.checkpoint]
        if a.start_modell:
            befehl += ['--modell', a.start_modell]
        if a.zusatz:
            befehl += ['--zusatz', *a.zusatz]
        subprocess.run(befehl, check=True)
        ds = os.path.join(tmp, 'dataset')
        with zipfile.ZipFile(zip_pfad) as z:
            z.extractall(ds)
        with open(os.path.join(ds, 'dataset-metadata.json'), 'w', encoding='utf-8') as f:
            json.dump({'title': f'Viria Training {a.name}', 'id': f'{u}/{DATASET}', 'licenses': [{'name': 'other'}]}, f)
        vorhanden = kaggle('datasets', 'status', f'{u}/{DATASET}', check=False).returncode == 0
        if vorhanden:
            print('Aktualisiere Dataset ...')
            kaggle('datasets', 'version', '-p', ds, '-m', 'neuer Stand', '--dir-mode', 'zip')
        else:
            print('Lege privates Dataset an ...')
            kaggle('datasets', 'create', '-p', ds, '--dir-mode', 'zip')
        # 2) Kernel (Script), der kaggle_start.py aufruft
        extra = ['--name', a.name, '--stufe', str(a.stufe), '--variante', a.variante]
        extra += getattr(a, 'weitere', [])   # alles Weitere geht unveraendert an train_nacht.py
        if not a.numpy:
            extra += ['--backend', 'torch']      # auf Kaggle Standard, mit und ohne GPU
        if a.start_modell:
            extra += ['--start-modell', 'start_modell.json', '--vergleichs-modell', 'start_modell.json']
        kd = os.path.join(tmp, 'kernel')
        os.makedirs(kd)
        with open(os.path.join(kd, 'run.py'), 'w', encoding='utf-8') as f:
            f.write(
                'import glob, subprocess, sys, time\n'
                '# Kaggle braucht nach dem Dataset-Upload manchmal einen Moment\n'
                'for _ in range(30):\n'
                "    k = glob.glob('/kaggle/input/**/kaggle_start.py', recursive=True)\n"
                '    if k: break\n'
                '    time.sleep(10)\n'
                "if not k: sys.exit('kaggle_start.py nicht gefunden - ist das Dataset verknuepft?')\n"
                f"sys.exit(subprocess.run([sys.executable, '-u', k[0], '--stunden', '{a.stunden}'] + {extra!r}).returncode)\n")
        meta = {
            'id': f'{u}/{KERNEL}', 'title': f'Viria Training Run {a.name}', 'code_file': 'run.py',
            'language': 'python', 'kernel_type': 'script', 'is_private': True,
            'enable_gpu': bool(a.gpu), 'enable_tpu': False, 'enable_internet': True,
            'dataset_sources': [f'{u}/{DATASET}'], 'competition_sources': [], 'kernel_sources': [],
        }
        if a.gpu:
            meta['machine_shape'] = 'NvidiaTeslaT4'
            meta['docker_image'] = 'gcr.io/kaggle-gpu-images/python'   # sonst waehlt Kaggle das CPU-Image (benchgpu, 04.12.)
        with open(os.path.join(kd, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=1)
        print('Starte Kaggle-Lauf ...')
        # enable_gpu allein liefert eine CPU-Maschine (gpu1, 04.12.2026); die GPU muss beim Push angefordert werden
        r = kaggle('kernels', 'push', '-p', kd, *(['--accelerator', 'NvidiaTeslaT4'] if a.gpu else []))
        print(r.stdout.strip())
    print(f'\nLaeuft. Status:  python training/kaggle/kaggle_lauf.py status\n'
          f'Im Browser:      https://www.kaggle.com/code/{u}/{KERNEL}')


def status(a):
    print(kaggle('kernels', 'status', f'{benutzer()}/{namen(a.name)[1]}').stdout.strip())


def logs(a):
    """Live-Protokoll eines laufenden Laufs: liest `sekunden` lang mit und zeigt die wichtigen Zeilen."""
    import re
    import threading
    umgebung = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    p = subprocess.Popen([sys.executable, '-m', 'kaggle', 'kernels', 'logs', '-f', f'{benutzer()}/{namen(a.name)[1]}'],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                         env=umgebung)
    zeilen = []
    t = threading.Thread(target=lambda: zeilen.extend(p.stdout), daemon=True)
    t.start()
    t.join(a.sekunden)
    p.kill()
    muster = re.compile(a.filter)
    treffer = [z.rstrip() for z in zeilen if muster.search(z)]
    for z in treffer[-a.zeilen:]:
        # Zeitstempel und unwichtige Felder kuerzen
        z = re.sub(r'\s(gradschritte|verlust|lehrer\w*|eps)=[^\s]+', '', z)
        print(z[:260])
    if not treffer:
        print(f'(keine passenden Zeilen in {a.sekunden} s – Lauf evtl. noch im Start oder fertig: status pruefen)')


def holen(a):
    ziel = os.path.join(TRAINING, 'ergebnisse', a.name)
    os.makedirs(ziel, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        kaggle('kernels', 'output', f'{benutzer()}/{namen(a.name)[1]}', '-p', tmp, '--force')
        n = 0
        lauf = [w for w, _, _ in os.walk(tmp) if w.replace(os.sep, '/').endswith('/ergebnisse/' + a.name)]
        if lauf:
            # ganzer Ergebnisordner mit Unterordnern (Zyklus-Laeufe: champions/, aNN/, hNN/ ...)
            for wurzel, _, dateien in os.walk(lauf[0]):
                ziel_w = os.path.join(ziel, os.path.relpath(wurzel, lauf[0]))
                os.makedirs(ziel_w, exist_ok=True)
                for d in dateien:
                    shutil.copyfile(os.path.join(wurzel, d), os.path.join(ziel_w, d))
                    n += 1
        else:
            for wurzel, _, dateien in os.walk(tmp):
                for d in dateien:
                    if d in ('bestes.json', 'verlauf.csv', 'log.txt', 'checkpoint.npz'):
                        shutil.copyfile(os.path.join(wurzel, d), os.path.join(ziel, d))
                        n += 1
    print(f'{n} Dateien nach {ziel}')
    log = os.path.join(ziel, 'log.txt')
    if os.path.exists(log):
        with open(log, encoding='utf-8') as f:
            print(''.join(f.readlines()[-6:]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='befehl', required=True)
    e = sp.add_parser('einrichten')
    e.add_argument('--benutzer', help='dein Kaggle-Benutzername (steht oben rechts im Profil)')
    s = sp.add_parser('starten')
    s.add_argument('--stunden', type=float, default=11.0)
    s.add_argument('--checkpoint', help='lokalen Lauf fortsetzen, z.B. "nacht" oder "kaggle"')
    s.add_argument('--stufe', type=int, choices=[1, 2], default=1)
    s.add_argument('--variante', choices=['minimal', 'basis2011', 'original'], default='original')
    s.add_argument('--start-modell', help='Modell-JSON als Startpunkt und Vergleich (Stufe 2: das Stufe-1-Netz)')
    s.add_argument('--zusatz', nargs='*', default=[], help='weitere Modelle fuers Paket (auf Kaggle unter modelle/<name>.json)')
    s.add_argument('--name', default='kaggle', help='Ergebnisordner auf Kaggle (z.B. kaggle2 fuer Stufe 2)')
    s.add_argument('--gpu', action='store_true',
                   help='Kaggle-GPU (T4) einschalten; GPU-Kontingent ~30 h/Woche')
    s.add_argument('--numpy', action='store_true',
                   help='mit numpy statt PyTorch lernen (PyTorch ist auf der Kaggle-CPU ~1,65x schneller, Messung 04.12.2026)')
    st = sp.add_parser('status')
    st.add_argument('--name', default='kaggle')
    lg = sp.add_parser('logs', help='Live-Protokoll (Messungen, Liga, Fehler) eines laufenden Laufs')
    lg.add_argument('--name', default='kaggle')
    lg.add_argument('--sekunden', type=int, default=50)
    lg.add_argument('--zeilen', type=int, default=30)
    lg.add_argument('--filter', default=r'spiele=|Liga:|Startpunkt|Zyklus|Phase |Fehler|Error|Traceback|OOM|Zeit abgelaufen|Fertig')
    h = sp.add_parser('holen')
    h.add_argument('--name', default='kaggle', help='lokaler Ergebnisordner unter training/ergebnisse/')
    a, weitere = p.parse_known_args()
    if weitere and a.befehl != 'starten':
        p.error(f'unbekannte Optionen: {weitere}')
    a.weitere = weitere
    {'einrichten': einrichten, 'starten': starten, 'status': status, 'logs': logs, 'holen': holen}[a.befehl](a)
