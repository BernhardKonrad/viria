"""Viria-Training auf Modal: gleiche Bedienung wie kaggle_lauf.py / gha_lauf.py.

Vorteile gegenueber GitHub Actions: bis 23 h je Lauf, Protokoll schon waehrend des Laufs (log.txt im Volume),
privat (kein oeffentliches Repo). Kosten: ~0,13 $/h je Lauf (2 physische Kerne, 4 GiB), Guthaben 30 $/Monat.
Kostenschutz: unter modal.com -> Settings -> Usage & Billing ein Spend limit von 0 $ setzen.

Einmalig:  python -m modal setup                          (Anmeldung im Browser)
           python -E training/modal/modal_lauf.py einrichten   (App deployen; nach Aenderungen an viria_modal.py wiederholen)
Laeufe:    python -E training/modal/modal_lauf.py starten --name m1 --stufe 2 --stunden 0.5 --start-modell ... [--zusatz ...]
           python -E training/modal/modal_lauf.py status
           python -E training/modal/modal_lauf.py logs --name m1
           python -E training/modal/modal_lauf.py holen --name m1      # -> training/ergebnisse/m1/
           python -E training/modal/modal_lauf.py abbrechen --name m1
Nur numpy, keine GPU (kommt bei Bedarf als zweite Funktion dazu). Lauf-IDs: training/modal/laeufe.json (lokal).
"""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings

warnings.filterwarnings('ignore', category=DeprecationWarning)
import modal  # noqa: E402

HIER = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HIER)
PACK = os.path.join(TRAINING, 'kaggle', 'pack.py')
LAEUFE = os.path.join(HIER, 'laeufe.json')
APP, FUNKTION, VOLUME = 'viria-training', 'lauf', 'viria-training'
PROZESSE = 3          # 2 physische Kerne = 4 vCPU -> 3 x Node + 1 x Python (wie Kaggle)


def lade():
    if os.path.exists(LAEUFE):
        with open(LAEUFE, encoding='utf-8') as f:
            return json.load(f)
    return {}


def speichere(d):
    with open(LAEUFE, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1)


def volume():
    return modal.Volume.from_name(VOLUME, create_if_missing=True)


def zustand(eintrag):
    """('laeuft'|'fertig'|'fehler', Text)."""
    call = modal.FunctionCall.from_id(eintrag['id'])
    try:
        rc = call.get(timeout=0)
    except TimeoutError:
        return 'laeuft', ''
    except Exception as e:  # noqa: BLE001
        return 'fehler', f'{type(e).__name__}: {str(e)[:120]}'
    return ('fertig', '') if rc == 0 else ('fehler', f'Rueckgabewert {rc}')


def einrichten(a):
    r = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'modal', 'deploy', os.path.join(HIER, 'viria_modal.py')])
    if r.returncode != 0:
        sys.exit('Deploy fehlgeschlagen. Angemeldet?  python -m modal setup')
    print('Bereit:  python -E training/modal/modal_lauf.py starten --name ...')


def starten(a):
    if not re.fullmatch(r'[A-Za-z0-9_\-]+', a.name):
        sys.exit('Laufname nur aus Buchstaben, Ziffern, _ und -')
    if os.path.exists(os.path.join(TRAINING, 'ergebnisse', a.name)):
        sys.exit(f'training/ergebnisse/{a.name} gibt es schon - Ergebnisse nie ueberschreiben, anderen Namen waehlen.')
    laeufe = lade()
    if a.name in laeufe:
        sys.exit(f'Lauf "{a.name}" gibt es auf Modal schon (status/holen).')
    try:
        fn = modal.Function.from_name(APP, FUNKTION)
        fn.hydrate()
    except Exception:  # noqa: BLE001
        sys.exit('App nicht deployt - zuerst:  python -E training/modal/modal_lauf.py einrichten')
    vol = volume()
    if _gibt_es(vol, f'ergebnisse/{a.name}'):
        sys.exit(f'Im Volume liegen schon Ergebnisse "{a.name}" - anderen Namen waehlen.')
    with tempfile.TemporaryDirectory() as tmp:
        zip_pfad = os.path.join(tmp, 'paket.zip')
        befehl = [sys.executable, PACK, '--ziel', zip_pfad]
        if a.checkpoint:
            befehl += ['--checkpoint', a.checkpoint]
        if a.start_modell:
            befehl += ['--modell', a.start_modell]
        if a.zusatz:
            befehl += ['--zusatz', *a.zusatz]
        subprocess.run(befehl, check=True)
        print(f'Lade Paket hoch ({os.path.getsize(zip_pfad) / 1e6:.1f} MB) ...')
        with vol.batch_upload(force=True) as b:
            b.put_file(zip_pfad, f'/pakete/{a.name}.zip')
    extra = ['--name', a.name, '--stufe', str(a.stufe), '--variante', a.variante, '--prozesse', str(PROZESSE), *a.weitere]
    if a.start_modell:
        extra += ['--start-modell', 'start_modell.json', '--vergleichs-modell', 'start_modell.json']
    call = fn.spawn(a.name, a.stunden, extra)
    laeufe[a.name] = {'id': call.object_id, 'start': time.strftime('%Y-%m-%d %H:%M'), 'stunden': a.stunden}
    speichere(laeufe)
    print(f'Laeuft: {a.name} ({call.object_id}).  Protokoll:  python -E training/modal/modal_lauf.py logs --name {a.name}')


def _gibt_es(vol, pfad):
    try:
        return len(vol.listdir(pfad)) > 0
    except Exception:  # noqa: BLE001
        return False


def status(a):
    for name, e in lade().items():
        if a.name and name != a.name:
            continue
        z, text = zustand(e)
        print(f'{name:24s} {z:8s} Start {e["start"]}  {e["stunden"]} h  {text}')


def logs(a):
    try:
        daten = b''.join(volume().read_file(f'ergebnisse/{a.name}/log.txt'))
    except Exception:  # noqa: BLE001
        sys.exit(f'Noch kein log.txt fuer {a.name} (Start dauert ~1-2 min; Volume wird alle 2 min aktualisiert).')
    muster = re.compile(a.filter)
    treffer = [z for z in daten.decode('utf-8', 'replace').splitlines() if muster.search(z)]
    for z in treffer[-a.zeilen:]:
        print(re.sub(r'\s(gradschritte|verlust|lehrer\w*|eps)=[^\s]+', '', z)[:260])


def holen(a):
    laeufe = lade()
    if a.name in laeufe:
        z, text = zustand(laeufe[a.name])
        if z == 'laeuft':
            sys.exit(f'{a.name} laeuft noch.')
        print(f'{a.name}: {z} {text}')
    ziel = os.path.join(TRAINING, 'ergebnisse', a.name)
    if os.path.exists(ziel) and os.listdir(ziel):
        sys.exit(f'{ziel} gibt es schon und ist nicht leer - nichts ueberschrieben.')
    vol = volume()
    n = 0
    for eintrag in vol.listdir(f'ergebnisse/{a.name}', recursive=True):
        if eintrag.type != modal.volume.FileEntryType.FILE:
            continue
        rel = os.path.relpath(eintrag.path, f'ergebnisse/{a.name}')
        lokal = os.path.join(ziel, rel)
        os.makedirs(os.path.dirname(lokal), exist_ok=True)
        with open(lokal, 'wb') as f:
            vol.read_file_into_fileobj(eintrag.path, f)
        n += 1
    print(f'{n} Dateien nach {ziel}')
    try:
        vol.remove_file(f'pakete/{a.name}.zip')
    except Exception:  # noqa: BLE001
        pass
    log = os.path.join(ziel, 'log.txt')
    if os.path.exists(log):
        with open(log, encoding='utf-8') as f:
            print(''.join(f.readlines()[-4:]))


def abbrechen(a):
    e = lade().get(a.name) or sys.exit(f'Lauf {a.name} unbekannt.')
    modal.FunctionCall.from_id(e['id']).cancel()
    print(f'{a.name} abgebrochen (bisherige Ergebnisse bleiben im Volume: holen).')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='befehl', required=True)
    sp.add_parser('einrichten')
    s = sp.add_parser('starten')
    s.add_argument('--name', required=True)
    s.add_argument('--stunden', type=float, default=8.0)
    s.add_argument('--checkpoint', help='lokalen Lauf fortsetzen (training/ergebnisse/<name>/checkpoint.npz)')
    s.add_argument('--stufe', type=int, choices=[1, 2], default=1)
    s.add_argument('--variante', choices=['minimal', 'basis2011', 'original'], default='original')
    s.add_argument('--start-modell')
    s.add_argument('--zusatz', nargs='*', default=[])
    st = sp.add_parser('status')
    st.add_argument('--name')
    lg = sp.add_parser('logs')
    lg.add_argument('--name', required=True)
    lg.add_argument('--zeilen', type=int, default=30)
    lg.add_argument('--filter', default=r'spiele=|Liga:|Startpunkt|Zyklus|Phase |Fehler|Error|Traceback|OOM|Zeit abgelaufen|Fertig|Rechner')
    h = sp.add_parser('holen')
    h.add_argument('--name', required=True)
    ab = sp.add_parser('abbrechen')
    ab.add_argument('--name', required=True)
    a, weitere = p.parse_known_args()
    if weitere and a.befehl != 'starten':
        p.error(f'unbekannte Optionen: {weitere}')
    a.weitere = weitere
    {'einrichten': einrichten, 'starten': starten, 'status': status, 'logs': logs, 'holen': holen,
     'abbrechen': abbrechen}[a.befehl](a)
