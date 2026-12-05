"""Viria-Training auf GitHub Actions: gleiche Bedienung wie kaggle_lauf.py, aber bis zu 20 Laeufe gleichzeitig.

Rechner: oeffentliches Repo -> Linux, 4 vCPU, 16 GB, kostenlos, hoechstens 6 h je Lauf (hier 5,5 h Training).
Der Code und die Modelle reisen als VERSCHLUESSELTES Paket (Release "pakete" im Trainings-Repo), die Ergebnisse
kommen verschluesselt als Artefakt zurueck. Lesbar fuer andere ist nur das Protokoll (Zahlen) und lauf.yml.

Einmalig (legt das oeffentliche Repo <benutzer>/viria-training an, Workflow, Release, Schluessel-Secret):
    python -E training/gha/gha_lauf.py einrichten [--repo BENUTZER/viria-training]
Laufen lassen (alle Optionen wie bei kaggle_lauf.py starten; Unbekanntes geht an train_nacht.py / zyklus.py):
    python -E training/gha/gha_lauf.py starten --name gha1 --stufe 2 --stunden 0.5 --start-modell ... [--zusatz ...]
    python -E training/gha/gha_lauf.py status            # alle Laeufe
    python -E training/gha/gha_lauf.py logs --name gha1  # Protokoll (erst nach Ende verfuegbar)
    python -E training/gha/gha_lauf.py holen --name gha1 # -> training/ergebnisse/gha1/

Nur numpy (PyTorch bringt auf der CPU nichts, Messung 04.12.2026). Lokal bleiben (in .gitignore):
training/gha/schluessel.txt und training/gha/repo.txt.
"""
import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HIER = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HIER)
PACK = os.path.join(TRAINING, 'kaggle', 'pack.py')
SCHLUESSEL_DATEI = os.path.join(HIER, 'schluessel.txt')
REPO_DATEI = os.path.join(HIER, 'repo.txt')
WORKFLOW = 'lauf.yml'
RELEASE = 'pakete'
MAX_STUNDEN = 5.5


def gh(*args, check=True, eingabe=None):
    r = subprocess.run(['gh', *args], capture_output=True, text=True, encoding='utf-8', errors='replace', input=eingabe)
    if check and r.returncode != 0:
        sys.exit(f'gh {" ".join(args[:3])} ... fehlgeschlagen:\n{(r.stderr or r.stdout).strip()[-800:]}')
    return r


def openssl():
    for k in (shutil.which('openssl'), r'C:\Program Files\Git\mingw64\bin\openssl.exe', r'C:\Program Files\Git\usr\bin\openssl.exe'):
        if k and os.path.exists(k):
            return k
    sys.exit('openssl nicht gefunden (kommt mit Git for Windows).')


def schluessel():
    if not os.path.exists(SCHLUESSEL_DATEI):
        sys.exit('Kein Schluessel - zuerst:  python -E training/gha/gha_lauf.py einrichten')
    with open(SCHLUESSEL_DATEI) as f:
        return f.read().strip()


def repo():
    if not os.path.exists(REPO_DATEI):
        sys.exit('Trainings-Repo unbekannt - zuerst:  python -E training/gha/gha_lauf.py einrichten')
    with open(REPO_DATEI) as f:
        return f.read().strip()


def krypt(ein, aus, entschluesseln=False):
    """AES-256 mit openssl, Format identisch zum Workflow (Salted__, PBKDF2, 200000 Runden)."""
    befehl = [openssl(), 'enc', '-aes-256-cbc', '-pbkdf2', '-iter', '200000', '-pass', 'env:VIRIA_SCHLUESSEL',
              '-in', ein, '-out', aus] + (['-d'] if entschluesseln else ['-salt'])
    subprocess.run(befehl, check=True, env=dict(os.environ, VIRIA_SCHLUESSEL=schluessel()))


def laeufe(name=None):
    r = gh('run', 'list', '-R', repo(), '-w', WORKFLOW, '-L', '200',
           '--json', 'databaseId,displayTitle,status,conclusion,createdAt,updatedAt,url')
    alle = json.loads(r.stdout or '[]')
    return [x for x in alle if name is None or x['displayTitle'] == name]


def lauf_id(name):
    treffer = laeufe(name)
    if not treffer:
        sys.exit(f'Kein Lauf "{name}" im Repo {repo()} gefunden.')
    return treffer[0]          # neuester zuerst


def einrichten(a):
    benutzer = gh('api', 'user', '--jq', '.login').stdout.strip()
    ziel = a.repo or f'{benutzer}/viria-training'
    with open(REPO_DATEI, 'w') as f:
        f.write(ziel)
    if not os.path.exists(SCHLUESSEL_DATEI):
        with open(SCHLUESSEL_DATEI, 'w') as f:
            f.write(secrets.token_hex(32))
        print('Neuer Schluessel in', SCHLUESSEL_DATEI, '(nur lokal; ohne ihn sind die Ergebnisse unlesbar)')
    if gh('repo', 'view', ziel, check=False).returncode != 0:
        print('Lege oeffentliches Repo an:', ziel)
        gh('repo', 'create', ziel, '--public', '--description',
           'Trainingslaeufe fuer Viria (Pakete und Ergebnisse verschluesselt)')
    # Workflow ueber die API ablegen (kein lokaler Klon noetig)
    import base64
    with open(os.path.join(HIER, 'lauf.yml'), 'rb') as f:
        inhalt = base64.b64encode(f.read()).decode()
    pfad = f'repos/{ziel}/contents/.github/workflows/{WORKFLOW}'
    alt = gh('api', pfad, '--jq', '.sha', check=False)
    felder = ['-f', 'message=Workflow lauf.yml', '-f', f'content={inhalt}']
    if alt.returncode == 0 and alt.stdout.strip():
        felder += ['-f', f'sha={alt.stdout.strip()}']
    gh('api', '-X', 'PUT', pfad, *felder)
    print('Workflow abgelegt.')
    if gh('release', 'view', RELEASE, '-R', ziel, check=False).returncode != 0:
        gh('release', 'create', RELEASE, '-R', ziel, '--title', 'Pakete (verschluesselt)',
           '--notes', 'Verschluesselte Trainingspakete; werden nach dem Holen geloescht.')
        print('Release "pakete" angelegt.')
    gh('secret', 'set', 'VIRIA_SCHLUESSEL', '-R', ziel, eingabe=schluessel())
    print(f'Secret gesetzt. Bereit:  python -E training/gha/gha_lauf.py starten --name ...\n'
          f'Im Browser: https://github.com/{ziel}/actions')


def starten(a):
    if a.stunden > MAX_STUNDEN:
        sys.exit(f'GitHub Actions erlaubt 6 h je Lauf: --stunden hoechstens {MAX_STUNDEN} (Budget ueber --max-spiele planen).')
    if not re.fullmatch(r'[A-Za-z0-9_\-]+', a.name):
        sys.exit('Laufname nur aus Buchstaben, Ziffern, _ und -')
    if os.path.exists(os.path.join(TRAINING, 'ergebnisse', a.name)):
        sys.exit(f'training/ergebnisse/{a.name} gibt es schon - Ergebnisse nie ueberschreiben, anderen Namen waehlen.')
    if any(x['status'] != 'completed' for x in laeufe(a.name)):
        sys.exit(f'Ein Lauf "{a.name}" laeuft schon.')
    paket = f'{a.name}.zip.enc'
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
        enc = os.path.join(tmp, paket)
        krypt(zip_pfad, enc)
        print(f'Lade verschluesseltes Paket hoch ({os.path.getsize(enc) / 1e6:.1f} MB) ...')
        gh('release', 'upload', RELEASE, enc, '-R', repo(), '--clobber')
    extra = ['--name', a.name, '--stufe', str(a.stufe), '--variante', a.variante, *a.weitere]
    if a.start_modell:
        extra += ['--start-modell', 'start_modell.json', '--vergleichs-modell', 'start_modell.json']
    gh('workflow', 'run', WORKFLOW, '-R', repo(), '-f', f'name={a.name}', '-f', f'paket={paket}',
       '-f', f'stunden={a.stunden}', '-f', f'argumente={json.dumps(extra)}')
    for _ in range(10):                      # die Lauf-ID erscheint nach ein paar Sekunden
        time.sleep(3)
        t = laeufe(a.name)
        if t:
            print(f'Laeuft: {t[0]["url"]}')
            break
    else:
        print('Gestartet (Lauf-ID noch nicht sichtbar). Status:  python -E training/gha/gha_lauf.py status')


def status(a):
    for x in laeufe(a.name):
        ende = x['conclusion'] or ''
        print(f'{x["displayTitle"]:24s} {x["status"]:12s} {ende:10s} Start {x["createdAt"][5:16].replace("T", " ")} UTC  '
              f'zuletzt {x["updatedAt"][11:16]}')


def logs(a):
    x = lauf_id(a.name)
    if x['status'] != 'completed':
        r = gh('run', 'view', str(x['databaseId']), '-R', repo(), '--json', 'jobs')
        for job in json.loads(r.stdout)['jobs']:
            schritte = [s['name'] for s in job['steps'] if s['status'] == 'in_progress']
            print(f'{a.name}: {x["status"]}, Schritt: {", ".join(schritte) or "-"} (Protokoll erst nach dem Ende)')
        return
    text = gh('run', 'view', str(x['databaseId']), '-R', repo(), '--log').stdout
    muster = re.compile(a.filter)
    treffer = [z.split('\t', 2)[-1].rstrip() for z in text.splitlines() if muster.search(z)]
    for z in treffer[-a.zeilen:]:
        z = re.sub(r'^\S+Z\s', '', z)                      # Zeitstempel von GitHub
        z = re.sub(r'\s(gradschritte|verlust|lehrer\w*|eps)=[^\s]+', '', z)
        print(z[:260])


def holen(a):
    x = lauf_id(a.name)
    if x['status'] != 'completed':
        sys.exit(f'{a.name} ist noch nicht fertig ({x["status"]}).')
    ziel = os.path.join(TRAINING, 'ergebnisse', a.name)
    if os.path.exists(ziel) and os.listdir(ziel):
        sys.exit(f'{ziel} gibt es schon und ist nicht leer - nichts ueberschrieben.')
    with tempfile.TemporaryDirectory() as tmp:
        gh('run', 'download', str(x['databaseId']), '-R', repo(), '-n', 'ergebnisse', '-D', tmp)
        tgz = os.path.join(tmp, 'ergebnisse.tgz')
        krypt(os.path.join(tmp, 'ergebnisse.tgz.enc'), tgz, entschluesseln=True)
        with tarfile.open(tgz) as t:
            t.extractall(os.path.join(tmp, 'aus'), filter='data')
        quelle = os.path.join(tmp, 'aus', 'ergebnisse', a.name)
        if not os.path.isdir(quelle):
            sys.exit(f'Im Artefakt fehlt ergebnisse/{a.name} (Lauf abgebrochen?). Protokoll:  logs --name {a.name}')
        shutil.copytree(quelle, ziel, dirs_exist_ok=True)
    n = sum(len(d) for _, _, d in os.walk(ziel))
    print(f'{n} Dateien nach {ziel}  (Lauf: {x["conclusion"]})')
    gh('release', 'delete-asset', RELEASE, f'{a.name}.zip.enc', '-R', repo(), '-y', check=False)   # Paket aufraeumen
    log = os.path.join(ziel, 'log.txt')
    if os.path.exists(log):
        with open(log, encoding='utf-8') as f:
            print(''.join(f.readlines()[-6:]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='befehl', required=True)
    e = sp.add_parser('einrichten')
    e.add_argument('--repo', help='Trainings-Repo BENUTZER/NAME (Standard: <du>/viria-training)')
    s = sp.add_parser('starten')
    s.add_argument('--name', required=True, help='Laufname = Ergebnisordner unter training/ergebnisse/')
    s.add_argument('--stunden', type=float, default=MAX_STUNDEN)
    s.add_argument('--checkpoint', help='lokalen Lauf fortsetzen (training/ergebnisse/<name>/checkpoint.npz)')
    s.add_argument('--stufe', type=int, choices=[1, 2], default=1)
    s.add_argument('--variante', choices=['minimal', 'basis2011', 'original'], default='original')
    s.add_argument('--start-modell', help='Modell-JSON als Startpunkt und Vergleich')
    s.add_argument('--zusatz', nargs='*', default=[], help='weitere Modelle (im Paket unter modelle/<name>.json)')
    st = sp.add_parser('status')
    st.add_argument('--name')
    lg = sp.add_parser('logs')
    lg.add_argument('--name', required=True)
    lg.add_argument('--zeilen', type=int, default=30)
    lg.add_argument('--filter', default=r'spiele=|Liga:|Startpunkt|Zyklus|Phase |Fehler|Error|Traceback|OOM|Zeit abgelaufen|Fertig|'
                                        r'Lernschritte|CPU:|model name|Starte Training')
    h = sp.add_parser('holen')
    h.add_argument('--name', required=True)
    a, weitere = p.parse_known_args()
    if weitere and a.befehl != 'starten':
        p.error(f'unbekannte Optionen: {weitere}')
    a.weitere = weitere
    {'einrichten': einrichten, 'starten': starten, 'status': status, 'logs': logs, 'holen': holen}[a.befehl](a)
