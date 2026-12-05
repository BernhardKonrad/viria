"""Modal-App fuer Viria-Trainingslaeufe (wird von modal_lauf.py deployt und gestartet, nicht direkt aufrufen).

Ein Lauf = ein Container mit 2 physischen Kernen (= 4 vCPU wie Kaggle/GitHub) und 4 GiB, fest begrenzt, damit
Kosten und Tempo planbar sind (~0,13 $/h). Paket und Ergebnisse liegen im privaten Volume "viria-training":
    pakete/<name>.zip         Paket von pack.py
    ergebnisse/<name>/...     wie auf Kaggle (log.txt, verlauf.csv, bestes.json, checkpoint.npz ...)
Weil die Ergebnisse direkt im Volume liegen, setzt ein neu gestarteter Container (Modal darf Container verdraengen)
beim Checkpoint fort, und log.txt ist schon waehrend des Laufs lesbar.
"""
import modal

NODE = 'v22.11.0'
CPU = 2.0             # physische Kerne
SPEICHER = 4096       # MiB
STUNDEN_MAX = 23.0

app = modal.App('viria-training')
volume = modal.Volume.from_name('viria-training', create_if_missing=True)
bild = (modal.Image.debian_slim(python_version='3.12')
        .apt_install('curl', 'xz-utils')
        .run_commands(f'curl -fsSL https://nodejs.org/dist/{NODE}/node-{NODE}-linux-x64.tar.xz | tar -xJ -C /opt',
                      f'ln -s /opt/node-{NODE}-linux-x64/bin/node /usr/local/bin/node')
        .pip_install('numpy'))


@app.function(image=bild, volumes={'/vol': volume}, cpu=(CPU, CPU), memory=(SPEICHER, SPEICHER),
              timeout=24 * 3600, retries=2)
def lauf(name: str, stunden: float, argumente: list) -> int:
    import os
    import subprocess
    import sys
    import threading
    import zipfile

    volume.reload()
    paket = '/tmp/paket'
    with zipfile.ZipFile(f'/vol/pakete/{name}.zip') as z:
        z.extractall(paket)
    arbeit = '/tmp/arbeit'
    os.makedirs(arbeit, exist_ok=True)
    os.makedirs('/vol/ergebnisse', exist_ok=True)
    if not os.path.exists(f'{arbeit}/ergebnisse'):
        os.symlink('/vol/ergebnisse', f'{arbeit}/ergebnisse')    # Ergebnisse direkt ins Volume

    stop = threading.Event()

    def sichern():                                               # log.txt & Co. regelmaessig sichtbar machen
        while not stop.wait(120):
            try:
                volume.commit()
            except Exception as e:                               # noqa: BLE001 - nur Protokoll
                print('Volume-Commit fehlgeschlagen:', e, flush=True)

    threading.Thread(target=sichern, daemon=True).start()
    print('Rechner:', subprocess.run(['sh', '-c', "nproc; grep -m1 'model name' /proc/cpuinfo"],
                                     capture_output=True, text=True).stdout.replace('\n', ' '), flush=True)
    umgebung = dict(os.environ, KAGGLE_INPUT='/tmp/leer', KAGGLE_WORKING=arbeit)
    os.makedirs('/tmp/leer', exist_ok=True)
    r = subprocess.run([sys.executable, '-u', f'{paket}/kaggle_start.py', '--stunden', str(min(stunden, STUNDEN_MAX)),
                        *[str(x) for x in argumente]], env=umgebung)
    stop.set()
    volume.commit()
    return r.returncode
