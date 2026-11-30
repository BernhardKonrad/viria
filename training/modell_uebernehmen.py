"""Ein trainiertes Modell einer Spielvariante in der App zuordnen – ohne etwas zu verlieren.

    python training/modell_uebernehmen.py <modell.json> <variante>
    python training/modell_uebernehmen.py training/ergebnisse/kaggle/bestes.json minimal

Varianten: minimal, basis2011, original. Ziel: public/models/<variante>.json.
Das bisherige Modell dieser Variante wandert vorher nach training/modelle_archiv/ (mit Zeitstempel).
Trainingslaeufe selbst schreiben NIE direkt in die App – jeder Lauf bleibt in seinem eigenen Ordner.
"""
import json
import os
import shutil
import sys
from datetime import datetime

HIER = os.path.dirname(os.path.abspath(__file__))
APP_MODELLE = os.path.join(HIER, '..', 'public', 'models')
ARCHIV = os.path.join(HIER, 'modelle_archiv')
VARIANTEN = ['minimal', 'basis2011', 'original']


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in VARIANTEN:
        sys.exit(__doc__)
    quelle, variante = sys.argv[1], sys.argv[2]
    with open(quelle) as f:
        meta = json.load(f).get('meta', {})
    os.makedirs(APP_MODELLE, exist_ok=True)
    ziel = os.path.join(APP_MODELLE, f'{variante}.json')
    if os.path.exists(ziel):
        os.makedirs(ARCHIV, exist_ok=True)
        alt = os.path.join(ARCHIV, f'{variante}-{datetime.now():%Y%m%d-%H%M%S}.json')
        shutil.move(ziel, alt)
        print('bisheriges Modell archiviert:', alt)
    shutil.copyfile(quelle, ziel)
    print(f'{quelle} -> {ziel}')
    print('Meta:', json.dumps(meta, ensure_ascii=False))


if __name__ == '__main__':
    main()
