"""Tempo des Lernens auf DIESER Maschine: numpy gegen PyTorch (CPU und, falls da, GPU), gleiche Daten.

Kaggle-Maschinen sind unterschiedlich schnell (gleiche Einstellungen: 24 bis 41 Lernschritte/s, 04.12.2026),
deshalb vergleicht nur ein Lauf auf derselben Maschine die Rechenkerne fair.
    python tempo_bench.py [--modell modelle_archiv/zyklus3a-champ03.json] [--sekunden 20]
Auf Kaggle: kaggle_lauf.py starten --skript tempo_bench.py (weitere Optionen werden ignoriert).
"""
import argparse
import os
import platform
import subprocess
import time

import numpy as np

from nn import MLP
from train_dqn import berechne_ziel


def cpu_name():
    try:
        with open('/proc/cpuinfo') as f:
            for z in f:
                if z.startswith('model name'):
                    return z.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or '?'


def daten(rng, B, n_in, n_akt, anzahl=30):
    aus = []
    for _ in range(anzahl):
        S = (rng.random((B, n_in)) < 0.3).astype(np.float32)
        S2 = (rng.random((B, n_in)) < 0.3).astype(np.float32)
        M2 = rng.random((B, n_akt)) < 0.4
        M2[:, 0] = True
        aus.append((S, rng.integers(0, n_akt, B), rng.normal(0, 0.3, B).astype(np.float32), S2, M2, rng.random(B) < 0.05))
    return aus


def messe(name, online, target, ziel, stapel, sekunden):
    for S, A, R, S2, M2, D in stapel[:5]:                       # aufwaermen
        online.trainiere_aktionen(S, A, ziel(online, target, R, S2, M2, D, 0.99))
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < sekunden:
        S, A, R, S2, M2, D = stapel[n % len(stapel)]
        online.trainiere_aktionen(S, A, ziel(online, target, R, S2, M2, D, 0.99))
        n += 1
    dauer = time.perf_counter() - t0
    X = stapel[0][0][:96]
    t1 = time.perf_counter()
    for _ in range(200):
        online.forward(X)
    wahl = (time.perf_counter() - t1) / 200
    print(f'{name:28s} {n / dauer:7.1f} Lernschritte/s   {1000 * dauer / n:6.2f} ms/Schritt   Zugwahl {1000 * wahl:5.2f} ms',
          flush=True)
    return n / dauer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--modell', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'modelle_archiv',
                                                    'zyklus3a-champ03.json'))
    p.add_argument('--sekunden', type=float, default=20)
    p.add_argument('--batch', type=int, default=256)
    a, _ = p.parse_known_args()
    if not os.path.exists(a.modell) and os.path.exists('start_modell.json'):
        a.modell = 'start_modell.json'
    print(f'CPU: {cpu_name()}, {os.cpu_count()} Kerne, OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS", "frei")}')
    try:
        print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=20).stdout.strip() or 'keine GPU')
    except (OSError, subprocess.SubprocessError):
        print('nvidia-smi nicht vorhanden')
    basis = MLP.aus_json(a.modell)
    print('Netz', basis.groessen, 'Batch', a.batch, flush=True)
    stapel = daten(np.random.default_rng(0), a.batch, basis.groessen[0], basis.groessen[-1])
    ergebnis = {}
    online, target = MLP(basis.groessen, lr=1e-4), MLP(basis.groessen)
    online.kopiere_von(basis)
    target.kopiere_von(basis)
    ergebnis['numpy'] = messe(f'numpy {np.__version__}', online, target, berechne_ziel, stapel, a.sekunden)
    try:
        import torch
        import nn_torch
    except ImportError as fehler:
        print('PyTorch fehlt:', fehler)
        return
    print(f'PyTorch {torch.__version__}, Threads {torch.get_num_threads()}, CUDA {torch.cuda.is_available()}')
    geraete = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for g in geraete:
        on, ta = nn_torch.TorchMLP.von(online, geraet=g), nn_torch.TorchMLP.von(target, geraet=g)
        ergebnis[g] = messe(f'torch {g}', on, ta, nn_torch.berechne_ziel, stapel, a.sekunden)
    for k, v in ergebnis.items():
        print(f'Faktor {k:6s} gegen numpy: {v / ergebnis["numpy"]:.2f}x')


if __name__ == '__main__':
    main()
