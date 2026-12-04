"""nn_torch.TorchMLP muss dieselben Zahlen liefern wie nn.MLP (float32-Rundung erlaubt).
    python nn_torch_test.py            (CPU; auf Kaggle mit GPU zusaetzlich cuda)"""
import numpy as np
import torch

import nn_torch
from nn import MLP
from train_dqn import berechne_ziel

rng = np.random.default_rng(0)
G = (229, 64, 64, 120)
B = 128


def daten():
    S = (rng.random((B, G[0])) < 0.3).astype(np.float16).astype(np.float32)
    S2 = (rng.random((B, G[0])) < 0.3).astype(np.float16).astype(np.float32)
    A = rng.integers(0, G[-1], B)
    R = rng.normal(0, 0.3, B).astype(np.float32)
    M2 = rng.random((B, G[-1])) < 0.4
    M2[:, 0] = True
    D = rng.random(B) < 0.05
    AE = np.where(rng.random(B) < 0.3, rng.integers(0, G[-1], B), -1)
    MS = rng.random((B, G[-1])) < 0.4
    MS[np.arange(B), np.maximum(AE, 0)] = True
    MS[np.arange(B), A] = True
    gew = np.where(rng.random(B) < 0.5, 0.7, 0.0).astype(np.float32)
    return S, A, R, S2, M2, D, AE, MS, gew


def pruefe(geraet):
    online = MLP(G, lr=3e-4, seed=1)
    online.W = [w + rng.normal(0, 0.05, w.shape).astype(np.float32) for w in online.W]   # nicht nur Nullen hinten
    target = MLP(G, seed=2)
    t_on, t_ta = nn_torch.TorchMLP.von(online, geraet=geraet), nn_torch.TorchMLP.von(target, geraet=geraet)
    kipp = [0]
    for schritt in range(40):
        S, A, R, S2, M2, D, AE, MS, gew = daten()
        Y = berechne_ziel(online, target, R, S2, M2, D, 0.97)
        Yt = nn_torch.berechne_ziel(t_on, t_ta, R, S2, M2, D, 0.97)
        # Ziel gleich, ausser wo zwei Zuege fast gleich bewertet sind (argmax kippt durch Rundung)
        Q2 = np.where(M2, online.forward(S2), -np.inf)
        oben = np.sort(Q2, axis=1)[:, -2:]
        knapp = (oben[:, 1] - oben[:, 0]) < 1e-4
        abw_ziel = np.abs(Y - Yt.cpu().numpy())
        assert abw_ziel[~knapp].max() < 1e-4, ('Ziel', schritt, abw_ziel[~knapp].max())
        kipp[0] += int((abw_ziel[knapp] > 1e-4).sum())
        if schritt % 2:
            l1, l2 = online.trainiere_aktionen(S, A, Y), t_on.trainiere_aktionen(S, A, Y)
        else:
            l1 = online.trainiere_mit_marge(S, A, Y, AE, MS, gewicht=gew)
            l2 = t_on.trainiere_mit_marge(S, A, Y, AE, MS, gewicht=gew)
        assert abs(l1 - l2) < 1e-4 * max(1, abs(l1)), ('Verlust', l1, l2)
        if schritt == 20:
            target.kopiere_von(online)
            t_ta.kopiere_von(t_on)
    abw = max(float(np.abs(x - y).max()) for x, y in zip(online.W + online.b + online.m + online.v,
                                                         t_on.W + t_on.b + t_on.m + t_on.v))
    assert abw < 1e-4, abw
    assert online.t == t_on.t
    X = daten()[0][:7]
    assert np.abs(online.forward(X) - t_on.forward(X)).max() < 1e-4
    # Rueckweg (Checkpoint / Export) und Zuweisung wie in lade_checkpoint
    zurueck = t_on.als_numpy()
    assert all(np.array_equal(x, y) for x, y in zip(zurueck.W, t_on.W))
    t_on.W = online.W
    assert all(np.array_equal(x, y) for x, y in zip(online.W, t_on.W))
    print(f'{geraet}: 40 Lernschritte gleich, max. Abweichung {abw:.1e} ({kipp[0]} Ziele durch Gleichstand gekippt)')


pruefe('cpu')
if torch.cuda.is_available():
    pruefe('cuda')
