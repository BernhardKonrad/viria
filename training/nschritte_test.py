"""Test fuer replay.NSchritte (n-step-Uebergaenge):  python nschritte_test.py"""
import numpy as np

from replay import NSchritte


class Puffer:
    def __init__(self):
        self.liste = []

    def add(self, s, a, r, s2, m2, done, ae=-1, m=None, ak=0):
        self.liste.append((int(s[0]), a, r, int(s2[0]), done, ae, ak))


def erwartet(phis, aktionen, ende, n, g, key):
    """Direkt aus der Definition: R_t = sum_{j<n} g^j r_{t+j}, Bootstrap s_{t+n} oder Spielende."""
    T = len(phis)
    r = [g * phis[t + 1] - phis[t] for t in range(T - 1)] + [ende - phis[-1]]
    aus = []
    for t in range(T):
        k = min(n, T - t)
        R = sum(g ** j * r[t + j] for j in range(k))
        fertig = t + n >= T
        aus.append((key * 1000 + t, aktionen[t], R, -1 if fertig else key * 1000 + t + n, fertig, t % 5, key))
    return aus


def lauf(n, g=0.97, seed=0):
    rng = np.random.default_rng(seed)
    pf = Puffer()
    ns = NSchritte(pf, n, g)
    spuren = {k: (rng.random(rng.integers(1, 9)), rng.normal()) for k in range(4)}   # Phi je Zug, Endbelohnung
    aktionen = {k: list(rng.integers(0, 50, len(p))) for k, (p, _) in spuren.items()}
    t = {k: 0 for k in spuren}
    leer = np.array([-1])
    while any(t[k] <= len(spuren[k][0]) for k in spuren):       # Sitze ziehen durcheinander
        k = int(rng.choice([k for k in spuren if t[k] <= len(spuren[k][0])]))
        phis, end = spuren[k]
        if t[k] < len(phis):
            ns.zug(k, np.array([k * 1000 + t[k]]), None, phis[t[k]], aktionen[k][t[k]], t[k] % 5, k)
        else:
            ns.ende(k, end, leer, None)
        t[k] += 1
    soll = sorted(x for k, (p, e) in spuren.items() for x in erwartet(list(p), aktionen[k], e, n, g, k))
    ist = sorted(pf.liste)
    assert len(soll) == len(ist), (len(soll), len(ist))
    for a, b in zip(soll, ist):
        assert a[:2] == b[:2] and a[3:] == b[3:], (a, b)
        assert abs(a[2] - b[2]) < 1e-12, (a, b)
    assert not ns.offen


for n in (1, 2, 3, 5, 10):
    for seed in range(50):
        lauf(n, seed=seed)
# Nur Shaping zwischendurch: R ist teleskopisch g^n Phi(s_n) - Phi(s)
pf = Puffer()
ns = NSchritte(pf, 3, 0.9)
phis = [0.1, 0.4, 0.2, 0.7, 0.5]
for t, p in enumerate(phis):
    ns.zug(0, np.array([t]), None, p, 0)
assert abs(pf.liste[0][2] - (0.9 ** 3 * phis[3] - phis[0])) < 1e-12
assert abs(pf.liste[1][2] - (0.9 ** 3 * phis[4] - phis[1])) < 1e-12
print('NSchritte: alle Tests bestanden')
