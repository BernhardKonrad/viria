"""Mini-Viria: eine stark vereinfachte Ein-Spieler-Variante, die man EXAKT loesen kann.

Sie behaelt den Kern-Konflikt von Viria – produktiv (Viren jetzt) gegen latent (Siegpunkte,
aber keine neuen Viren) – und wirft alles andere weg: keine Mitspieler, keine Karten, keine
dendritischen Zellen, keine Mutationspunkte. Damit ist es ein kleines MDP (5000 Zustaende),
an dem man Wertiteration, Q-Learning und DQN gegen die exakte Loesung pruefen kann –
genau wie die Q-Matrix bei TicTacToe.

Zustand  s = (v, i, p, l): Viren im Haus (0..24), infizierte, produktive, latente T-Zellen.
Start    (7, 1, 1, 0).  Ziel: l = 8 latente Zellen -> Belohnung 1.
Aktionen (jede Runde eine Phase, der Spieler ist immer Director, aber OHNE Director-Bonus):
  0..3  Angriff mit k = 1, 3, 6, 10 Viren: Erfolg bei W20 >= 13, 10, 6, 3 -> i+1. Die k Viren sind weg.
  4     Transition einer infizierten Zelle: W20 < T -> produktiv, > T -> latent, = T -> freie Wahl.
  5     Produktion einer produktiven Zelle: W20 -> 4..10 Viren (Tabelle vom Brett), Zelle stirbt.
Zufallsereignis nach jeder Runde: mit Wahrscheinlichkeit q = 1/20 Antikoerper-Reaktion, v -> 0.
Sackgasse: keine Viren und keine Zellen mehr -> Spiel verloren (Belohnung 0).
Diskont gamma = 0.95: V(Start) = E[gamma^Rundenzahl] – je schneller, desto besser.
"""
import argparse
import csv
import os
import time

import numpy as np

V_MAX, I_MAX, P_MAX, L_ZIEL = 24, 4, 4, 8
START = (7, 1, 1, 0)
GAMMA, Q_ANTI = 0.95, 1 / 20
ANGRIFF = [(1, 13), (3, 10), (6, 6), (10, 3)]
AKTIONEN = ['Angriff 1', 'Angriff 3', 'Angriff 6', 'Angriff 10', 'Transition', 'Produktion']
N_A = len(AKTIONEN)


def ertrag(w):
    return [0, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10][w]


ZUSTAENDE = [(v, i, p, l) for v in range(V_MAX + 1) for i in range(I_MAX + 1)
             for p in range(P_MAX + 1) for l in range(L_ZIEL)]
INDEX = {s: k for k, s in enumerate(ZUSTAENDE)}
N_S = len(ZUSTAENDE)
ZIEL, SACKGASSE = -1, -2          # Pseudo-Indizes fuer Endzustaende


def sackgasse(s):
    v, i, p, l = s
    return v == 0 and i == 0 and p == 0


def legal(s):
    v, i, p, l = s
    m = np.zeros(N_A, bool)
    for a, (k, _) in enumerate(ANGRIFF):
        m[a] = v >= k and i < I_MAX
    m[4] = i > 0
    m[5] = p > 0
    return m


def _ziel_index(s):
    v, i, p, l = s
    if l >= L_ZIEL:
        return ZIEL
    if sackgasse(s):
        return SACKGASSE
    return INDEX[(min(v, V_MAX), i, p, l)]


def _mit_antikoerper(s, prob):
    """Zufallsereignis nach der Aktion: mit q verliert man alle Viren im Haus."""
    v, i, p, l = s
    if l >= L_ZIEL or v == 0:
        return [(prob, _ziel_index(s))]
    return [(prob * (1 - Q_ANTI), _ziel_index(s)), (prob * Q_ANTI, _ziel_index((0, i, p, l)))]


def uebergaenge(s, a, T):
    """Liste (Wahrscheinlichkeit, Folgezustand) – exakt ueber alle 20 Wuerfelseiten.

    Bei W20 = T (freie Wahl) werden beide Moeglichkeiten zurueckgegeben, markiert mit
    'wahl': der Agent darf die bessere nehmen. Rueckgabe: (normale, wahl_paar oder None).
    """
    v, i, p, l = s
    out, wahl = [], None
    if a < 4:
        k, need = ANGRIFF[a]
        p_erf = sum(1 for w in range(1, 21) if w >= need) / 20
        out += _mit_antikoerper((v - k, i + 1, p, l), p_erf)
        out += _mit_antikoerper((v - k, i, p, l), 1 - p_erf)
    elif a == 4:
        prod = (v, i - 1, min(p + 1, P_MAX), l)
        lat = (v, i - 1, p, l + 1)
        n_prod = sum(1 for w in range(1, 21) if w < T)
        n_lat = sum(1 for w in range(1, 21) if w > T)
        if n_prod:
            out += _mit_antikoerper(prod, n_prod / 20)
        if n_lat:
            out += _mit_antikoerper(lat, n_lat / 20)
        if 1 <= T <= 20:
            wahl = (_mit_antikoerper(prod, 1 / 20), _mit_antikoerper(lat, 1 / 20))
    else:
        for w in range(1, 21):
            out += _mit_antikoerper((min(v + ertrag(w), V_MAX), i, p - 1, l), 1 / 20)
    return out, wahl


def baue_modell(T):
    return [[uebergaenge(s, a, T) if legal(s)[a] else None for a in range(N_A)] for s in ZUSTAENDE]


def wert(V, j):
    return 1.0 if j == ZIEL else 0.0 if j == SACKGASSE else GAMMA * V[j]


def q_aus_v(modell, V, s_idx, a):
    """Bellman: Q(s,a) = sum_s' P(s'|s,a) * [r + gamma V(s')]. Ziel: r = 1 und Ende."""
    eintrag = modell[s_idx][a]
    if eintrag is None:
        return -np.inf
    out, wahl = eintrag
    q = sum(pr * wert(V, j) for pr, j in out)
    if wahl:
        q += max(sum(pr * wert(V, j) for pr, j in w) for w in wahl)
    return q


class Matrizen:
    """Das Modell als flache numpy-Arrays: ein Bellman-Sweep ist dann ein paar bincount-Aufrufe.

    Zeile r = s*N_A + a.  Q[r] = sum ueber Ausgaenge prob * w(s')   (+ max ueber die Wahl bei W20 = T)
    w(s') = gamma*V(s') fuer normale Zustaende, 1 fuer ZIEL, 0 fuer SACKGASSE.
    """
    def __init__(self, modell):
        def leer():
            return [], [], []
        norm, w1, w2 = leer(), leer(), leer()
        self.maske = np.zeros(N_S * N_A, bool)
        for k in range(N_S):
            for a in range(N_A):
                e = modell[k][a]
                if e is None:
                    continue
                r = k * N_A + a
                self.maske[r] = True
                out, wahl = e
                for ziel, liste in ((norm, out),) + (((w1, wahl[0]), (w2, wahl[1])) if wahl else ()):
                    for pr, j in liste:
                        ziel[0].append(r)
                        ziel[1].append(N_S if j == ZIEL else N_S + 1 if j == SACKGASSE else j)
                        ziel[2].append(pr)
        self.teile = [tuple(np.array(x) for x in t) for t in (norm, w1, w2)]

    def q(self, V):
        w = np.concatenate([GAMMA * V, [1.0, 0.0]])
        n = N_S * N_A
        (r0, j0, p0), (r1, j1, p1), (r2, j2, p2) = self.teile
        Q = np.bincount(r0, p0 * w[j0], n) + np.maximum(np.bincount(r1, p1 * w[j1], n), np.bincount(r2, p2 * w[j2], n))
        return np.where(self.maske, Q, -np.inf).reshape(N_S, N_A)


def wertiteration(T, tol=1e-10, protokoll=None):
    """Exakte Loesung. Liefert V*, Q*, Anzahl Sweeps. protokoll: Liste fuer (sweep, max|dV|)."""
    modell = baue_modell(T)
    mat = Matrizen(modell)
    modell = (modell, mat)
    V = np.zeros(N_S)
    for sweep in range(1, 10_000):
        Q = mat.q(V)
        V_neu = Q.max(axis=1)
        V_neu[~np.isfinite(V_neu)] = 0.0       # Sackgassen-Zustaende (keine Aktion moeglich)
        delta = np.abs(V_neu - V).max()
        if protokoll is not None:
            protokoll.append((sweep, delta, V_neu[INDEX[START]]))
        V = V_neu
        if delta < tol:
            return V, Q, sweep, modell
    raise RuntimeError('keine Konvergenz')


def bewerte_politik(modell, politik, tol=1e-10):
    """Politik-Bewertung: V^pi fuer eine feste (deterministische) Politik."""
    _, mat = modell
    V = np.zeros(N_S)
    zeilen = np.arange(N_S)
    while True:
        V_neu = mat.q(V)[zeilen, politik]
        V_neu[~np.isfinite(V_neu)] = 0.0
        if np.abs(V_neu - V).max() < tol:
            return V_neu
        V = V_neu


# ---------------------------------------------------------------- Simulation (fuer Q-Learning)
def schritt(s, a, T, rng):
    """Eine echte Runde mit Wuerfeln. Liefert (r, fertig, s')."""
    v, i, p, l = s
    if a < 4:
        k, need = ANGRIFF[a]
        s2 = (v - k, i + 1, p, l) if rng.integers(1, 21) >= need else (v - k, i, p, l)
    elif a == 4:
        w = rng.integers(1, 21)
        s2 = (v, i - 1, min(p + 1, P_MAX), l) if w < T else (v, i - 1, p, l + 1) if w > T else None
        if s2 is None:   # freie Wahl -> wird vom Aufrufer entschieden (gierig nach Q)
            return 'wahl', ((v, i - 1, min(p + 1, P_MAX), l), (v, i - 1, p, l + 1))
    else:
        s2 = (min(v + ertrag(rng.integers(1, 21)), V_MAX), i, p - 1, l)
    if s2[3] < L_ZIEL and s2[0] > 0 and rng.random() < Q_ANTI:
        s2 = (0,) + s2[1:]
    if s2[3] >= L_ZIEL:
        return 1.0, True, s2
    if sackgasse(s2):
        return 0.0, True, s2
    return 0.0, False, s2


def q_learning(T, episoden=20000, eps=0.1, alpha_exp=0.6, seed=0, Q_opt=None, V_opt=None, modell=None,
               bericht_alle=500):
    """Tabellarisches Q-Learning: Q(s,a) <- Q(s,a) + alpha * (r + gamma max Q(s',.) - Q(s,a))."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_S, N_A))
    N = np.zeros((N_S, N_A))
    masken = np.array([legal(s) for s in ZUSTAENDE])
    kurve = []

    def max_q(s2, fertig):
        return 0.0 if fertig or sackgasse(s2) else Q[INDEX[s2]][masken[INDEX[s2]]].max()

    for ep in range(1, episoden + 1):
        s = START
        for _ in range(500):
            k = INDEX[s]
            erlaubt = np.flatnonzero(masken[k])
            a = int(rng.choice(erlaubt)) if rng.random() < eps else int(erlaubt[np.argmax(Q[k, erlaubt])])
            erg = schritt(s, a, T, rng)
            if erg[0] == 'wahl':
                # Gleichstand mit der Transitionszahl: nimm die Option mit hoeherem Wert
                optionen = erg[1]
                werte = [max_q(o, False) if o[3] < L_ZIEL else 1 / GAMMA for o in optionen]
                s2 = optionen[int(np.argmax(werte))]
                if s2[0] > 0 and rng.random() < Q_ANTI:
                    s2 = (0,) + s2[1:]
                fertig = s2[3] >= L_ZIEL or sackgasse(s2)
                r = 1.0 if s2[3] >= L_ZIEL else 0.0
            else:
                r, fertig, s2 = erg
            N[k, a] += 1
            alpha = 1 / N[k, a] ** alpha_exp
            ziel = r + (0 if fertig else GAMMA * max_q(s2, fertig))
            Q[k, a] += alpha * (ziel - Q[k, a])
            if fertig:
                break
            s = s2
        if Q_opt is not None and ep % bericht_alle == 0:
            kurve.append(vergleiche(Q, Q_opt, V_opt, modell, masken, ep))
    return Q, kurve


def vergleiche(Q, Q_opt, V_opt, modell, masken, ep):
    """Guete einer gelernten Q-Funktion: Wert der gierigen Politik und Anteil optimaler Zuege."""
    pol = np.array([int(np.flatnonzero(masken[k])[np.argmax(Q[k, masken[k]])]) if masken[k].any() else 0
                    for k in range(N_S)])
    V_pi = bewerte_politik(modell, pol)
    erreichbar = erreichbare_zustaende(modell, np.argmax(np.where(masken, Q_opt, -np.inf), axis=1))
    optimal = [abs(Q_opt[k, pol[k]] - V_opt[k]) < 1e-6 for k in erreichbar]
    return dict(episoden=ep, v_start=V_pi[INDEX[START]], v_opt=V_opt[INDEX[START]],
                anteil_optimal=float(np.mean(optimal)))


def erreichbare_zustaende(modell, politik):
    """Zustaende, die von START aus unter der Politik (plus Zufall) erreichbar sind."""
    liste, _ = modell
    gesehen, stapel = {INDEX[START]}, [INDEX[START]]
    while stapel:
        k = stapel.pop()
        out, wahl = liste[k][politik[k]]
        for _, j in out + (wahl[0] + wahl[1] if wahl else []):
            if j >= 0 and j not in gesehen:
                gesehen.add(j)
                stapel.append(j)
    return sorted(gesehen)


# ---------------------------------------------------------------- DQN auf Mini-Viria
def merkmale(states):
    S = np.array(states, np.float32)
    return np.concatenate([S / [V_MAX, I_MAX, P_MAX, L_ZIEL], (S[:, :1] >= [[1, 3, 6, 10]]).astype(np.float32)], axis=1)


def dqn(T, episoden=6000, seed=0, Q_opt=None, V_opt=None, modell=None, bericht_alle=250):
    """Double-DQN (wie train_dqn.py) auf Mini-Viria – Netz statt Tabelle."""
    from nn import MLP
    rng = np.random.default_rng(seed)
    masken = np.array([legal(s) for s in ZUSTAENDE])
    online, target = MLP((8, 64, 64, N_A), lr=1e-3, seed=seed), MLP((8, 64, 64, N_A), seed=seed)
    target.kopiere_von(online)
    S_, A_, R_, S2_, D_ = [], [], [], [], []
    alle = merkmale(ZUSTAENDE)
    kurve, schritte = [], 0
    for ep in range(1, episoden + 1):
        eps = max(0.05, 1 - ep / (0.5 * episoden))
        s = START
        for _ in range(500):
            k = INDEX[s]
            erlaubt = np.flatnonzero(masken[k])
            if rng.random() < eps:
                a = int(rng.choice(erlaubt))
            else:
                q = online.forward(alle[k:k + 1])[0]
                a = int(erlaubt[np.argmax(q[erlaubt])])
            erg = schritt(s, a, T, rng)
            if erg[0] == 'wahl':
                o = erg[1]
                s2 = o[1] if o[1][3] >= L_ZIEL else o[int(rng.integers(2))]
                r, fertig = (1.0, True) if s2[3] >= L_ZIEL else (0.0, sackgasse(s2))
            else:
                r, fertig, s2 = erg
            S_.append(s); A_.append(a); R_.append(r); S2_.append(s2 if not fertig else START); D_.append(fertig)
            if len(S_) > 1000:
                idx = rng.integers(0, len(S_), 64)
                Sb, S2b = merkmale([S_[j] for j in idx]), [S2_[j] for j in idx]
                M2 = np.array([legal(x) if x[3] < L_ZIEL else np.ones(N_A, bool) for x in S2b])
                X2 = merkmale(S2b)
                a_st = np.where(M2, online.forward(X2), -np.inf).argmax(axis=1)
                v2 = target.forward(X2)[np.arange(64), a_st]
                Dn = np.array([D_[j] for j in idx], np.float32)
                Y = np.array([R_[j] for j in idx], np.float32) + GAMMA * (1 - Dn) * v2
                online.trainiere_aktionen(Sb, np.array([A_[j] for j in idx]), Y)
                schritte += 1
                if schritte % 500 == 0:
                    target.kopiere_von(online)
            if fertig:
                break
            s = s2
        if Q_opt is not None and ep % bericht_alle == 0:
            Qn = online.forward(alle)
            kurve.append(vergleiche(Qn, Q_opt, V_opt, modell, masken, ep))
    return online, kurve


# ---------------------------------------------------------------- Experimente -> CSV fuer LaTeX
def schreibe_csv(pfad, zeilen):
    os.makedirs(os.path.dirname(pfad), exist_ok=True)
    with open(pfad, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0].keys()), delimiter=' ')
        w.writeheader()
        w.writerows(zeilen)


def main(ordner, schnell=False):
    t0 = time.time()
    # 1) Welche Transitionszahl ist optimal?
    tz = []
    beste = None
    for T in range(1, 21):
        V, Q, sweeps, modell = wertiteration(T, tol=1e-8)
        v0 = V[INDEX[START]]
        runden = np.log(v0) / np.log(GAMMA)
        tz.append(dict(T=T, v_start=round(v0, 5), runden_aequiv=round(runden, 2), sweeps=sweeps))
        if beste is None or v0 > beste[1]:
            beste = (T, v0)
    schreibe_csv(os.path.join(ordner, 'mini_transitionszahl.csv'), tz)
    T = beste[0]
    print(f'beste Transitionszahl T={T}, V*(Start)={beste[1]:.4f}  ({time.time() - t0:.0f}s)')

    # 2) Wertiteration im Detail fuer das beste T
    prot = []
    V, Q, sweeps, modell = wertiteration(T, protokoll=prot)
    schreibe_csv(os.path.join(ordner, 'mini_wertiteration.csv'),
                 [dict(sweep=s, delta=f'{d:.3e}', v_start=round(v, 6)) for s, d, v in prot])
    masken = np.array([legal(s) for s in ZUSTAENDE])
    pol = np.argmax(np.where(masken, Q, -np.inf), axis=1)
    # optimale Politik als Karte: l = 1 bzw. 3, Achsen v und (i, p)
    karte = []
    for l in (1, 3):
        for v in range(V_MAX + 1):
            for i in range(I_MAX + 1):
                for p in range(P_MAX + 1):
                    k = INDEX[(v, i, p, l)]
                    karte.append(dict(l=l, v=v, i=i, p=p, ip=i * (P_MAX + 1) + p, aktion=int(pol[k]),
                                      wert=round(V[k], 4)))
    schreibe_csv(os.path.join(ordner, 'mini_politik.csv'), karte)
    # einfache Vergleichs-Strategien
    def regel(name, f):
        pi = np.array([f(s, masken[k]) for k, s in enumerate(ZUSTAENDE)])
        return dict(strategie=name, v_start=round(bewerte_politik(modell, pi)[INDEX[START]], 4))
    def erste(m, reihenfolge):
        return next((a for a in reihenfolge if m[a]), 0)
    vergleich = [
        dict(strategie='optimal', v_start=round(V[INDEX[START]], 4)),
        regel('zufaellig-fest', lambda s, m: int(np.flatnonzero(m)[hash(s) % m.sum()]) if m.any() else 0),
        regel('immer-angreifen', lambda s, m: erste(m, [1, 0, 2, 3, 4, 5])),
        regel('erst-transition', lambda s, m: erste(m, [4, 5, 1, 0, 2, 3])),
        regel('erst-produktion', lambda s, m: erste(m, [5, 4, 1, 0, 2, 3])),
    ]
    schreibe_csv(os.path.join(ordner, 'mini_vergleich.csv'), vergleich)
    print('Vergleich:', vergleich)

    # 3) Q-Learning und DQN gegen die exakte Loesung
    ep_q = 4000 if schnell else 30000
    _, kurve_q = q_learning(T, episoden=ep_q, Q_opt=Q, V_opt=V, modell=modell, bericht_alle=max(ep_q // 30, 1))
    schreibe_csv(os.path.join(ordner, 'mini_qlearning.csv'), [{k: (round(x, 5) if isinstance(x, float) else x) for k, x in z.items()} for z in kurve_q])
    print('Q-Learning:', kurve_q[-1], f'({time.time() - t0:.0f}s)')
    ep_d = 600 if schnell else 6000
    _, kurve_d = dqn(T, episoden=ep_d, Q_opt=Q, V_opt=V, modell=modell, bericht_alle=max(ep_d // 24, 1))
    schreibe_csv(os.path.join(ordner, 'mini_dqn.csv'), [{k: (round(x, 5) if isinstance(x, float) else x) for k, x in z.items()} for z in kurve_d])
    print('DQN:', kurve_d[-1], f'({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--schnell', action='store_true')
    p.add_argument('--ordner', default=os.path.join(os.path.dirname(__file__), '..', 'ausarbeitung', 'daten'))
    a = p.parse_args()
    main(a.ordner, a.schnell)
