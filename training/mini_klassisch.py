"""Klassische RL-Verfahren auf Mini-Viria, gemessen an der exakten Loesung (Kapitel sec:klassisch der Ausarbeitung).

    python -E training/mini_klassisch.py [--schnell] [--prozesse 4]

  1. Politikiteration (exakt) im Vergleich zur Wertiteration
  2. Tabellarisch, alle mit gleichem Budget, gleicher Lernrate alpha_n = n^-0.6 und mehreren Seeds:
     Monte-Carlo-Kontrolle, SARSA, Expected SARSA, Q-Learning, SARSA(lambda) fuer mehrere lambda
  3. Erkunden: epsilon-gierig, Softmax (Boltzmann), optimistische Startwerte – jeweils mit Q-Learning
  4. Lineare Funktionsapproximation (semi-gradient Q-Learning) mit zwei Merkmalssaetzen
  5. Banditen: die Transitionszahl T als 20-armiger Bandit (epsilon-gierig, UCB1, UCB skaliert, Thompson)

Gemessen wird wie in mini_viria.py: gierige Politik der gelernten Q-Funktion, exakt bewertet -> V(Start) / V*.
Ausgabe: CSVs in ausarbeitung/daten/ (mini_pi.csv, mini_klassisch_kurven.csv, mini_klassisch_ende.csv, mini_bandit.csv).
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

import mini_viria as mv
from mini_viria import GAMMA, INDEX, L_ZIEL, N_A, N_S, Q_ANTI, START, ZUSTAENDE, legal, sackgasse

MASKEN = np.array([legal(s) for s in ZUSTAENDE])
_MODELL = {}


def modell(T):
    """(V*, Q*, modell) je Transitionszahl, einmal je Prozess berechnet."""
    if T not in _MODELL:
        V, Q, _, m = mv.wertiteration(T)
        _MODELL[T] = (V, Q, m)
    return _MODELL[T]


# ---------------------------------------------------------------- 1) Politikiteration
def politikiteration(T):
    _, mat = modell(T)[2]
    zeilen = np.arange(N_S)
    pol = np.array([int(np.flatnonzero(m)[0]) if m.any() else 0 for m in MASKEN])   # Start: erste erlaubte Aktion
    V = np.zeros(N_S)
    protokoll = []
    for it in range(1, 100):
        sweeps = 0                       # Politikbewertung: Bellman-Gleichung fuer feste Politik, iteriert
        while True:
            sweeps += 1
            V_neu = mat.q(V)[zeilen, pol]
            V_neu[~np.isfinite(V_neu)] = 0.0
            fertig = np.abs(V_neu - V).max() < 1e-10
            V = V_neu
            if fertig:
                break
        Q = mat.q(V)
        besser = Q.max(axis=1) > Q[zeilen, pol] + 1e-12     # nur bei echter Verbesserung wechseln
        protokoll.append(dict(iteration=it, v_start=round(float(V[INDEX[START]]), 6), geaendert=int(besser.sum()),
                              sweeps=sweeps))
        if not besser.any():
            return protokoll
        pol = np.where(besser, Q.argmax(axis=1), pol)
    raise RuntimeError('keine Konvergenz')


# ---------------------------------------------------------------- Simulation
def schritt(s, a, T, rng, wert):
    """Eine Runde; bei W20 = T (freie Wahl) nimmt der Agent die Option mit hoeherem geschaetztem Wert."""
    erg = mv.schritt(s, a, T, rng)
    if erg[0] != 'wahl':
        return erg
    o = erg[1]
    s2 = o[1] if o[1][3] >= L_ZIEL else max(o, key=wert)
    if s2[3] < L_ZIEL and s2[0] > 0 and rng.random() < Q_ANTI:
        s2 = (0,) + s2[1:]
    if s2[3] >= L_ZIEL:
        return 1.0, True, s2
    return 0.0, sackgasse(s2), s2


def politik_wahl(q, erlaubt, rng, erkunden, eps, tau):
    """Aktion aus Q-Werten der erlaubten Aktionen. Rueckgabe: (aktion, Wahrscheinlichkeiten ueber erlaubt).

    Achtung (05.12.2026): 'eps' und 'gierig' nehmen bei Gleichstand die ERSTE erlaubte Aktion (np.argmax), also
    Angriff mit 1 Virus – auf Mini-Viria zufaellig fast optimal. 'gierig_zufall' zeigt den Unterschied."""
    if erkunden == 'softmax':
        z = (q - q.max()) / tau
        p = np.exp(z)
        p /= p.sum()
    elif erkunden == 'gierig_zufall':         # gierig, Gleichstand zufaellig statt "erste erlaubte Aktion"
        p = (q == q.max()).astype(float)
        p /= p.sum()
    else:
        eps_ = eps if erkunden == 'eps' else 0.0
        p = np.full(len(q), eps_ / len(q))
        p[np.argmax(q)] += 1 - eps_
    return int(erlaubt[rng.choice(len(q), p=p)]), p


def bewerte(Q, T, ep):
    V_opt, Q_opt, m = modell(T)
    return mv.vergleiche(Q, Q_opt, V_opt, m, MASKEN, ep)


# ---------------------------------------------------------------- 2+3) tabellarisch
def tabellarisch(cfg):
    """cfg: methode (mc|sarsa|esarsa|q|sarsa_lambda), lam, erkunden (eps|softmax|gierig), eps, tau, q0, episoden, seed."""
    T, methode, lam = cfg['T'], cfg['methode'], cfg.get('lam', 0.0)
    erkunden, eps, tau, q0 = cfg.get('erkunden', 'eps'), cfg.get('eps', 0.1), cfg.get('tau', 0.01), cfg.get('q0', 0.0)
    rng = np.random.default_rng(cfg['seed'])
    Q = np.where(MASKEN, q0, 0.0)
    N = np.zeros((N_S, N_A))
    kurve = []

    def vmax(x):
        return 1 / GAMMA if x[3] >= L_ZIEL else 0.0 if sackgasse(x) else Q[INDEX[x]][MASKEN[INDEX[x]]].max()

    def waehle(k):
        erlaubt = np.flatnonzero(MASKEN[k])
        a, p = politik_wahl(Q[k, erlaubt], erlaubt, rng, erkunden, eps, tau)
        return a, erlaubt, p

    def lerne(k, a, ziel_wert, faktor=1.0):
        N[k, a] += 1
        Q[k, a] += faktor * N[k, a] ** -0.6 * (ziel_wert - Q[k, a])

    for ep in range(1, cfg['episoden'] + 1):
        s = START
        k = INDEX[s]
        a, _, _ = waehle(k)
        spur = {}                  # Eligibility Traces (SARSA(lambda)): (k, a) -> e
        verlauf = []               # Monte-Carlo: (k, a, r)
        for _ in range(500):
            r, fertig, s2 = schritt(s, a, T, rng, vmax)
            if not fertig:
                k2 = INDEX[s2]
                a2, erlaubt2, p2 = waehle(k2)
            if methode == 'mc':
                verlauf.append((k, a, r))
            else:
                if fertig:
                    folge = 0.0
                elif methode == 'q':
                    folge = Q[k2, erlaubt2].max()
                elif methode == 'esarsa':
                    folge = float(p2 @ Q[k2, erlaubt2])
                else:                                  # sarsa, sarsa_lambda
                    folge = Q[k2, a2]
                ziel = r + GAMMA * folge
                if methode == 'sarsa_lambda':
                    delta = ziel - Q[k, a]
                    spur[(k, a)] = 1.0                 # ersetzende Spur
                    N[k, a] += 1
                    for (kk, aa), e in list(spur.items()):
                        Q[kk, aa] += N[kk, aa] ** -0.6 * delta * e
                        e *= GAMMA * lam
                        if e < 1e-4:
                            del spur[(kk, aa)]
                        else:
                            spur[(kk, aa)] = e
                else:
                    lerne(k, a, ziel)
            if fertig:
                break
            s, k, a = s2, k2, a2
        if methode == 'mc':                            # jeder Besuch zaehlt (every-visit), Return rueckwaerts
            G = 0.0
            for kk, aa, r in reversed(verlauf):
                G = r + GAMMA * G
                lerne(kk, aa, G)
        if ep % cfg['bericht_alle'] == 0:
            kurve.append(bewerte(Q, T, ep))
    return cfg, kurve


# ---------------------------------------------------------------- 4) linear
def merkmale_linear(s, art):
    v, i, p, l = s
    if art == 'dqn8':           # genau die 8 Eingaben des Mini-DQN, plus Bias
        return np.concatenate([[v / 24, i / 4, p / 4, l / 8], [v >= 1, v >= 3, v >= 6, v >= 10], [1.0]]).astype(float)
    x = np.zeros(25 + 5 + 5 + 8 + 1)   # one-hot je Variable (keine Wechselwirkungen), plus Bias
    x[v] = x[25 + i] = x[30 + p] = x[35 + l] = x[-1] = 1.0
    return x


def linear(cfg):
    """Semi-gradient Q-Learning: Q(s,a) = w_a . x(s). Konstante Lernrate alpha / |x|^2."""
    T, art = cfg['T'], cfg['merkmale']
    rng = np.random.default_rng(cfg['seed'])
    X = np.array([merkmale_linear(s, art) for s in ZUSTAENDE])
    W = np.zeros((N_A, X.shape[1]))
    alpha = cfg.get('alpha', 0.05) / (X ** 2).sum(axis=1).max()
    kurve = []

    def q(k):
        return W @ X[k]

    def vmax(x):
        return 1 / GAMMA if x[3] >= L_ZIEL else 0.0 if sackgasse(x) else q(INDEX[x])[MASKEN[INDEX[x]]].max()

    for ep in range(1, cfg['episoden'] + 1):
        s = START
        for _ in range(500):
            k = INDEX[s]
            erlaubt = np.flatnonzero(MASKEN[k])
            a, _ = politik_wahl(q(k)[erlaubt], erlaubt, rng, 'eps', 0.1, None)
            r, fertig, s2 = schritt(s, a, T, rng, vmax)
            ziel = r + (0.0 if fertig else GAMMA * vmax(s2))
            W[a] += alpha * (ziel - q(k)[a]) * X[k]
            if fertig:
                break
            s = s2
        if ep % cfg['bericht_alle'] == 0:
            kurve.append(bewerte(X @ W.T, T, ep))
    return cfg, kurve


# ---------------------------------------------------------------- 5) Banditen
def partie(T, rng):
    """Eine Partie mit der optimalen Politik fuer T -> Return gamma^(Runden-1) bzw. 0."""
    V, Q, _ = modell(T)
    pol = np.argmax(np.where(MASKEN, Q, -np.inf), axis=1)
    s = START
    for t in range(500):
        r, fertig, s2 = schritt(s, int(pol[INDEX[s]]), T, rng, lambda x: V[INDEX[x]])
        if fertig:
            return r * GAMMA ** t
        s = s2
    return 0.0


def bandit(auftrag):
    """T als 20-armiger Bandit; jeder Zug = eine echt gespielte Partie. -> (name, kumulierter Regret, gut-Anteil)"""
    name, algo, c, mu, spiele, seed = auftrag
    rng = np.random.default_rng(seed)
    K = len(mu)
    gut = mu >= 0.98 * mu.max()
    n, summe, a_, b_ = np.zeros(K), np.zeros(K), np.ones(K), np.ones(K)
    regret, best = np.zeros(spiele), np.zeros(spiele)
    for t in range(spiele):
        if algo == 'eps':
            arm = rng.integers(K) if rng.random() < 0.1 or t < K else int(np.argmax(summe / np.maximum(n, 1)))
        elif algo == 'ucb':
            arm = t if t < K else int(np.argmax(summe / n + c * np.sqrt(2 * np.log(t) / n)))
        else:                                   # Thompson: Return r in [0,1] -> Bernoulli(r), Beta-Posterior
            arm = int(np.argmax(rng.beta(a_, b_)))
        r = partie(arm + 1, rng)
        n[arm] += 1
        summe[arm] += r
        erfolg = rng.random() < r
        a_[arm] += erfolg
        b_[arm] += 1 - erfolg
        regret[t] = mu.max() - mu[arm]
        best[t] = gut[arm]
    return name, np.cumsum(regret), best


def main(ordner, schnell, prozesse):
    t0 = time.time()
    tz = mv.wertiteration                       # nur fuer die Lesbarkeit unten
    werte = {T: tz(T, tol=1e-8)[0][INDEX[START]] for T in range(1, 21)}
    T = max(werte, key=werte.get)
    V_opt = werte[T]
    print(f'T* = {T}, V* = {V_opt:.4f}', flush=True)

    # 1) Politikiteration
    pi = politikiteration(T)
    mv.schreibe_csv(os.path.join(ordner, 'mini_pi.csv'), pi)
    print(f'Politikiteration: {len(pi)} Iterationen, {sum(z["sweeps"] for z in pi)} Bewertungs-Sweeps ({time.time() - t0:.0f}s)',
          flush=True)

    # 2-4) Lernverfahren, parallel
    ep = 3000 if schnell else 30000
    seeds = [0, 1] if schnell else [0, 1, 2]
    alle = max(ep // 30, 1)
    varianten = {
        'mc': dict(methode='mc'),
        'sarsa': dict(methode='sarsa'),
        'esarsa': dict(methode='esarsa'),
        'q': dict(methode='q'),
        'sl05': dict(methode='sarsa_lambda', lam=0.5),
        'sl08': dict(methode='sarsa_lambda', lam=0.8),
        'sl095': dict(methode='sarsa_lambda', lam=0.95),
        'q_soft': dict(methode='q', erkunden='softmax', tau=0.01),
        'q_soft2': dict(methode='q', erkunden='softmax', tau=0.002),
        'q_soft3': dict(methode='q', erkunden='softmax', tau=0.0005),
        'q_gierig': dict(methode='q', erkunden='gierig'),
        'q_gierig_zufall': dict(methode='q', erkunden='gierig_zufall'),
        'q_opt': dict(methode='q', erkunden='gierig', q0=1.0),
        'q_opt_eps': dict(methode='q', erkunden='eps', q0=1.0),
        'lin8': dict(merkmale='dqn8'),
        'lin1h': dict(merkmale='onehot'),
    }
    auftraege = [dict(v, name=n, T=T, episoden=ep, seed=sd, bericht_alle=alle) for n, v in varianten.items() for sd in seeds]
    with Pool(prozesse) as pool:
        ergebnisse = pool.map(_lauf, auftraege)
    kurven = {}
    for cfg, kurve in ergebnisse:
        kurven.setdefault(cfg['name'], []).append(kurve)
    zeilen = []
    for j in range(len(next(iter(kurven.values()))[0])):
        z = dict(episoden=next(iter(kurven.values()))[0][j]['episoden'])
        for n, ks in kurven.items():
            z[n] = round(float(np.mean([kk[j]['v_start'] for kk in ks])) / V_opt, 4)
        zeilen.append(z)
    mv.schreibe_csv(os.path.join(ordner, 'mini_klassisch_kurven.csv'), zeilen)
    ende = []
    for n, ks in kurven.items():
        p = [kk[-1]['v_start'] / V_opt for kk in ks]
        o = [kk[-1]['anteil_optimal'] for kk in ks]
        ende.append(dict(name=n, prozent=round(float(np.mean(p)), 4), min=round(float(min(p)), 4), max=round(float(max(p)), 4),
                         optimal=round(float(np.mean(o)), 4), seeds=len(ks)))
    mv.schreibe_csv(os.path.join(ordner, 'mini_klassisch_ende.csv'), ende)
    for z in ende:
        print(z, flush=True)
    print(f'Lernverfahren fertig ({time.time() - t0:.0f}s)', flush=True)

    # 5) Banditen: jede Ziehung ist eine echte Partie (Stichproben-Pools waeren ungenauer als die Abstaende der Arme)
    mu = np.array([werte[t] for t in range(1, 21)])
    spiele = 800 if schnell else 4000
    n_seeds = 4 if schnell else 12
    algos = [('eps', 'eps', 1.0), ('ucb1', 'ucb', 1.0), ('ucb_s', 'ucb', 0.15), ('thompson', 'ts', 1.0)]
    with Pool(prozesse) as pool:
        laeufe = pool.map(bandit, [(n, a, c, mu, spiele, sd) for n, a, c in algos for sd in range(n_seeds)])
    res = {n: (np.mean([x[1] for x in laeufe if x[0] == n], axis=0), np.mean([x[2] for x in laeufe if x[0] == n], axis=0))
           for n, _, _ in algos}
    schritt_ = max(spiele // 50, 1)
    zeilen = []
    for t in range(schritt_ - 1, spiele, schritt_):
        z = dict(spiele=t + 1)
        for name, (reg, best) in res.items():
            z[f'{name}_regret'] = round(float(reg[t]), 3)
            z[f'{name}_gut'] = round(float(best[max(0, t - schritt_ + 1):t + 1].mean()), 3)
        zeilen.append(z)
    mv.schreibe_csv(os.path.join(ordner, 'mini_bandit.csv'), zeilen)
    mv.schreibe_csv(os.path.join(ordner, 'mini_bandit_arme.csv'),
                    [dict(T=t, mu=round(werte[t], 5), relativ=round(werte[t] / V_opt, 4)) for t in range(1, 21)])
    for name, (reg, best) in res.items():
        print(f'Bandit {name}: Regret {reg[-1]:.2f}, gutes T in den letzten 10 %: {best[-spiele // 10:].mean():.2f} '
              f'(gesamt {best.mean():.2f})', flush=True)
    print(f'fertig ({time.time() - t0:.0f}s)')


def _lauf(cfg):
    return linear(cfg) if 'merkmale' in cfg else tabellarisch(cfg)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--schnell', action='store_true')
    p.add_argument('--prozesse', type=int, default=4)
    p.add_argument('--ordner', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ausarbeitung', 'daten'))
    a = p.parse_args()
    main(a.ordner, a.schnell, a.prozesse)
