"""Messungen fuer die Kapitel "Zufall", "Mehr als zwei" und "Verdeckte Information" der Ausarbeitung (05.12.2026).

    python -E training/spiel_analyse.py glueck   [--spiele 400]    # Champion gegen Zufallsspieler und Regel-Bot
    python -E training/spiel_analyse.py sitze    [--spiele 1200]   # alle Sitze = Champion: Vorteil je Platz
    python -E training/spiel_analyse.py feld     [--spiele 2400]   # Champion in gemischten Feldern (Regel-Bot / Champion)
    python -E training/spiel_analyse.py verdeckt [--spiele 600]    # Wie gut sieht man das Haus der anderen?
    python -E training/spiel_analyse.py blind    [--spiele 800]    # Champion ohne Gegner-Haeuser gegen normale Champions
    python -E training/spiel_analyse.py alle

Ausgabe: CSVs in ausarbeitung/daten/ (spiel_glueck.csv, spiel_sitze.csv, spiel_feld.csv, spiel_verdeckt.csv).
Partien wie in bewerte_modell.miss: jede Bahn spielt genau k Partien (unverzerrt), Netze gierig.
"""
import argparse
import csv
import json
import math
import os
import subprocess
from collections import Counter, defaultdict

import numpy as np

from bewerte_modell import miss
from nn import MLP
from train_dqn import maskiere
from viria_env import MehrereProzesse

HIER = os.path.dirname(os.path.abspath(__file__))
DATEN = os.path.join(HIER, '..', 'ausarbeitung', 'daten')
CHAMP = os.path.join(HIER, 'modelle_archiv', 'zyklus3a-champ03.json')


def schreibe(name, zeilen):
    with open(os.path.join(DATEN, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0].keys()), delimiter=' ')
        w.writeheader()
        w.writerows(zeilen)
    print('geschrieben:', name, flush=True)


KONTEXT, BLOCK = 28, 32          # Lage im Beobachtungsvektor (src/engine/rl.ts observe): 28 Kontextmerkmale, je Spieler 32


def haus_aus_obs(X, k):
    """Haus des k-ten Gegners, ausgerechnet aus Sichtbarem: 35 Steine minus Vorrat minus alles auf dem Brett.
    (Gleiche Summe wie supply() in engine.ts; trifft in 98-99,9 % der Faelle exakt, gemessen 05.12.2026.)"""
    b = KONTEXT + BLOCK * k
    brett = (X[:, b + 3] + X[:, b + 4]) * 10 + (X[:, b + 5] + X[:, b + 6] + X[:, b + 7] + X[:, b + 8]) * 5         + (X[:, b + 9] + X[:, b + 10] + X[:, b + 11] + X[:, b + 12]) * 2         + 3 * X[:, b + 27] + 5 * X[:, b + 28] + 7 * X[:, b + 29] + 3 * X[:, b + 30]
    return 35 - 35 * X[:, b + 21] - brett, brett


def verblende(X, annahme):
    """Vorrat der Gegner so setzen, dass das daraus berechnete Haus immer `annahme` ist (Haus 'unsichtbar')."""
    X = X.copy()
    for k in (1, 2, 3):
        b = KONTEXT + BLOCK * k
        da = X[:, b] == 1
        _, brett = haus_aus_obs(X, k)
        X[da, b + 21] = np.clip(35 - brett[da] - annahme, 0, 35) / 35
    return X


def spiele_alle(netz, n, spiele, lerner, pool, prozesse=4, seed=4242, blind=None):
    """Spielt Partien; das Netz entscheidet fuer alle Lerner-Sitze (gierig). -> Liste der 'ended'-Eintraege."""
    k = max(1, math.ceil(spiele / (prozesse * 32)))
    envs = max(1, math.ceil(spiele / (prozesse * k)))
    env = MehrereProzesse(prozesse, envs, spieler=n, seed=seed + n, lerner=lerner, stufe=2, pool=pool)
    anfragen, _ = env.reset()
    gezaehlt, fertig = [0] * (prozesse * envs), []
    while min(gezaehlt) < k:
        X = np.stack([q['obs'] for q in anfragen])
        if blind is not None:
            X = verblende(X, blind)
        M = np.stack([q['mask'] for q in anfragen])
        anfragen, beendet = env.step(maskiere(netz.forward(X), M).argmax(axis=1))
        for e in beendet:
            if gezaehlt[e['env']] < k:
                gezaehlt[e['env']] += 1
                fertig.append(e)
    env.close()
    return fertig


def pm(q, n):
    return 1.96 * math.sqrt(max(q * (1 - q), 1e-12) / max(n, 1))


# ---------------------------------------------------------------- Zufall: Wie viel ist Glueck?
def glueck(a):
    netz = MLP.aus_json(CHAMP)
    zeilen = []
    for gegner in ('zufall', 'regel'):
        for n in (2, 3, 4):
            q, p, runden = miss(netz, n, a.spiele, gegner, 'original', prozesse=a.prozesse, seed=991)
            zeilen.append(dict(gegner=gegner, spieler=n, quote=round(q, 4), pm=round(p, 4), runden=round(runden, 1)))
            print(zeilen[-1], flush=True)
    schreibe('spiel_glueck.csv', zeilen)


# ---------------------------------------------------------------- Zufall: Wuerfelglueck bei gleich starken Spielern
def lade_node(skript, *args):
    mjs = os.path.join(HIER, 'build', skript + '.mjs')
    if not os.path.exists(mjs):
        subprocess.run(['npx', 'esbuild', os.path.join(HIER, skript + '.ts'), '--bundle', '--platform=node',
                        '--format=esm', f'--outfile={mjs}'], check=True, shell=os.name == 'nt')
    r = subprocess.run(['node', mjs, *map(str, args)], capture_output=True, text=True, check=True)
    return [json.loads(z) for z in r.stdout.splitlines() if z]


def wuerfel(a):
    """Lauter Regel-Bots (gleich stark): Siegquote nach Rang des Wuerfelgluecks in der Partie (1 = gluecklichster)."""
    zeilen = []
    for n in (2, 3, 4):
        ps = [z for z in lade_node('glueck_daten', a.spiele, n, 60 + n) if z['sieger'] >= 0]
        m = len(ps)
        siege = Counter()
        for z in ps:
            rang = sorted(range(n), key=lambda i: -z['glueck'][i])        # bei Gleichstand: niedrigerer Sitz zuerst
            siege[rang.index(z['sieger']) + 1] += 1
        for r in range(1, n + 1):
            q = siege[r] / m
            zeilen.append(dict(spieler=n, rang=r, quote=round(q, 4), pm=round(pm(q, m), 4), partien=m))
            print(zeilen[-1], flush=True)
        wuerfe = np.mean([sum(z['wuerfe']) / n for z in ps])
        print(f'  {n} Spieler: im Mittel {wuerfe:.1f} gewertete Wuerfe je Spieler und Partie', flush=True)
    schreibe('spiel_wuerfel.csv', zeilen)


# ---------------------------------------------------------------- Zufall in Mini-Viria, exakt
def mini(a):
    """Exakte Verteilung der Rundenzahl bis zum Ziel (Mini-Viria, T*) fuer die optimale Strategie und die Faustregel
    "erste erlaubte Aktion", dazu ein exaktes Wettrennen zweier unabhaengiger Partien."""
    import mini_viria as mv
    T = 5
    V, Q, _, (liste, mat) = mv.wertiteration(T)
    masken = np.array([mv.legal(z) for z in mv.ZUSTAENDE])
    opt = np.argmax(np.where(masken, Q, -np.inf), axis=1)
    faust = np.array([int(np.flatnonzero(m)[0]) if m.any() else 0 for m in masken])
    NS = mv.N_S

    def verteilung(pol, runden=400):
        Vp = mv.bewerte_politik((liste, mat), pol)
        w = np.concatenate([mv.GAMMA * Vp, [1.0, 0.0]])
        zeilen_ok = np.zeros(NS * mv.N_A, bool)
        zeilen_ok[np.arange(NS) * mv.N_A + pol] = True
        (r0, j0, p0), (r1, j1, p1), (r2, j2, p2) = mat.teile
        # freie Wahl (W20 = T): die Option mit dem hoeheren Wert unter dieser Politik
        n = NS * mv.N_A
        nimm1 = np.bincount(r1, p1 * w[j1], n) >= np.bincount(r2, p2 * w[j2], n)
        a1, a2 = nimm1[r1], ~nimm1[r2]            # welche Eintraege der beiden Wahl-Optionen gelten
        teile = [(r0, j0, p0), (r1[a1], j1[a1], p1[a1]), (r2[a2], j2[a2], p2[a2])]
        von, nach, pr = [], [], []
        for r, j, p_ in teile:
            ok = zeilen_ok[r]
            von.append(r[ok] // mv.N_A); nach.append(j[ok]); pr.append(p_[ok])
        von, nach, pr = map(np.concatenate, (von, nach, pr))
        d = np.zeros(NS + 2)
        d[mv.INDEX[mv.START]] = 1.0
        f = []
        for _ in range(runden):
            neu = np.bincount(nach, d[von] * pr, NS + 2)
            neu[NS + 1] += d[NS + 1]                 # Sackgasse bleibt Sackgasse
            f.append(neu[NS])                        # in dieser Runde am Ziel angekommen
            neu[NS] = 0.0
            d = neu
        f = np.array(f)
        pruef = float(np.sum(f * mv.GAMMA ** np.arange(runden)))
        return f, d[NS + 1], pruef, float(Vp[mv.INDEX[mv.START]])

    fo, so, po, vo = verteilung(opt)
    ff, sf, pf, vf = verteilung(faust)
    print(f'Pruefung: sum f(t) gamma^(t-1) = {po:.6f} vs V* = {vo:.6f};  Faustregel {pf:.6f} vs {vf:.6f}', flush=True)
    t = np.arange(1, len(fo) + 1)
    zeilen = [dict(runde=int(r), opt=round(float(x), 6), faust=round(float(y), 6), opt_cdf=round(float(cx), 5),
                   faust_cdf=round(float(cy), 5)) for r, x, y, cx, cy in zip(t, fo, ff, np.cumsum(fo), np.cumsum(ff)) if r <= 150]
    schreibe('mini_zufall_verteilung.csv', zeilen)
    # Wettrennen: wer zuerst ankommt (unabhaengige Partien); nie angekommen = unendlich
    Fo, Ff = np.cumsum(fo), np.cumsum(ff)
    opt_vorn = float(np.sum(fo * (1 - Ff)))           # optimal kommt in Runde t an, Faustregel bis t noch nicht
    faust_vorn = float(np.sum(ff * (1 - Fo)))
    gleich = float(np.sum(fo * ff))
    mittel = lambda f: float(np.sum(np.arange(1, len(f) + 1) * f) / f.sum())
    zeilen = [dict(groesse=k, wert=round(v, 5)) for k, v in [
        ('opt_ziel', fo.sum()), ('faust_ziel', ff.sum()), ('opt_mittel', mittel(fo)), ('faust_mittel', mittel(ff)),
        ('opt_median', int(np.searchsorted(Fo, 0.5 * fo.sum()) + 1)), ('faust_median', int(np.searchsorted(Ff, 0.5 * ff.sum()) + 1)),
        ('opt_vorn', opt_vorn), ('faust_vorn', faust_vorn), ('gleich', gleich), ('opt_v', vo), ('faust_v', vf),
        ('opt_ueber80', float(fo[80:].sum() / fo.sum()))]]
    for z in zeilen:
        print(z, flush=True)
    schreibe('mini_zufall_rennen.csv', zeilen)


# ---------------------------------------------------------------- Mehrspieler: Sitzvorteil
def sitze(a):
    netz = MLP.aus_json(CHAMP)
    zeilen = []
    for n in (2, 3, 4):
        fertig = spiele_alle(netz, n, a.spiele, 'all', None, a.prozesse)
        gez = len(fertig)
        ohne = sum(e['winner'] < 0 for e in fertig)
        c = Counter(e['winner'] for e in fertig if e['winner'] >= 0)
        runden = np.mean([e['rounds'] for e in fertig])
        for platz in range(n):
            q = c[platz] / gez
            zeilen.append(dict(spieler=n, platz=platz + 1, quote=round(q, 4), pm=round(pm(q, gez), 4), partien=gez,
                               ohne_sieger=round(ohne / gez, 4), runden=round(float(runden), 1)))
            print(zeilen[-1], flush=True)
    schreibe('spiel_sitze.csv', zeilen)


# ---------------------------------------------------------------- Mehrspieler: Wer sitzt mit am Tisch?
def feld(a):
    """Champion (ausgeloster Sitz) gegen Gegner, die je Sitz zufaellig Regel-Bot oder eine Kopie des Champions sind.
    Ausgewertet nach der Zahl der Champion-Kopien unter den Gegnern."""
    netz = MLP.aus_json(CHAMP)
    zeilen = []
    for n in (3, 4):
        fertig = spiele_alle(netz, n, a.spiele, 'zufall1', [('regel', 1), (CHAMP, 1)], a.prozesse, seed=5150)
        gruppen = defaultdict(list)
        for e in fertig:
            gruppen[sum(g not in ('lerner', 'regel') for g in e['gegner'])].append(e)
        for kopien in sorted(gruppen):
            es = gruppen[kopien]
            m = len(es)
            q = sum(e['winner'] in e['lerner'] for e in es) / m
            # Wer gewinnt, wenn der Champion verliert? Siegquote JE Regel-Bot bzw. JE Champion-Kopie unter den Gegnern
            regel_siege = sum(e['winner'] >= 0 and e['gegner'][e['winner']] == 'regel' for e in es)
            kopie_siege = sum(e['winner'] >= 0 and e['gegner'][e['winner']] not in ('lerner', 'regel') for e in es)
            n_regel = (n - 1 - kopien) * m
            n_kopie = kopien * m
            zeilen.append(dict(spieler=n, kopien=kopien, partien=m, quote=round(q, 4), pm=round(pm(q, m), 4),
                               je_regel=round(regel_siege / n_regel, 4) if n_regel else '',
                               je_kopie=round(kopie_siege / n_kopie, 4) if n_kopie else '',
                               ohne_sieger=round(sum(e['winner'] < 0 for e in es) / m, 4)))
            print(zeilen[-1], flush=True)
    schreibe('spiel_feld.csv', zeilen)


# ---------------------------------------------------------------- Verdeckte Information
def blind(a):
    """Wert der (eigentlich verdeckten) Haeuser: derselbe Champion, einmal mit, einmal ohne Gegner-Haeuser,
    jeweils als ausgeloster Sitz gegen normale Champions. Ohne Nutzen der Haeuser waeren beide bei 1/n."""
    netz = MLP.aus_json(CHAMP)
    zeilen = []
    for n in (2, 3, 4):
        for name, annahme in (('sehend', None), ('blind', 3.0)):
            es = spiele_alle(netz, n, a.spiele, 'zufall1', [(CHAMP, 1)], a.prozesse, seed=777, blind=annahme)
            q = sum(e['winner'] in e['lerner'] for e in es) / len(es)
            zeilen.append(dict(spieler=n, variante=name, quote=round(q, 4), pm=round(pm(q, len(es)), 4), partien=len(es),
                               runden=round(float(np.mean([e['rounds'] for e in es])), 1)))
            print(zeilen[-1], flush=True)
    schreibe('spiel_blind.csv', zeilen)


def lade_verdeckt(spieler, spiele, seed, jede=3):
    mjs = os.path.join(HIER, 'build', 'verdeckt_daten.mjs')
    if not os.path.exists(mjs):
        subprocess.run(['npx', 'esbuild', os.path.join(HIER, 'verdeckt_daten.ts'), '--bundle', '--platform=node',
                        '--format=esm', f'--outfile={mjs}'], check=True, shell=os.name == 'nt')
    r = subprocess.run(['node', mjs, str(spiele), str(spieler), str(jede), str(seed)], capture_output=True, text=True, check=True)
    return [json.loads(z) for z in r.stdout.splitlines() if z]


def r2(y, p):
    return 1 - np.mean((y - p) ** 2) / np.var(y)


def ridge(Xa, ya, Xb, lam=1.0):
    Xa1 = np.hstack([Xa, np.ones((len(Xa), 1))])
    Xb1 = np.hstack([Xb, np.ones((len(Xb), 1))])
    w = np.linalg.solve(Xa1.T @ Xa1 + lam * np.eye(Xa1.shape[1]), Xa1.T @ ya)
    return Xb1 @ w


def mlp_vorhersage(Xa, ya, Xb, epochen=60, seed=0):
    import torch
    torch.manual_seed(seed)
    netz = torch.nn.Sequential(torch.nn.Linear(Xa.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                               torch.nn.ReLU(), torch.nn.Linear(128, 1))
    opt = torch.optim.Adam(netz.parameters(), lr=1e-3, weight_decay=1e-5)
    X = torch.tensor(Xa, dtype=torch.float32)
    y = torch.tensor(ya, dtype=torch.float32)[:, None]
    for _ in range(epochen):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            j = perm[i:i + 256]
            opt.zero_grad()
            torch.nn.functional.mse_loss(netz(X[j]), y[j]).backward()
            opt.step()
    with torch.no_grad():
        return netz(torch.tensor(Xb, dtype=torch.float32)).numpy()[:, 0]


def verdeckt(a):
    zeilen = []
    for n in (2, 3, 4):
        daten = lade_verdeckt(n, a.spiele, seed=31 + n)
        X = np.array([d['obs'] for d in daten], np.float32)
        Y = np.array([d['haeuser'][0] for d in daten], np.float32)     # Haus des naechsten Gegners
        runde = np.array([d['runde'] for d in daten], np.float32)
        g = np.array([d['g'] for d in daten])
        test = g % 5 == 0                                              # nach Partien getrennt: 20 % Test
        bieten = np.array([d['art'] == 'transmission' for d in daten])
        erg = dict(spieler=n, zeilen=len(daten), mittel=round(float(Y.mean()), 2), sd=round(float(Y.std()), 2),
                   null_frac=round(float((Y == 0).mean()), 3))
        # nur die Runde (Zeitpunkt) als Merkmal: one-hot der Runde
        R = np.eye(51, dtype=np.float32)[np.minimum(runde, 50).astype(int)]
        erg['r2_runde'] = round(float(r2(Y[test], ridge(R[~test], Y[~test], R[test]))), 3)
        erg['r2_linear'] = round(float(r2(Y[test], ridge(X[~test], Y[~test], X[test]))), 3)
        erg['exakt'] = round(float(np.mean(np.round(haus_aus_obs(X, 1)[0]) == Y)), 4)   # Formel, ohne Lernen
        p = mlp_vorhersage(X[~test], Y[~test], X[test])
        erg['r2_netz'] = round(float(r2(Y[test], p)), 3)
        erg['fehler_netz'] = round(float(np.mean(np.abs(Y[test] - p))), 2)
        erg['fehler_mittel'] = round(float(np.mean(np.abs(Y[test] - Y[~test].mean()))), 2)
        tb = test & bieten
        erg['bieten_n'] = int(tb.sum())
        erg['r2_netz_bieten'] = round(float(r2(Y[tb], p[bieten[test]])), 3) if tb.sum() > 50 else ''
        zeilen.append(erg)
        print(erg, flush=True)
    schreibe('spiel_verdeckt.csv', zeilen)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('was', choices=['glueck', 'wuerfel', 'mini', 'sitze', 'feld', 'verdeckt', 'blind', 'alle'])
    p.add_argument('--spiele', type=int, default=None)
    p.add_argument('--prozesse', type=int, default=4)
    a = p.parse_args()
    standard = dict(glueck=400, wuerfel=4000, mini=0, sitze=1200, feld=2400, verdeckt=600, blind=800)
    for was in (['mini', 'wuerfel', 'verdeckt', 'blind', 'glueck', 'sitze', 'feld'] if a.was == 'alle' else [a.was]):
        a2 = argparse.Namespace(**vars(a))
        a2.spiele = a.spiele or standard[was]
        globals()[was](a2)
