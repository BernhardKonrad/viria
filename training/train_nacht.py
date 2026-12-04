"""Viria-Training fuer lange Laeufe (z.B. ueber Nacht).

    python train_nacht.py --stunden 8

Gegenueber train_dqn.py (die kurze, gut lesbare Lehr-Version):
  * mehrere Node-Prozesse parallel (--prozesse), Python trainiert WAEHREND Node rechnet
  * Zeitlimit (--stunden), verhindert Standby solange es laeuft (Windows)
  * Checkpoint bei jeder Bewertung; Neustart setzt automatisch fort (Strg+C ist sicher)
  * Bewertung mit mehr Partien und fuer 2, 3 und 4 Spieler
  * bestes Modell -> public/models/viria-dqn.json (fuer die App) und in den Lauf-Ordner

Ergebnisse: training/ergebnisse/<name>/  (verlauf.csv, log.txt, checkpoint.npz, bestes.json)
"""
import argparse
import csv
import ctypes
import json
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timedelta

import numpy as np

from nn import MLP
from replay import NSchritte, ReplayBuffer
from train_dqn import berechne_ziel, maskiere
from tempo_bench import cpu_name
from viria_env import MehrereProzesse

HIER = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- Hilfsfunktionen
def wach_bleiben(an=True):
    """Windows: Standby verhindern, solange das Training laeuft (Bildschirm darf aus)."""
    if os.name != 'nt':
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if an else 0))


class Protokoll:
    def __init__(self, pfad):
        self.f = open(pfad, 'a', encoding='utf-8')

    def __call__(self, text):
        zeile = f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}'
        print(zeile, flush=True)
        self.f.write(zeile + '\n')
        self.f.flush()


def speichere_checkpoint(pfad, online, target, stand):
    arrays = {}
    for name, netz in (('o', online), ('t', target)):
        for i, (w, b) in enumerate(zip(netz.W, netz.b)):
            arrays[f'{name}W{i}'], arrays[f'{name}b{i}'] = w, b
    for i, (m, v) in enumerate(zip(online.m, online.v)):
        arrays[f'm{i}'], arrays[f'v{i}'] = m, v
    tmp = pfad + '.tmp.npz'
    np.savez(tmp, stand=json.dumps(dict(stand, adam_t=online.t)), **arrays)
    os.replace(tmp, pfad)


def lade_checkpoint(pfad, online, target):
    z = np.load(pfad)
    stand = json.loads(str(z['stand']))
    for name, netz in (('o', online), ('t', target)):
        netz.W = [z[f'{name}W{i}'] for i in range(len(netz.W))]
        netz.b = [z[f'{name}b{i}'] for i in range(len(netz.b))]
    online.m = [z[f'm{i}'] for i in range(len(online.m))]
    online.v = [z[f'v{i}'] for i in range(len(online.v))]
    online.t = stand.pop('adam_t')
    return stand


def bewerte(online, prozesse, spiele, spieler, seed, stufe=1, gegner='regel', variante='original'):
    """Ein Netz-Spieler (Sitz ausgelost, gierig) gegen Regel-Bots oder ein gespeichertes Netz.
    Siegquote und mittlere Rundenzahl."""
    from bewerte_modell import miss          # dieselbe unverzerrte Messung wie ueberall (stufe folgt aus dem Netz)
    q, _, runden = miss(online, spieler, spiele, gegner, variante, prozesse, seed=seed)
    return q, runden


# ---------------------------------------------------------------- Training
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stunden', type=float, default=8.0, help='Laufzeit (Standard 8 h)')
    p.add_argument('--max-spiele', type=int, default=0,
                   help='A/B-Tests: nach so vielen Partien enden (0 = nur Zeitlimit). Kaggle-Rechner sind '
                        'unterschiedlich schnell; bei gleicher Partienzahl haben alle Laeufe gleich viel gelernt')
    p.add_argument('--bewerte-alle-spiele', type=int, default=0,
                   help='alle N Partien messen statt alle --bewerte-minuten (fuer faire A/B-Vergleiche)')
    p.add_argument('--generation-spiele', type=int, default=0,
                   help='alle N Partien eine Generation einfrieren statt alle --generation-minuten')
    p.add_argument('--name', default='nacht', help='Ordner unter training/ergebnisse/')
    p.add_argument('--prozesse', type=int, default=4, help='parallele Node-Prozesse (CPU-Kerne)')
    p.add_argument('--envs', type=int, default=32, help='Partien pro Prozess gleichzeitig')
    p.add_argument('--schichten', default='256,256', help='versteckte Schichten')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--backend', choices=['numpy', 'torch'], default='numpy',
                   help='torch = Lernen mit PyTorch (GPU, falls vorhanden; siehe nn_torch.py)')
    p.add_argument('--geraet', default='auto', help='nur mit --backend torch: auto, cuda oder cpu')
    p.add_argument('--n-schritte', type=int, default=1,
                   help='n-step-Ziel: Belohnungen der naechsten n eigenen Zuege, dann Q-Schaetzung (1 = wie bisher)')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--schritte-pro-zug', type=int, default=2, help='Gradientenschritte je Umgebungsschritt')
    p.add_argument('--sync-alle', type=int, default=2000, help='Target-Netz alle N Gradientenschritte')
    p.add_argument('--eps-spiele', type=int, default=30000, help='epsilon faellt ueber so viele Partien von 1 auf --eps-ende')
    p.add_argument('--eps-start', type=float, default=1.0, help='Startwert; mit Startmodell z.B. 0.1')
    p.add_argument('--eps-ende', type=float, default=0.05)
    p.add_argument('--shaping', type=float, default=0.5)
    p.add_argument('--puffer', type=int, default=500_000)
    p.add_argument('--bewerte-minuten', type=float, default=20)
    p.add_argument('--bewertungs-spiele', type=int, default=300, help='je Spielerzahl')
    p.add_argument('--neu', action='store_true', help='Checkpoint ignorieren und neu beginnen')
    p.add_argument('--ohne-app-export', action='store_true', help='(veraltet, ohne Wirkung: es wird nie in die App exportiert)')
    p.add_argument('--variante', choices=['minimal', 'basis2011', 'original'], default='original',
                   help='Spielvariante (Trainings- und Bewertungspartien)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--stufe', type=int, choices=[1, 2], default=1,
                   help='1: Netz trifft die Kernentscheidungen, 2: alle Entscheidungen (inkl. Karten)')
    p.add_argument('--start-modell', help='Modell-JSON als Startpunkt (z.B. Stufe-1-Netz fuer Stufe 2: wird verbreitert)')
    p.add_argument('--vergleichs-modell', help='Modell-JSON, gegen das zusaetzlich gemessen wird (z.B. das Stufe-1-Netz)')
    p.add_argument('--lehrer-spiele', type=int, default=0,
                   help='Lernen aus Demonstrationen: ueber so viele Partien zieht sich der Regel-Bot als Lehrer '
                        'fuer die NEUEN Entscheidungen (Karten, Mutation, Transitionszahl ...) zurueck. 0 = aus')
    p.add_argument('--lehrer-gewicht', type=float, default=1.0, help='Gewicht des Demonstrations-Verlusts')
    p.add_argument('--lehrer-modell', help='Stufe-1-Netz als zweiter Lehrer fuer die ALTEN Entscheidungen (gegen Vergessen)')
    p.add_argument('--lehrer-modell-spiele', type=int, default=60000, help='ueber so viele Partien wird seine Bindung gelockert')
    p.add_argument('--lehrer-rest', type=float, default=0.1, help='Restgewicht beider Lehrer nach dem Lockern')
    p.add_argument('--lerner', choices=['all', 'zufall1'], default='all',
                   help='all = reines Self-Play; zufall1 = je Partie lernt EIN Sitz, die anderen kommen aus der Liga')
    p.add_argument('--liga', default='regel:0.25,stufe1:0.25,generationen:0.5',
                   help='Gegnerpool fuer zufall1: Gewichte fuer Regel-Bot, Stufe-1-Netz und eingefrorene Generationen')
    p.add_argument('--generation-minuten', type=float, default=120, help='so oft wird eine neue Generation eingefroren')
    p.add_argument('--spieler', default='2,3,4', help='Spielerzahlen fuer Training und Bewertung, z.B. "2" fuer den Ausbeuter-Test')
    p.add_argument('--modell-spieler', help='Spielerzahlen der Messung gegen das Vergleichsmodell (Standard: nur 2 und 3 aus --spieler)')
    p.add_argument('--ohne-regel-bewertung', action='store_true', help='nur gegen das Vergleichsmodell messen (spart Zeit)')
    a = p.parse_args()

    ordner = os.path.join(HIER, 'ergebnisse', a.name)
    os.makedirs(ordner, exist_ok=True)
    log = Protokoll(os.path.join(ordner, 'log.txt'))
    ckpt = os.path.join(ordner, 'checkpoint.npz')
    ende = datetime.now() + timedelta(hours=a.stunden)

    gewichtet = [int(x) for x in a.spieler.split(',')]      # Doppelte gewichten das Training (2,3,4,4)
    spielerzahlen = sorted(set(gewichtet))
    env = MehrereProzesse(a.prozesse, a.envs, spieler=gewichtet, seed=a.seed + int(time.time()) % 10000, stufe=a.stufe, variante=a.variante,
                          lehrer=a.lehrer_spiele > 0 or bool(a.lehrer_modell), lehrer_modell=a.lehrer_modell, lerner=a.lerner,
                         abbruch_datei=os.path.join(ordner, 'abbrueche.jsonl'))
    anfragen, _ = env.reset()
    obs_dim, n_akt = env.obs_dim, env.n_aktionen
    start = MLP.aus_json(a.start_modell) if a.start_modell else None
    versteckt = list(start.groessen[1:-1]) if start else [int(x) for x in a.schichten.split(',')]
    groessen = (obs_dim, *versteckt, n_akt)
    online, target = MLP(groessen, lr=a.lr, seed=a.seed), MLP(groessen, seed=a.seed)
    stand = dict(spiele=0, gradschritte=0, sekunden=0.0, beste=-9.0, groessen=list(groessen))
    ckpt_groessen = json.loads(str(np.load(ckpt)['stand'])).get('groessen') if os.path.exists(ckpt) and not a.neu else None
    if ckpt_groessen == list(groessen):
        stand.update(lade_checkpoint(ckpt, online, target))
        log(f'Fortsetzung: {stand["spiele"]} Partien, {stand["gradschritte"]} Gradientenschritte bisher')
    else:
        if ckpt_groessen:
            log(f'Checkpoint hat andere Netzgroesse {ckpt_groessen} – wird nicht fortgesetzt')
        if start:
            neu_in, neu_out = obs_dim - start.groessen[0], n_akt - start.groessen[-1]
            if neu_in < 0 or neu_out < 0:
                raise SystemExit(f'Startmodell {start.groessen} ist groesser als die Umgebung ({obs_dim}, {n_akt})')
            online = start.erweitert(neu_in, neu_out, seed=a.seed)
            online.lr = a.lr
            log(f'Startpunkt: {a.start_modell} {start.groessen} -> {online.groessen} '
                f'(+{neu_in} Merkmale, +{neu_out} Aktionen; verhaelt sich anfangs wie das alte Netz)')
        else:
            log('Neuer Lauf')
        target = MLP(groessen, seed=a.seed)
        target.kopiere_von(online)
    ziel = berechne_ziel
    if a.backend == 'torch':
        try:
            import nn_torch
        except ImportError as fehler:
            log(f'PyTorch nicht verfuegbar ({fehler}) - lerne mit numpy')
            a.backend = 'numpy'
    if a.backend == 'torch':
        online = nn_torch.TorchMLP.von(online, lr=a.lr, geraet=a.geraet)
        target = nn_torch.TorchMLP.von(target, geraet=a.geraet)
        ziel = nn_torch.berechne_ziel
        log(f'PyTorch {nn_torch.torch.__version__} auf {online.geraet}'
            + (f' ({nn_torch.torch.cuda.get_device_name(0)})' if online.geraet.type == 'cuda' else ''))
    log(f'Netz {groessen}, {a.prozesse} Prozesse x {a.envs} Partien, Ende spaetestens {ende:%H:%M}')

    # ---- Liga: eingefrorene Generationen als Gegner (nur bei --lerner zufall1)
    gen_ordner = os.path.join(ordner, 'generationen')
    os.makedirs(gen_ordner, exist_ok=True)
    # Eintraege: regel / stufe1 / generationen (Schluesselwoerter) oder ein Pfad zu einem Modell-JSON
    liga = {k: float(v) for k, v in (x.rsplit(':', 1) for x in a.liga.split(','))}
    STICHWORTE = ('regel', 'stufe1', 'generationen')

    def liga_aktualisieren():
        gens = sorted(f for f in os.listdir(gen_ordner) if f.endswith('.json'))[-5:]
        pool = [('regel', liga.get('regel', 0))]
        if a.lehrer_modell or a.vergleichs_modell:
            pool.append((a.lehrer_modell or a.vergleichs_modell, liga.get('stufe1', 0)))
        for g in gens:
            pool.append((os.path.join(gen_ordner, g), liga.get('generationen', 0) / len(gens)))
        for k, v in liga.items():
            if k not in STICHWORTE:
                if not os.path.exists(k):
                    raise SystemExit(f'Liga-Modell nicht gefunden: {k}')
                pool.append((k, v))
        pool = [(p_, g_) for p_, g_ in pool if g_ > 0]
        if a.lerner == 'zufall1' and pool:
            antworten = env.pool_setzen(pool)
            heap = max(x.get('heapMB', 0) for x in antworten)
            log('Liga: ' + ', '.join(f'{os.path.basename(p_)} {g_:.2f}' for p_, g_ in pool) + f'  (Speicher Node max {heap} MB)')

    def generation_einfrieren():
        n = len([f for f in os.listdir(gen_ordner) if f.endswith('.json')])
        online.exportiere_json(os.path.join(gen_ordner, f'gen_{n:02d}.json'), meta=dict(spiele=stand['spiele']))
        liga_aktualisieren()

    t_generation = time.time()
    generation_einfrieren()

    puffer = ReplayBuffer(a.puffer, obs_dim, n_akt, seed=a.seed)
    rng = np.random.default_rng(a.seed + stand['spiele'])
    n_schritte = NSchritte(puffer, a.n_schritte, a.gamma)     # n-step-Ziele je Sitz, siehe replay.py
    gamma_n = n_schritte.gamma_n
    leer_obs, leer_mask = np.zeros(obs_dim, np.float32), np.ones(n_akt, bool)
    phi = lambda q: a.shaping * q['vp'] / q['target']
    aufwaermen = 20_000
    stopp = {'jetzt': False}
    signal.signal(signal.SIGINT, lambda *_: stopp.update(jetzt=True))
    csv_pfad = os.path.join(ordner, 'verlauf.csv')
    t_start, t_bewertung = time.time(), time.time()
    # Zeitmessung (wohin geht die Rechenzeit?): Sekunden je Teil seit der letzten Zeile in verlauf.csv
    uhr = dict(wahl=0.0, lernen=0.0, schleife=0.0, spiele=0, schritte=0, warten=0.0, json=0.0)
    log(f'Rechner: {cpu_name()}, {os.cpu_count()} CPU-Kerne, numpy-Threads {os.environ.get("OMP_NUM_THREADS", "frei")}, '
        f'{a.prozesse} Spielprozesse x {a.envs} Partien, {a.schritte_pro_zug} Lernschritte je Zug, '
        f'n-step {a.n_schritte}')
    sek0, verluste, treffer = stand['sekunden'], [], []
    wach_bleiben(True)

    def lehrer_anteil():
        """Wahrscheinlichkeit, dass der Lehrer eine neue Entscheidung uebernimmt: faellt linear auf 0."""
        return max(0.0, 1 - stand['spiele'] / a.lehrer_spiele) if a.lehrer_spiele > 0 else 0.0

    def netz_lehrer_anteil():
        """Bindung an das Stufe-1-Netz (alte Entscheidungen): faellt langsamer."""
        return max(0.0, 1 - stand['spiele'] / a.lehrer_modell_spiele) if a.lehrer_modell else 0.0

    passiv = []          # Fruehwarnung: Anteil "pass"/"Zug beenden" an den eigenen Zuegen
    runden_training = []

    def trainiere_schritte(n):
        if len(puffer) < aufwaermen:
            return
        for _ in range(n):
            if a.lehrer_spiele > 0 or a.lehrer_modell:
                S, A, R, S2, M2, D, AE, MS, AK = puffer.sample(a.batch, mit_lehrer=True)
                # Demonstrationsverlust je nach Lehrer: Regel-Bot (neue Entscheidungen) und Stufe-1-Netz (alte);
                # beide werden gelockert, bleiben aber mit einem Rest erhalten (verhindert Vergessen)
                w_regel = a.lehrer_gewicht * max(lehrer_anteil(), a.lehrer_rest) if a.lehrer_spiele > 0 else 0.0
                w_netz = a.lehrer_gewicht * max(netz_lehrer_anteil(), a.lehrer_rest) if a.lehrer_modell else 0.0
                gewicht = np.where(AK == 1, w_regel, np.where(AK == 2, w_netz, 0.0)).astype(np.float32)
                verluste.append(online.trainiere_mit_marge(S, A, ziel(online, target, R, S2, M2, D, gamma_n),
                                                           AE, MS, gewicht=gewicht))
            else:
                S, A, R, S2, M2, D = puffer.sample(a.batch)
                verluste.append(online.trainiere_aktionen(S, A, ziel(online, target, R, S2, M2, D, gamma_n)))
            stand['gradschritte'] += 1
            if stand['gradschritte'] % a.sync_alle == 0:
                target.kopiere_von(online)

    letzte_bewertung = [-1]       # Partienzahl der letzten Messung (keine doppelte Messung am Ende)

    def bewertung():
        nonlocal t_bewertung
        letzte_bewertung[0] = stand['spiele']
        stand['sekunden'] = sek0 + time.time() - t_start
        ergebnis = {}
        for n in ([] if a.ohne_regel_bewertung else spielerzahlen):
            q, r = bewerte(online, a.prozesse, a.bewertungs_spiele, n, seed=4242 + n, stufe=a.stufe, variante=a.variante)
            ergebnis[f'sieg_{n}sp'] = round(q, 3)
            ergebnis[f'runden_{n}sp'] = round(r, 1)
        regel_n = [] if a.ohne_regel_bewertung else spielerzahlen
        guete = sum(ergebnis[f'sieg_{n}sp'] - 1 / n for n in regel_n) / len(regel_n) if regel_n else 0.0
        guete_regel = guete
        if a.vergleichs_modell:
            # zusaetzlich gegen das gespeicherte Netz (z.B. Stufe 1) – die ehrlichere Messlatte
            modell_n = ([int(x) for x in a.modell_spieler.split(',')] if a.modell_spieler
                        else [n for n in spielerzahlen if n in (2, 3)] or spielerzahlen[:1])
            for n in modell_n:
                q, _ = bewerte(online, a.prozesse, a.bewertungs_spiele, n, seed=5252 + n, stufe=a.stufe,
                               gegner=a.vergleichs_modell, variante=a.variante)
                ergebnis[f'vs_modell_{n}sp'] = round(q, 3)
            guete_modell = sum(ergebnis[f'vs_modell_{n}sp'] - 1 / n for n in modell_n) / len(modell_n)
            # bestes Modell = das, was das Stufe-1-Netz am deutlichsten schlaegt (Regel-Bot nur als Gleichstandsbrecher)
            guete = guete_modell + 0.01 * guete_regel
        zeile = dict(spiele=stand['spiele'], stunden=round(stand['sekunden'] / 3600, 2), gradschritte=stand['gradschritte'],
                     eps=round(eps, 3), verlust=round(float(np.mean(verluste[-2000:])) if verluste else 0, 5),
                     lehrer=round(lehrer_anteil(), 3), lehrer_netz=round(netz_lehrer_anteil(), 3),
                     lehrer_treffer=round(float(np.mean(treffer[-20000:])), 3) if treffer else 0,
                     passiv=round(float(np.mean(passiv[-20000:])), 3) if passiv else 0,
                     runden_training=round(float(np.mean(runden_training[-500:])), 1) if runden_training else 0,
                     **ergebnis, vorsprung=round(guete, 3), abbrueche=env.abbrueche)
        warten, js = env.zeiten()
        dauer = max(uhr['schleife'], 1e-9)
        zeile.update(partien_h=round(3600 * (stand['spiele'] - uhr['spiele']) / dauer),
                     lern_s=round((stand['gradschritte'] - uhr['schritte']) / dauer, 1),
                     z_lernen=round(uhr['lernen'] / dauer, 3), z_warten=round((warten - uhr['warten']) / dauer, 3),
                     z_json=round((js - uhr['json']) / dauer, 3), z_wahl=round(uhr['wahl'] / dauer, 3))
        uhr.update(wahl=0.0, lernen=0.0, schleife=0.0, spiele=stand['spiele'], schritte=stand['gradschritte'],
                   warten=warten, json=js)
        neu = not os.path.exists(csv_pfad)
        with open(csv_pfad, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(zeile.keys()), delimiter=' ')
            if neu:
                w.writeheader()
            w.writerow(zeile)
        log('  '.join(f'{k}={v}' for k, v in zeile.items()))
        if guete > stand['beste']:
            stand['beste'] = guete
            meta = dict(spiele=stand['spiele'], stunden=zeile['stunden'], vorsprung=round(guete, 3),
                        **{k: v for k, v in ergebnis.items() if k.startswith('sieg')},
                        variante=a.variante, stufe=a.stufe, algorithmus=f'Double-DQN Self-Play, Stufe {a.stufe}', erstellt=f'{datetime.now():%Y-%m-%d %H:%M}')
            online.exportiere_json(os.path.join(ordner, 'bestes.json'), meta=meta)
            log(f'  -> neues bestes Modell (Vorsprung vor Zufall {guete:+.3f}) exportiert')
        speichere_checkpoint(ckpt, online, target, stand)
        t_bewertung = time.time()

    eps = 1.0
    try:
        # Partien-Takt (A/B-Tests): naechste Messung / Generation bei festen Partienzahlen, unabhaengig vom Rechner
        def naechste(alle):
            return (stand['spiele'] // alle + 1) * alle if alle else None
        n_bewertung, n_generation = naechste(a.bewerte_alle_spiele), naechste(a.generation_spiele)
        if a.max_spiele:
            log(f'Partienbudget: Ende bei {a.max_spiele} Partien'
                + (f', Messung alle {a.bewerte_alle_spiele}' if a.bewerte_alle_spiele else '')
                + (f', Generation alle {a.generation_spiele}' if a.generation_spiele else ''))
        while datetime.now() < ende and not stopp['jetzt'] and not (a.max_spiele and stand['spiele'] >= a.max_spiele):
            t_schleife = time.perf_counter()
            eps = max(a.eps_ende, a.eps_start - (a.eps_start - a.eps_ende) * stand['spiele'] / a.eps_spiele)
            X = np.stack([q['obs'] for q in anfragen])
            M = np.stack([q['mask'] for q in anfragen])
            gierig = maskiere(online.forward(X), M).argmax(axis=1)
            zufall = rng.random(len(anfragen)) < eps
            aktionen = [int(rng.choice(np.flatnonzero(q['mask']))) if zufall[k] else int(gierig[k])
                        for k, q in enumerate(anfragen)]
            passiv.extend(int(x) in (15, 85) for x in gierig)
            if a.lehrer_spiele > 0:
                beta = lehrer_anteil()
                for k, q in enumerate(anfragen):
                    if q.get('neu') and q.get('lehrer', -1) >= 0:
                        treffer.append(int(gierig[k]) == int(q['lehrer']))   # waehlt das Netz selbst den Lehrerzug?
                    if q.get('neu') and q.get('lehrer', -1) >= 0 and rng.random() < beta:
                        aktionen[k] = int(q['lehrer'])
            for q, akt in zip(anfragen, aktionen):
                n_schritte.zug((q['env'], q['pid']), q['obs'], q['mask'], phi(q), akt,
                               q.get('lehrer', -1), q.get('lehrerArt', 0))
            env.step_senden(aktionen)
            t_lern = time.perf_counter()
            uhr['wahl'] += t_lern - t_schleife              # Zugwahl inkl. Puffer fuellen
            trainiere_schritte(a.schritte_pro_zug)        # Python lernt, waehrend Node spielt
            uhr['lernen'] += time.perf_counter() - t_lern
            anfragen, beendet = env.step_empfangen()
            for e in beendet:
                stand['spiele'] += 1
                for pid in range(e['players']):
                    n_schritte.ende((e['env'], pid), e['rewards'][pid], leer_obs, leer_mask)
                runden_training.append(e['rounds'])
            uhr['schleife'] += time.perf_counter() - t_schleife
            if n_bewertung is not None:
                if stand['spiele'] >= n_bewertung:
                    n_bewertung = naechste(a.bewerte_alle_spiele)
                    bewertung()
            elif time.time() - t_bewertung > a.bewerte_minuten * 60:
                bewertung()
            if a.lerner == 'zufall1':
                if n_generation is not None:
                    if stand['spiele'] >= n_generation:
                        n_generation = naechste(a.generation_spiele)
                        generation_einfrieren()
                elif time.time() - t_generation > a.generation_minuten * 60:
                    t_generation = time.time()
                    generation_einfrieren()
        if stopp['jetzt']:
            log('Abbruch mit Strg+C – speichere')
        elif a.max_spiele and stand['spiele'] >= a.max_spiele:
            log(f'Partienbudget erreicht ({stand["spiele"]} Partien)')
        else:
            log('Zeit abgelaufen' + (f' VOR dem Partienbudget ({stand["spiele"]} von {a.max_spiele}) – '
                                     'fuer A/B-Vergleiche --stunden erhoehen' if a.max_spiele else ''))
        if stand['spiele'] != letzte_bewertung[0]:
            bewertung()
    finally:
        env.close()
        wach_bleiben(False)
    log(f'Fertig. {stand["spiele"]} Partien insgesamt. Bestes Modell: {os.path.join(ordner, "bestes.json")}')
    log(f'In die App uebernehmen:  python training/modell_uebernehmen.py {os.path.join(ordner, "bestes.json")} {a.variante}')


if __name__ == '__main__':
    sys.exit(main())
