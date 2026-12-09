"""Python-Seite der Bruecke zur TypeScript-Engine.

Startet training/build/env_server.mjs (Node) und spricht JSON-Zeilen ueber stdin/stdout.
Die Spielregeln existieren damit nur einmal – in src/engine/engine.ts.

    env = VieleViria(envs=64, spieler=3)           # Self-Play: jeder Sitz ist der Agent
    anfragen, beendet = env.reset()
    anfragen, beendet = env.step(aktionen)          # eine Aktion je Anfrage

Jede Anfrage: dict(env, pid, obs, mask, vp, target).
Jedes beendete Spiel: dict(env, rewards, winner, vp, rounds, players).
"""
import json
import os
import subprocess
import time

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
MAX_AUFZEICHNUNGEN = 200      # je Umgebung: so viele abgebrochene Partien werden komplett gespeichert
SERVER = os.path.join(HIER, 'build', 'env_server.mjs')
SERVER = os.environ.get('VIRIA_ENV_SERVER', SERVER)      # anderer Server-Build, nur fuer Tempo-Vergleiche


class VieleViria:
    def __init__(self, envs=64, spieler=3, ziel_vp=8, seed=1, lerner='all', stufe=1, gegner='regel', variante='original',
                 lehrer=False, lehrer_modell=None, pool=None, privat=False, tz_fest=None):
        """stufe 1|2: welche Entscheidungen das Netz trifft. gegner: 'regel' oder Pfad zu einem
        Modell-JSON – spielt die Sitze, die nicht lernen (nur bei lerner=[...] relevant)."""
        if not os.path.exists(SERVER):
            raise FileNotFoundError(f'{SERVER} fehlt – erst "npm run build:env" im Viria-Ordner ausfuehren')
        self.cfg = dict(cmd='init', envs=envs, players=spieler, targetVP=ziel_vp, seed=seed, learners=lerner,
                        stufe=stufe, gegner=gegner if gegner in ('regel', 'zufall') else os.path.abspath(gegner), variante=variante,
                        lehrer=lehrer)
        if privat:      # verdeckte Infos der Gegner als 'priv' je Anfrage (nur fuer einen asymmetrischen Kritiker)
            self.cfg['privat'] = True
        if tz_fest:     # Spezialisten-Test: Lerner nur mit dieser Transitionszahl
            self.cfg['tzFest'] = int(tz_fest)
        if lehrer_modell:
            self.cfg['lehrerModell'] = os.path.abspath(lehrer_modell)
        if pool:
            self.cfg['pool'] = VieleViria.pool_pfade(pool)
        self.p = subprocess.Popen(['node', '--max-old-space-size=6144', SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding='utf-8', bufsize=1)
        self.obs_dim = self.n_aktionen = None
        self.aktions_namen = []
        self.t_warten = self.t_json = 0.0     # Sekunden: auf Node gewartet / JSON gelesen und umgewandelt

    def _senden(self, o):
        self.p.stdin.write(json.dumps(o) + '\n')
        self.p.stdin.flush()

    def _lesen(self):
        t0 = time.perf_counter()
        zeile = self.p.stdout.readline()
        t1 = time.perf_counter()
        self.t_warten += t1 - t0
        if not zeile:
            raise RuntimeError('env_server beendet')
        m = json.loads(zeile)
        self.t_json += time.perf_counter() - t1
        if 'error' in m:
            raise RuntimeError(m['error'])
        return m

    @staticmethod
    def _zerlege(m):
        anfragen = m['requests']
        for a in anfragen:
            a['obs'] = np.asarray(a['obs'], np.float32)
            if 'priv' in a:      # asymmetrischer Kritiker: verdeckte Infos hinten anhaengen (Policy schneidet sie ab)
                a['obs'] = np.concatenate([a['obs'], np.asarray(a.pop('priv'), np.float32)])
            a['mask'] = np.asarray(a['mask'], bool)
        return anfragen, m['ended']

    def reset(self):
        self._senden(self.cfg)
        info = self._lesen()
        self.obs_dim, self.n_aktionen, self.aktions_namen = info['obsSize'], info['nActions'], info['actionNames']
        self.priv_dim = info.get('privSize', 0)
        return self._zerlege(self._lesen())

    def step(self, aktionen):
        self.step_senden(aktionen)
        return self.step_empfangen()

    # getrennt, damit Node rechnet, waehrend Python trainiert (und mehrere Prozesse parallel laufen)
    def step_senden(self, aktionen):
        self._senden(dict(cmd='step', actions=[int(a) for a in aktionen]))

    def step_empfangen(self):
        m = self._lesen()
        t0 = time.perf_counter()
        erg = self._zerlege(m)
        self.t_json += time.perf_counter() - t0
        return erg

    @staticmethod
    def pool_pfade(pool):
        return [dict(pfad=p if p in ('regel', 'zufall') else os.path.abspath(p), gewicht=float(g)) for p, g in pool]

    def pool_setzen(self, pool):
        """Neuer Gegnerpool fuer die naechsten Partien: Liste aus (pfad|'regel', gewicht)."""
        self._senden(dict(cmd='pool', pool=VieleViria.pool_pfade(pool)))

    def pool_bestaetigt(self):
        m = self._lesen()
        assert m.get('ok'), m
        return m

    def close(self):
        try:
            self._senden(dict(cmd='close'))
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


class MehrereProzesse:
    """Mehrere env_server-Prozesse (CPU-Kerne) wie EINE grosse Umgebung.

    Env-Nummern werden durchgezaehlt: Prozess k hat die Envs k*envs .. (k+1)*envs-1.
    """
    def __init__(self, prozesse=4, envs=32, spieler=3, ziel_vp=8, seed=1, lerner='all', stufe=1, gegner='regel', variante='original',
                 lehrer=False, lehrer_modell=None, pool=None, abbruch_datei=None, privat=False, tz_fest=None):
        # abbruch_datei: dort werden abgebrochene Partien (Feld 'abbruch') als JSON-Zeilen gesammelt
        self.abbruch_datei, self.abbrueche = abbruch_datei, 0
        self.teile = [VieleViria(envs, spieler, ziel_vp, seed * 1000 + k, lerner, stufe, gegner, variante, lehrer,
                                 lehrer_modell, pool, privat, tz_fest) for k in range(prozesse)]
        self.envs = envs

    def _verbinde(self, ergebnisse):
        anfragen, beendet = [], []
        for k, (a, b) in enumerate(ergebnisse):
            for x in a:
                x['env'] += k * self.envs
            for x in b:
                x['env'] += k * self.envs
                if x.get('abbruch'):
                    self._merke_abbruch(x)
            anfragen += a
            beendet += b
        return anfragen, beendet

    def _merke_abbruch(self, e):
        self.abbrueche += 1
        rec = e.pop('aufzeichnung', None)
        if self.abbruch_datei:
            z = {k: e[k] for k in ('abbruch', 'rounds', 'players', 'vp', 'gegner')}
            z['zeit'] = time.strftime('%Y-%m-%d %H:%M:%S')
            if self.abbrueche <= MAX_AUFZEICHNUNGEN:      # danach nur noch die Kopfdaten (Dateigroesse)
                z['aufzeichnung'] = rec
            with open(self.abbruch_datei, 'a', encoding='utf-8') as f:
                print(json.dumps(z), file=f)

    def reset(self):
        erg = [t.reset() for t in self.teile]
        t0 = self.teile[0]
        self.obs_dim, self.n_aktionen, self.aktions_namen = t0.obs_dim, t0.n_aktionen, t0.aktions_namen
        self.priv_dim = t0.priv_dim
        return self._verbinde(erg)

    def step_senden(self, aktionen):
        for k, t in enumerate(self.teile):
            t.step_senden(aktionen[k * self.envs:(k + 1) * self.envs])

    def step_empfangen(self):
        return self._verbinde([t.step_empfangen() for t in self.teile])

    def step(self, aktionen):
        self.step_senden(aktionen)
        return self.step_empfangen()

    def zeiten(self):
        """(Sekunden auf Node gewartet, Sekunden JSON) seit Start, ueber alle Prozesse."""
        return sum(t.t_warten for t in self.teile), sum(t.t_json for t in self.teile)

    def pool_setzen(self, pool):
        """Nur zwischen step_empfangen und step_senden aufrufen."""
        for t in self.teile:
            t.pool_setzen(pool)
        return [t.pool_bestaetigt() for t in self.teile]

    def close(self):
        for t in self.teile:
            t.close()
