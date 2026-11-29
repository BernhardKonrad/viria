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

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HIER, 'build', 'env_server.mjs')


class VieleViria:
    def __init__(self, envs=64, spieler=3, ziel_vp=8, seed=1, lerner='all'):
        if not os.path.exists(SERVER):
            raise FileNotFoundError(f'{SERVER} fehlt – erst "npm run build:env" im Viria-Ordner ausfuehren')
        self.cfg = dict(cmd='init', envs=envs, players=spieler, targetVP=ziel_vp, seed=seed, learners=lerner)
        self.p = subprocess.Popen(['node', SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding='utf-8', bufsize=1)
        self.obs_dim = self.n_aktionen = None
        self.aktions_namen = []

    def _senden(self, o):
        self.p.stdin.write(json.dumps(o) + '\n')
        self.p.stdin.flush()

    def _lesen(self):
        zeile = self.p.stdout.readline()
        if not zeile:
            raise RuntimeError('env_server beendet')
        m = json.loads(zeile)
        if 'error' in m:
            raise RuntimeError(m['error'])
        return m

    @staticmethod
    def _zerlege(m):
        anfragen = m['requests']
        for a in anfragen:
            a['obs'] = np.asarray(a['obs'], np.float32)
            a['mask'] = np.asarray(a['mask'], bool)
        return anfragen, m['ended']

    def reset(self):
        self._senden(self.cfg)
        info = self._lesen()
        self.obs_dim, self.n_aktionen, self.aktions_namen = info['obsSize'], info['nActions'], info['actionNames']
        return self._zerlege(self._lesen())

    def step(self, aktionen):
        self._senden(dict(cmd='step', actions=[int(a) for a in aktionen]))
        return self._zerlege(self._lesen())

    def close(self):
        try:
            self._senden(dict(cmd='close'))
        except Exception:
            pass
        self.p.wait(timeout=5)
