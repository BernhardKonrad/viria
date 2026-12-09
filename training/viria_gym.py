"""Viria als Standard-Umgebung: Gymnasium (ein Spiel) und Stable-Baselines3-VecEnv (viele Spiele).

Ein Sitz je Partie lernt (Platz ausgelost), die anderen Sitze spielen Gegner aus dem Pool
('regel' oder Modell-JSON). Aus Sicht des Lerners ist Viria damit ein ganz normales
Einzel-Agenten-Problem, und jede Bibliothek, die Gymnasium/SB3 versteht, kann darauf lernen.

    env = ViriaEnv(spieler=3)                        # gymnasium.Env, eine Partie
    obs, info = env.reset(); maske = env.action_masks()

    vec = ViriaVecEnv(prozesse=2, envs=32, spieler=[2, 3, 4, 4], pool=[('regel', 1)])   # SB3 VecEnv
    MaskablePPO('MlpPolicy', vec).learn(100_000)

Die Spielregeln bleiben in src/engine/engine.ts (ueber viria_env.py / env_server.mjs).

Belohnung: 0 je Zug, am Ende rewards[lerner-Sitz] (Sieg +1, sonst -1/(n-1)) wie im DQN-Training.
Der Server startet beendete Partien sofort neu. Deshalb ist die Beobachtung nach `terminated`
schon die erste der naechsten Partie (SB3-VecEnv-Konvention: Auto-Reset); fuer ViriaEnv gibt
`reset()` genau diese Beobachtung zurueck.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from viria_env import MehrereProzesse


def _sortiert(anfragen):
    return sorted(anfragen, key=lambda q: q['env'])


class _Kern:
    """Gemeinsamer Teil: MehrereProzesse mit genau einem Lerner je Partie, Anfragen nach env sortiert."""

    def __init__(self, prozesse, envs, spieler, stufe, variante, pool, seed, ziel_vp=8, privat=False, tz_fest=None):
        self.env = MehrereProzesse(prozesse, envs, spieler=spieler, ziel_vp=ziel_vp, seed=seed, lerner='zufall1',
                                   stufe=stufe, gegner='regel', variante=variante, pool=pool, privat=privat, tz_fest=tz_fest)
        self.n = prozesse * envs
        self.anfragen = self._pruefe(self.env.reset()[0])
        # privat: Beobachtung = [was der Spieler sieht (actor_dim) | verdeckte Infos der Gegner (nur fuer den Kritiker)]
        self.actor_dim = self.env.obs_dim
        self.obs_dim, self.n_aktionen = self.env.obs_dim + self.env.priv_dim, self.env.n_aktionen

    def _pruefe(self, anfragen):
        anfragen = _sortiert(anfragen)
        assert [q['env'] for q in anfragen] == list(range(self.n)), 'je Partie genau eine offene Lerner-Anfrage erwartet'
        return anfragen

    def obs(self):
        return np.stack([q['obs'] for q in self.anfragen])

    def masken(self):
        return np.stack([q['mask'] for q in self.anfragen])

    def schritt(self, aktionen):
        """aktionen[i] fuer Partie i -> (obs, belohnung, fertig, infos)"""
        anfragen, beendet = self.env.step([int(aktionen[q['env']]) for q in self.anfragen])
        self.anfragen = self._pruefe(anfragen)
        r = np.zeros(self.n, np.float32)
        fertig = np.zeros(self.n, bool)
        infos = [{} for _ in range(self.n)]
        for e in beendet:
            i, sitz = e['env'], e['lerner'][0]
            r[i] += e['rewards'][sitz]
            fertig[i] = True
            infos[i] = dict(sieg=e['winner'] == sitz, spieler=e['players'], runden=e['rounds'],
                            abbruch=e.get('abbruch'), gegner=e.get('gegner'))
        return self.obs(), r, fertig, infos

    def pool_setzen(self, pool):
        self.env.pool_setzen(pool)

    def close(self):
        self.env.close()


class ViriaEnv(gym.Env):
    """Gymnasium-Umgebung: eine Partie, ein lernender Sitz. Fuer Bibliotheken ohne eigenes Vektorisieren."""
    metadata = {'render_modes': []}

    def __init__(self, spieler=3, stufe=2, variante='original', pool=(('regel', 1),), seed=1):
        self.kern = _Kern(1, 1, spieler, stufe, variante, list(pool), seed)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.kern.obs_dim,), np.float32)
        self.action_space = spaces.Discrete(self.kern.n_aktionen)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self.kern.obs()[0], {'mask': self.kern.masken()[0]}

    def step(self, aktion):
        obs, r, fertig, infos = self.kern.schritt([aktion])
        info = dict(infos[0], mask=self.kern.masken()[0])
        return obs[0], float(r[0]), bool(fertig[0]), False, info

    def action_masks(self):
        return self.kern.masken()[0]

    def close(self):
        self.kern.close()


try:
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv
except ImportError:          # SB3 nur fuer ViriaVecEnv noetig
    VecEnv = object


class ViriaVecEnv(VecEnv):
    """SB3-VecEnv direkt auf dem Node-Server: prozesse*envs Partien, ohne eine Gym-Umgebung je Partie.

    MaskablePPO findet die Masken ueber env_method('action_masks')."""

    def __init__(self, prozesse=2, envs=32, spieler=3, stufe=2, variante='original', pool=(('regel', 1),), seed=1,
                 privat=False, tz_fest=None):
        self.kern = _Kern(prozesse, envs, spieler, stufe, variante, list(pool), seed, privat=privat, tz_fest=tz_fest)
        self.actor_dim = self.kern.actor_dim
        self._aktionen = None
        self._erster_reset = True
        super().__init__(self.kern.n, spaces.Box(-np.inf, np.inf, (self.kern.obs_dim,), np.float32),
                         spaces.Discrete(self.kern.n_aktionen))

    def reset(self):
        # Die erste Beobachtung liegt seit dem Start bereit; die Partien laufen danach endlos weiter
        # (Auto-Reset), ein spaeteres reset() setzt also nichts zurueck.
        return self.kern.obs()

    def step_async(self, actions):
        self._aktionen = actions

    def step_wait(self):
        obs, r, fertig, infos = self.kern.schritt(self._aktionen)
        for i in np.flatnonzero(fertig):
            infos[i]['terminal_observation'] = obs[i]     # nur fuer Abschneiden noetig; Partien enden echt
        return obs, r, fertig, infos

    def action_masks(self):
        return self.kern.masken()

    def pool_setzen(self, pool):
        """Nur zwischen zwei Schritten (z.B. in _on_rollout_end) aufrufen."""
        self.kern.pool_setzen(pool)

    def close(self):
        self.kern.close()

    # --- Pflichtteil der VecEnv-Schnittstelle --------------------------------------------------------
    def _idx(self, indices):
        if indices is None:
            return range(self.num_envs)
        return [indices] if isinstance(indices, int) else indices

    def get_attr(self, attr_name, indices=None):
        if attr_name == 'render_mode':
            return [None for _ in self._idx(indices)]
        if attr_name == 'action_masks':
            return [self.action_masks for _ in self._idx(indices)]
        raise AttributeError(attr_name)

    def set_attr(self, attr_name, value, indices=None):
        raise AttributeError(attr_name)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == 'action_masks':
            m = self.kern.masken()
            return [m[i] for i in self._idx(indices)]
        raise AttributeError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._idx(indices)]

    def seed(self, seed=None):
        return [None] * self.num_envs
