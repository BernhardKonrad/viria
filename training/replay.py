"""Replay-Buffer als Ringpuffer (wie TicTacToe_RL_Review/korrigiert/replay.py).

Erweitert fuer Viria:
  * Beobachtungen sind Merkmalsvektoren (float16 spart Speicher)
  * zusaetzlich die Legalitaetsmaske der Folgestellung M2 – im Ziel max_a' Q(s',a') duerfen
    nur legale Aktionen vorkommen (bei TicTacToe ergab sich das aus dem Brett).
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, kapazitaet, obs_dim, n_aktionen, seed=0):
        self.S = np.zeros((kapazitaet, obs_dim), np.float16)
        self.A = np.zeros(kapazitaet, np.int64)
        self.R = np.zeros(kapazitaet, np.float32)
        self.S2 = np.zeros((kapazitaet, obs_dim), np.float16)
        self.M2 = np.zeros((kapazitaet, n_aktionen), bool)
        self.D = np.zeros(kapazitaet, bool)
        self.kap, self.i, self.n = kapazitaet, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, m2, done):
        j = self.i
        self.S[j], self.A[j], self.R[j], self.S2[j], self.M2[j], self.D[j] = s, a, r, s2, m2, done
        self.i = (self.i + 1) % self.kap
        self.n = min(self.n + 1, self.kap)

    def __len__(self):
        return self.n

    def sample(self, k):
        idx = self.rng.integers(0, self.n, k)
        return (self.S[idx].astype(np.float32), self.A[idx], self.R[idx],
                self.S2[idx].astype(np.float32), self.M2[idx], self.D[idx])
