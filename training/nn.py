"""Kleines MLP in reinem numpy mit Adam.

Uebernommen aus TicTacToe_RL_Review/korrigiert/nn.py und fuer Viria erweitert:
  * beliebige Schichtgroessen (Viria: 170 Eingaben, 42 Aktionen)
  * Speichern/Laden und JSON-Export fuer den NeuralBot in der App (src/engine/rl.ts: forward)
"""
import json

import numpy as np


class MLP:
    def __init__(self, groessen=(170, 128, 128, 42), lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.groessen = tuple(groessen)
        # He-Initialisierung fuer ReLU, letzte Schicht klein -> alle Q-Werte starten nahe 0
        self.W, self.b = [], []
        for i, (n_in, n_out) in enumerate(zip(groessen[:-1], groessen[1:])):
            letzte = i == len(groessen) - 2
            std = 0.01 if letzte else np.sqrt(2.0 / n_in)
            self.W.append(rng.normal(0, std, (n_in, n_out)).astype(np.float32))
            self.b.append(np.zeros(n_out, np.float32))
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]

    # Rechnungen ohne unnoetige Zwischenkopien (04.12.2026): auf Kaggle ist das Lernen der Engpass.
    # Ergebnis wie vorher bis auf Rundung (float32), geprueft: max. Abweichung 1.6e-7 nach 120 Lernschritten.
    def forward(self, X, merken=False):
        h = np.asarray(X, np.float32)
        cache = [h]
        letzte = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W
            h += b
            if i < letzte:
                np.maximum(h, 0, out=h)
            cache.append(h)
        if merken:
            self._cache = cache
        return h

    def backward(self, d_out):
        cache = self._cache
        gW, gb, d = [None] * len(self.W), [None] * len(self.W), d_out
        for i in reversed(range(len(self.W))):
            gW[i] = cache[i].T @ d
            gb[i] = d.sum(axis=0)
            if i > 0:
                d = d @ self.W[i].T
                d *= cache[i] > 0
        self._adam(gW + gb)

    def _adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        """Adam wie bisher, umgeformt: p -= lr * m_hat / (sqrt(v_hat) + eps)
        == p -= schritt * m / (sqrt(v) + eps_hut) mit schritt = lr*sqrt(1-b2^t)/(1-b1^t), eps_hut = eps*sqrt(1-b2^t).
        Alle Operationen in-place mit einem Zwischenspeicher je Parameter."""
        self.t += 1
        korr2 = np.sqrt(1 - b2 ** self.t)
        schritt = np.float32(self.lr * korr2 / (1 - b1 ** self.t))
        eps_hut = np.float32(eps * korr2)
        params = self.W + self.b
        tmp = getattr(self, '_tmp', None)
        if tmp is None or len(tmp) != len(params) or any(t.shape != q.shape for t, q in zip(tmp, params)):
            tmp = self._tmp = [np.empty_like(q) for q in params]
        for p, g, m, v, t in zip(params, grads, self.m, self.v, tmp):
            m *= b1
            np.multiply(g, 1 - b1, out=t)
            m += t
            v *= b2
            np.multiply(g, g, out=t)
            t *= 1 - b2
            v += t
            np.sqrt(v, out=t)
            t += eps_hut
            np.divide(m, t, out=t)
            t *= schritt
            p -= t

    def trainiere_aktionen(self, X, A, Y, huber=1.0):
        """Ein Gradientenschritt auf L(Q(s,a) - y), nur fuer die gespielte Aktion a.

        Y ist konstant (stop-gradient). Huber-Verlust statt reinem Quadrat: grosse Fehler
        (seltene, ueberraschende Partieausgaenge) bekommen einen begrenzten Gradienten.
        """
        Q = self.forward(X, merken=True)
        idx = np.arange(len(A))
        fehler = Q[idx, A] - Y
        g = np.clip(fehler, -huber, huber)
        d = np.zeros_like(Q)
        d[idx, A] = g / len(A)
        self.backward(d)
        return float(np.mean(fehler ** 2))

    def trainiere_mit_marge(self, X, A, Y, AE, M, gewicht=1.0, marge=0.8, huber=1.0):
        """TD-Schritt wie trainiere_aktionen PLUS der Demonstrations-Verlust aus DQfD
        (Hester et al. 2018) fuer Zeilen mit Lehrerzug AE >= 0:

            J_E = max_a [ Q(s,a) + l(AE, a) ] - Q(s, AE),   l = marge fuer a != AE, sonst 0

        J_E ist 0, sobald der Lehrerzug um mindestens 'marge' besser bewertet wird als jeder andere
        erlaubte Zug. Gradient: +1 auf den staerksten Konkurrenten, -1 auf den Lehrerzug.
        """
        Q = self.forward(X, merken=True)
        idx = np.arange(len(A))
        fehler = Q[idx, A] - Y
        d = np.zeros_like(Q)
        d[idx, A] = np.clip(fehler, -huber, huber) / len(A)
        mit = AE >= 0
        if np.any(np.asarray(gewicht) > 0) and mit.any():
            r = idx[mit]
            ae = AE[mit]
            plus = Q[r] + marge
            plus[np.arange(len(r)), ae] -= marge
            plus = np.where(M[r], plus, -np.inf)
            konkurrent = plus.argmax(axis=1)
            aktiv = konkurrent != ae
            g = np.broadcast_to(np.asarray(gewicht, np.float32), (len(A),))[r[aktiv]]   # je Zeile eigenes Gewicht moeglich
            d[r[aktiv], konkurrent[aktiv]] += g / len(A)
            d[r[aktiv], ae[aktiv]] -= g / len(A)
        self.backward(d)
        return float(np.mean(fehler ** 2))

    def kopiere_von(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]

    def speichern(self, pfad):
        np.savez(pfad, *self.W, *self.b)

    def laden(self, pfad):
        z = np.load(pfad)
        k = len(self.W)
        self.W = [z[f'arr_{i}'] for i in range(k)]
        self.b = [z[f'arr_{k + i}'] for i in range(k)]

    @staticmethod
    def aus_json(pfad):
        with open(pfad) as f:
            d = json.load(f)
        netz = MLP(d['sizes'])
        netz.W = [np.array(w, np.float32) for w in d['W']]
        netz.b = [np.array(b, np.float32) for b in d['b']]
        return netz

    def erweitert(self, neue_eingaben, neue_ausgaben, seed=0):
        """Breiteres Netz, das sich anfangs GENAU wie dieses verhaelt (fuer Stufe 1 -> Stufe 2).

        Neue Eingaben bekommen Gewicht 0 (sie aendern nichts, bis das Netz sie nutzen lernt).
        Neue Ausgaben (Aktionen) bekommen kleine Zufallsgewichte und den Mittelwert der alten
        Biases als Startwert, damit sie weder bevorzugt noch nie gewaehlt werden.
        Die versteckten Schichten werden 1:1 uebernommen.
        """
        rng = np.random.default_rng(seed)
        g = list(self.groessen)
        neu = MLP((g[0] + neue_eingaben, *g[1:-1], g[-1] + neue_ausgaben), lr=self.lr, seed=seed)
        neu.W = [w.copy() for w in self.W]
        neu.b = [b.copy() for b in self.b]
        neu.W[0] = np.vstack([self.W[0], np.zeros((neue_eingaben, g[1]), np.float32)])
        letzte = self.W[-1]
        neu.W[-1] = np.hstack([letzte, rng.normal(0, 0.01, (letzte.shape[0], neue_ausgaben)).astype(np.float32)])
        neu.b[-1] = np.concatenate([self.b[-1], np.full(neue_ausgaben, self.b[-1].mean(), np.float32)])
        neu.m = [np.zeros_like(p) for p in neu.W + neu.b]
        neu.v = [np.zeros_like(p) for p in neu.W + neu.b]
        return neu

    def verbreitert(self, breiten, seed=0):
        """Netz mit breiteren versteckten Schichten, das sich anfangs GENAU wie dieses verhaelt (Net2Net-artig).

        breiten: neue Breite je versteckter Schicht (>= alte), z.B. (512, 512).
        Neue Neuronen bekommen zufaellige Eingangsgewichte (He), aber Ausgangsgewichte 0: sie rechnen mit,
        aendern die Q-Werte aber erst, wenn das Training ihre Ausgaenge von 0 wegbewegt.
        """
        g = list(self.groessen)
        alt_breiten = g[1:-1]
        if len(breiten) != len(alt_breiten) or any(n < a for n, a in zip(breiten, alt_breiten)):
            raise ValueError(f'breiten {breiten} passt nicht zu {alt_breiten}')
        rng = np.random.default_rng(seed)
        neu_g = (g[0], *breiten, g[-1])
        neu = MLP(neu_g, lr=self.lr, seed=seed)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            n_in, n_out = neu_g[i], neu_g[i + 1]
            a_in, a_out = W.shape
            letzte = i == len(self.W) - 1
            Wn = np.zeros((n_in, n_out), np.float32)
            Wn[:a_in, :a_out] = W                                            # alte Verbindungen
            if not letzte:                                                   # neue Neuronen: Eingaenge zufaellig
                Wn[:, a_out:] = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out - a_out))
            # Zeilen a_in: (Ausgaenge neuer Neuronen in alte Neuronen bzw. Aktionen) bleiben 0
            bn = np.zeros(n_out, np.float32)
            bn[:a_out] = b
            neu.W[i], neu.b[i] = Wn, bn
        neu.m = [np.zeros_like(p) for p in neu.W + neu.b]
        neu.v = [np.zeros_like(p) for p in neu.W + neu.b]
        return neu

    def exportiere_json(self, pfad, meta=None):
        """Gewichte fuer den Browser (src/engine/rl.ts, MLPWeights)."""
        daten = {
            'sizes': list(self.groessen),
            'obsSize': self.groessen[0],
            'actions': self.groessen[-1],
            'W': [np.round(w, 5).tolist() for w in self.W],
            'b': [np.round(b, 5).tolist() for b in self.b],
            'meta': meta or {},
        }
        with open(pfad, 'w') as f:
            json.dump(daten, f, separators=(',', ':'))
