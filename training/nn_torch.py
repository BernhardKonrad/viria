"""Dasselbe MLP wie nn.py, aber mit PyTorch (GPU auf Kaggle).

Warum: auf Kaggle verbringt das Training ~85 % der Zeit im Lernen (numpy, 1 CPU-Kern, Messung 04.12.2026).
Auf einer GPU kostet ein Lernschritt des 512er-Netzes nur noch einen Bruchteil davon.

Gleiche Schnittstelle wie nn.MLP (forward, trainiere_aktionen, trainiere_mit_marge, kopiere_von,
exportiere_json, W/b/m/v/t), damit train_nacht.py, Checkpoints und Messungen unveraendert bleiben:
  * W, b, m, v lesen liefert numpy-Kopien, zuweisen kopiert numpy-Arrays auf das Geraet.
  * Gradienten exakt wie nn.py (Huber-Gradient, DQfD-Marge), Adam von Hand mit derselben Formel
    -> auf der CPU bis auf float32-Rundung dieselben Zahlen (Test: nn_torch_test.py).
Gespeichert wird weiter als JSON fuer die App; ein Torch-Netz laesst sich jederzeit in ein numpy-Netz
umwandeln (als_numpy) und umgekehrt (von).
"""
import numpy as np
import torch

from nn import MLP

torch.backends.cuda.matmul.allow_tf32 = False     # volle float32-Genauigkeit wie numpy
torch.backends.cudnn.allow_tf32 = False


def geraet_waehlen(name=None):
    if name in (None, 'auto'):
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


class TorchMLP:
    def __init__(self, groessen=(170, 128, 128, 42), lr=1e-3, seed=0, geraet=None):
        self.geraet = geraet_waehlen(geraet)
        basis = MLP(groessen, lr=lr, seed=seed)          # gleiche Initialisierung wie numpy
        self.groessen, self.lr, self.t = basis.groessen, lr, 0
        self.W, self.b, self.m, self.v = basis.W, basis.b, basis.m, basis.v

    # ---- numpy <-> Geraet (Eigenschaften, damit Checkpoint-Code unveraendert bleibt)
    def _hin(self, arrays):
        return [torch.tensor(np.asarray(x, np.float32), device=self.geraet) for x in arrays]

    @staticmethod
    def _her(tensoren):
        return [x.detach().cpu().numpy() for x in tensoren]

    W = property(lambda s: s._her(s._W), lambda s, x: setattr(s, '_W', s._hin(x)))
    b = property(lambda s: s._her(s._b), lambda s, x: setattr(s, '_b', s._hin(x)))
    m = property(lambda s: s._her(s._m), lambda s, x: setattr(s, '_m', s._hin(x)))
    v = property(lambda s: s._her(s._v), lambda s, x: setattr(s, '_v', s._hin(x)))

    @staticmethod
    def von(netz, lr=None, geraet=None):
        """numpy-MLP (oder TorchMLP) -> TorchMLP mit denselben Gewichten und Adam-Zustand."""
        neu = TorchMLP.__new__(TorchMLP)
        neu.geraet = geraet_waehlen(geraet)
        neu.groessen, neu.lr, neu.t = tuple(netz.groessen), netz.lr if lr is None else lr, netz.t
        neu.W, neu.b, neu.m, neu.v = netz.W, netz.b, netz.m, netz.v
        return neu

    def als_numpy(self):
        netz = MLP(self.groessen, lr=self.lr)
        netz.W, netz.b, netz.m, netz.v, netz.t = self.W, self.b, self.m, self.v, self.t
        return netz

    # ---- Rechnen
    def _netz(self, X):
        h = X
        letzte = len(self._W) - 1
        for i, (W, b) in enumerate(zip(self._W, self._b)):
            h = torch.addmm(b, h, W)
            if i < letzte:
                h = torch.relu(h)
        return h

    def _tensor(self, X, dtype=torch.float32):
        if isinstance(X, torch.Tensor):
            return X.to(self.geraet, dtype)
        return torch.as_tensor(np.asarray(X), device=self.geraet).to(dtype)

    @torch.no_grad()
    def forward_t(self, X):
        return self._netz(self._tensor(X))

    def forward(self, X, merken=False):
        """Wie nn.MLP.forward: numpy rein, numpy raus (Zugwahl, Messungen)."""
        return self.forward_t(X).cpu().numpy()

    def _lernschritt(self, X, d_von_Q):
        """Q mit Gradienten berechnen, dQ = d_von_Q(Q) (wie nn.py von Hand), rueckwaerts, Adam."""
        for p in self._W + self._b:
            p.requires_grad_(True)
        Q = self._netz(self._tensor(X))
        with torch.no_grad():
            d, verlust = d_von_Q(Q.detach())
        Q.backward(d)
        self._adam()
        return verlust

    @torch.no_grad()
    def _adam(self, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        korr2 = (1 - b2 ** self.t) ** 0.5
        schritt = self.lr * korr2 / (1 - b1 ** self.t)
        eps_hut = eps * korr2
        for p, m, v in zip(self._W + self._b, self._m, self._v):
            g = p.grad
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            p.addcdiv_(m, v.sqrt().add_(eps_hut), value=-schritt)
            p.grad = None
            p.requires_grad_(False)

    def trainiere_aktionen(self, X, A, Y, huber=1.0):
        A = self._tensor(A, torch.long)
        Y = self._tensor(Y)

        def d_von_Q(Q):
            idx = torch.arange(len(A), device=self.geraet)
            fehler = Q[idx, A] - Y
            d = torch.zeros_like(Q)
            d[idx, A] = fehler.clamp(-huber, huber) / len(A)
            return d, fehler.square().mean()

        return float(self._lernschritt(X, d_von_Q))

    def trainiere_mit_marge(self, X, A, Y, AE, M, gewicht=1.0, marge=0.8, huber=1.0):
        A, AE = self._tensor(A, torch.long), self._tensor(AE, torch.long)
        Y, M = self._tensor(Y), self._tensor(M, torch.bool)
        g_zeile = torch.broadcast_to(self._tensor(np.asarray(gewicht, np.float32)), (len(A),))

        def d_von_Q(Q):
            B = len(A)
            idx = torch.arange(B, device=self.geraet)
            fehler = Q[idx, A] - Y
            d = torch.zeros_like(Q)
            d[idx, A] = fehler.clamp(-huber, huber) / B
            mit = AE >= 0
            ae = AE.clamp(min=0)
            plus = Q + marge
            plus[idx, ae] -= marge
            plus = plus.masked_fill(~M, float('-inf'))
            konkurrent = plus.argmax(dim=1)
            aktiv = mit & (konkurrent != ae) & (g_zeile > 0)
            g = torch.where(aktiv, g_zeile, torch.zeros_like(g_zeile)) / B
            d[idx, konkurrent] += g
            d[idx, ae] -= g
            return d, fehler.square().mean()

        return float(self._lernschritt(X, d_von_Q))

    def kopiere_von(self, other):
        if isinstance(other, TorchMLP) and other.geraet == self.geraet:
            self._W = [w.detach().clone() for w in other._W]
            self._b = [b.detach().clone() for b in other._b]
        else:
            self.W, self.b = other.W, other.b

    def exportiere_json(self, pfad, meta=None):
        self.als_numpy().exportiere_json(pfad, meta=meta)


@torch.no_grad()
def berechne_ziel(online, target, R, S2, M2, D, gamma):
    """Wie train_dqn.berechne_ziel (Double-Q), aber ganz auf dem Geraet; liefert einen Tensor."""
    S2 = online._tensor(S2)
    M2 = online._tensor(M2, torch.bool)
    a_stern = online._netz(S2).masked_fill(~M2, float('-inf')).argmax(dim=1)
    v = target._netz(S2).gather(1, a_stern[:, None])[:, 0]
    return online._tensor(R) + gamma * (1.0 - online._tensor(D)) * v
