"""PPO mit Aktionsmaske (sb3-contrib MaskablePPO) auf Viria – Versuch gegen unser DQN.

    python training/train_ppo.py --name ppo1 --minuten 60 --pool regel:1
    python training/train_ppo.py --name ppo2 --minuten 240 --pool regel:0.3 public/models/original.json:0.7 --selbst-alle 200000

Ein Sitz je Partie lernt (Platz ausgelost), die anderen spielen Gegner aus dem Pool. Mit --selbst-alle
kommt regelmaessig eine Kopie des eigenen Stands in den Pool (einfaches Self-Play mit Gegner-Historie).

Ausgabe in training/ergebnisse/<name>/ (bricht ab, wenn der Ordner schon existiert):
  verlauf.csv          Partien, Siegquote je Spielerzahl, Runden, Entropie ... je Rollout
  modell_XXXX.json     Policy-Netz im App-Format (MLP: Logits je Aktion, gierig = argmax), wie DQN-Netze messbar
  ppo_final.zip        vollstaendiger SB3-Stand (Policy + Kritiker + Optimierer) zum Weitertrainieren
Am Ende misst bewerte_modell.miss() das Endnetz gegen --pruef-gegner (Platz ausgelost, gierig).
bestes.json = Endnetz (fuer auswerten.py); verglichen wird bewusst das Ende, nicht ein ausgesuchter Zwischenstand.
"""
import argparse
import copy
import csv
import os
import threading
import time
from collections import defaultdict

import subprocess
import sys

import numpy as np
import torch
from torch import nn

try:
    import sb3_contrib  # noqa: F401
except ImportError:      # Kaggle: nicht vorinstalliert (Internet ist dort fuer Node ohnehin an)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'sb3-contrib'], check=True)
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor

from nn import MLP
from viria_gym import ViriaVecEnv

HIER = os.path.dirname(os.path.abspath(__file__))


TZ_FEST = None     # --tz-fest: feste Transitionszahl des Lerners (Spezialisten-Test)


def als_mlp(policy):
    """Actor-Teil der SB3-Policy -> nn.MLP (gleiches JSON-Format wie die DQN-Netze, App und Server lesen es)."""
    schichten = [m for m in policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)] + [policy.action_net]
    groessen = [schichten[0].in_features] + [s.out_features for s in schichten]
    netz = MLP(groessen)
    netz.W = [s.weight.detach().cpu().numpy().T.copy() for s in schichten]
    netz.b = [s.bias.detach().cpu().numpy().copy() for s in schichten]
    if TZ_FEST:     # Spezialist: exportiertes Netz waehlt immer seine Zahl (Aktion 99+n), auch in Duellen und der App
        netz.b[-1][99 + TZ_FEST] += 1000.0
    return netz


class Schnitt(nn.Module):
    """Nur die ersten d Merkmale durchlassen: die Policy sieht die verdeckten Infos (hinten angehaengt) nie."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):
        return x[..., :self.d]


def actor_nur_sichtbar(policy, d, lr):
    """Asymmetrischer Actor-Critic: der Kritiker bekommt die ganze Beobachtung (mit verdeckten Infos der Gegner),
    die Policy nur die ersten d Merkmale (= observe() der App). Exportiert wird nur die Policy -> App unveraendert."""
    alt = policy.mlp_extractor.policy_net
    erste = next(m for m in alt if isinstance(m, nn.Linear))
    neu = [Schnitt(d)] + [nn.Linear(d, erste.out_features) if m is erste else m for m in alt]
    policy.mlp_extractor.policy_net = nn.Sequential(*neu).to(policy.device)
    policy.optimizer = policy.optimizer_class(policy.parameters(), lr=lr, **policy.optimizer_kwargs)


def lade_actor(policy, start, temperatur):
    """DQN-Netz als Startpunkt der Policy: Logits = Q / temperatur (gleiche Rangfolge wie das DQN, also gleiches
    gieriges Spiel). Der Kritiker startet zufaellig. start: Pfad oder MLP."""
    alt = start if isinstance(start, MLP) else MLP.aus_json(start)
    schichten = [m for m in policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)] + [policy.action_net]
    assert [s.out_features for s in schichten] == list(alt.groessen[1:]), 'Netzbreiten passen nicht zum Startmodell'
    with torch.no_grad():
        for k, (s, W, b) in enumerate(zip(schichten, alt.W, alt.b)):
            f = 1.0 / temperatur if k == len(schichten) - 1 else 1.0
            s.weight.copy_(torch.from_numpy(W.T * f))
            s.bias.copy_(torch.from_numpy(b * f))


class UeberlappPPO(MaskablePPO):
    """MaskablePPO, das Spielen und Lernen ueberlappt (T8, 09.12.2026).

    Normal wartet das Spielen (Node), waehrend PPO lernt, und umgekehrt. Hier sammelt ein Hintergrund-Thread den
    naechsten Rollout mit einer Kopie der Policy, waehrend train() auf dem vorigen lernt. Die Daten sind damit ein
    Update alt; log_probs und Werte stammen von der Kopie, die wirklich gespielt hat, also stimmt das PPO-Verhaeltnis.
    Aufgaben, die die gelernten Gewichte aendern (Ende des Kritiker-Vorlaufs), laufen ueber hauptfaden_aufgaben
    im Haupt-Thread vor dem naechsten train()."""

    ueberlappen = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_ueberlapp()

    def _init_ueberlapp(self):
        self.hauptfaden_aufgaben = []
        self.verhalten = None          # Policy-Kopie, mit der gerade gespielt wird
        self._faden = None
        self._faden_ergebnis = None
        self._puffer2 = None
        self._kopie = None

    @classmethod
    def load(cls, *args, **kwargs):
        m = super().load(*args, **kwargs)
        m._init_ueberlapp()
        return m

    def _sammle(self, politik, env, callback, puffer, n_schritte):
        """collect_rollouts von MaskablePPO 2.9 mit fester Policy (ohne Zeitlimit-Bootstrap: Partien enden echt)."""
        politik.set_training_mode(False)
        puffer.reset()
        callback.on_rollout_start()
        n = 0
        while n < n_schritte:
            with torch.no_grad():
                masken = get_action_masks(env)
                aktionen, werte, log_p = politik(obs_as_tensor(self._last_obs, self.device), action_masks=masken)
            aktionen = aktionen.cpu().numpy()
            neue_obs, belohnungen, dones, infos = env.step(aktionen)
            self.num_timesteps += env.num_envs
            callback.update_locals(dict(infos=infos, dones=dones))
            if not callback.on_step():
                return False
            n += 1
            puffer.add(self._last_obs, aktionen.reshape(-1, 1), belohnungen, self._last_episode_starts, werte, log_p,
                       action_masks=masken)
            self._last_obs, self._last_episode_starts = neue_obs, dones
        with torch.no_grad():
            werte = politik.predict_values(obs_as_tensor(neue_obs, self.device))
        puffer.compute_returns_and_advantage(last_values=werte, dones=dones)
        callback.on_rollout_end()
        return True

    def _starte_hintergrund(self, env, callback, n_schritte):
        # eine dauerhafte Kopie, je Rollout mit den aktuellen Gewichten ueberschrieben (deepcopy einer gerade
        # trainierten Policy scheitert an Nicht-Blatt-Tensoren)
        if self._kopie is None:
            self._kopie = copy.deepcopy(self.policy)
        self._kopie.load_state_dict(self.policy.state_dict())
        self.verhalten = self._kopie
        puffer = self._puffer2

        def lauf():
            try:
                self._faden_ergebnis = self._sammle(self.verhalten, env, callback, puffer, n_schritte)
            except BaseException as e:      # im Haupt-Thread erneut werfen
                self._faden_ergebnis = e
        self._faden = threading.Thread(target=lauf, daemon=True)
        self._faden.start()

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps, use_masking=True):
        if not self.ueberlappen:
            self.verhalten = self.policy
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps, use_masking)
        if self._faden is None:            # erster Rollout: ohne Ueberlappung
            self.verhalten = self.policy
            if not self._sammle(self.policy, env, callback, rollout_buffer, n_rollout_steps):
                return False
            self._puffer2 = copy.deepcopy(rollout_buffer)
            self._kopie = copy.deepcopy(self.policy)      # noch vor dem ersten train(): nur Blatt-Tensoren
        else:
            self._faden.join()
            if isinstance(self._faden_ergebnis, BaseException):
                raise self._faden_ergebnis
            if not self._faden_ergebnis:
                self._faden = None
                return False
            self.rollout_buffer, self._puffer2 = self._puffer2, self.rollout_buffer
        self._starte_hintergrund(env, callback, n_rollout_steps)    # spielt, waehrend train() lernt
        return True

    def train(self):
        while self.hauptfaden_aufgaben:
            self.hauptfaden_aufgaben.pop(0)()
        super().train()


class Protokoll(BaseCallback):
    def __init__(self, ordner, vec, pool, selbst_alle, selbst_gewicht, selbst_max, ende, max_spiele, vorlauf):
        super().__init__()
        self.max_spiele, self.vorlauf = max_spiele, vorlauf
        self.ordner, self.vec, self.pool = ordner, vec, list(pool)
        self.selbst_alle, self.selbst_gewicht, self.selbst_max, self.ende = selbst_alle, selbst_gewicht, selbst_max, ende
        self.selbst = []
        self.naechstes_selbst = selbst_alle
        self.partien = 0
        self.t0 = time.time()
        self._neu()
        self.datei = open(os.path.join(ordner, 'verlauf.csv'), 'w', newline='')
        self.csv = csv.writer(self.datei)
        self.csv.writerow(['zeit_min', 'schritte', 'partien', 'partien_h', 'sieg2', 'sieg3', 'sieg4', 'n2', 'n3', 'n4',
                           'runden', 'abbrueche', 'entropie', 'kl', 'clip', 'v_verlust', 'erkl_var', 'pool_selbst'])

    def _neu(self):
        self.s = defaultdict(lambda: [0, 0])
        self.runden, self.abbrueche = [], 0

    def _on_step(self):
        for info, fertig in zip(self.locals['infos'], self.locals['dones']):
            if fertig and 'sieg' in info:
                self.s[info['spieler']][0] += info['sieg']
                self.s[info['spieler']][1] += 1
                self.runden.append(info['runden'])
                self.abbrueche += bool(info['abbruch'])
                self.partien += 1
        return time.time() < self.ende and self.partien < self.max_spiele

    def _actor(self):
        p = self.model.policy
        return list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters())

    def _on_training_start(self):
        if self.vorlauf:      # Kritiker-Vorlauf: Actor eingefroren, nur der Kritiker lernt (Adam ueberspringt Parameter ohne Gradient)
            for t in self._actor():
                t.requires_grad_(False)
            print(f'Kritiker-Vorlauf: Actor eingefroren fuer {self.vorlauf} Schritte', flush=True)

    def _on_rollout_end(self):
        lg = self.model.logger.name_to_value      # Werte des letzten Lernschritts
        minuten = (time.time() - self.t0) / 60
        q = {n: (self.s[n][0] / self.s[n][1] if self.s[n][1] else float('nan')) for n in (2, 3, 4)}
        self.csv.writerow([f'{minuten:.1f}', self.num_timesteps, self.partien, round(self.partien / max(minuten, 1e-9) * 60),
                           *(f'{q[n]:.3f}' for n in (2, 3, 4)), *(self.s[n][1] for n in (2, 3, 4)),
                           f'{np.mean(self.runden):.1f}' if self.runden else '', self.abbrueche,
                           f"{-lg.get('train/entropy_loss', float('nan')):.3f}", f"{lg.get('train/approx_kl', float('nan')):.4f}",
                           f"{lg.get('train/clip_fraction', float('nan')):.3f}", f"{lg.get('train/value_loss', float('nan')):.4f}",
                           f"{lg.get('train/explained_variance', float('nan')):.3f}", len(self.selbst)])
        self.datei.flush()
        print(f'{minuten:6.1f} min  {self.num_timesteps:>9} Schritte  {self.partien:>7} Partien  '
              f'Sieg 2/3/4: {100 * q[2]:4.1f} / {100 * q[3]:4.1f} / {100 * q[4]:4.1f} %  '
              f"Entropie {-lg.get('train/entropy_loss', float('nan')):.2f}", flush=True)
        self._neu()
        if self.vorlauf and self.num_timesteps >= self.vorlauf:
            self.vorlauf = 0
            schritte = self.num_timesteps

            def auftauen():               # im Haupt-Thread vor dem naechsten train(), nicht waehrend des Lernens
                for t in self._actor():
                    t.requires_grad_(True)
                print(f'Kritiker-Vorlauf beendet nach {schritte} Schritten, Actor lernt', flush=True)
            self.model.hauptfaden_aufgaben.append(auftauen)
        if self.selbst_alle and self.num_timesteps >= self.naechstes_selbst:
            self.naechstes_selbst += self.selbst_alle
            pfad = os.path.join(self.ordner, f'selbst_{len(self.selbst) + 1:03d}.json')
            als_mlp(self.model.verhalten or self.model.policy).exportiere_json(pfad, {'herkunft': 'train_ppo selbst', 'schritte': self.num_timesteps})
            self.selbst = (self.selbst + [pfad])[-self.selbst_max:]
            g = self.selbst_gewicht / len(self.selbst)
            self.vec.pool_setzen([(p, w * (1 - self.selbst_gewicht)) for p, w in self.pool] + [(p, g) for p in self.selbst])

    def _on_training_end(self):
        self.datei.close()


def lies_pool(eintraege):
    pool = []
    for e in eintraege:
        pfad, _, g = e.rpartition(':') if e.count(':') and not e.endswith('.json') else (e, '', '1')
        pool.append((pfad, float(g)))
    s = sum(g for _, g in pool)
    return [(p, g / s) for p, g in pool]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--minuten', type=float, default=60)
    p.add_argument('--stunden', type=float, help='statt --minuten (so ruft kaggle_start.py auf)')
    p.add_argument('--schritte', type=int, default=10**10, help='obere Grenze Lerner-Entscheidungen')
    p.add_argument('--stufe', type=int, default=2)
    p.add_argument('--variante', default='original')
    p.add_argument('--spieler', default='2,3,4,4')
    p.add_argument('--prozesse', type=int, default=2)
    p.add_argument('--envs', type=int, default=32, help='Partien je Prozess')
    p.add_argument('--pool', nargs='+', default=['regel:1'], help="Gegner 'pfad:gewicht' oder 'regel:gewicht'")
    p.add_argument('--selbst-alle', type=int, default=0, help='alle N Schritte eigene Kopie in den Pool (0 = aus)')
    p.add_argument('--selbst-gewicht', type=float, default=0.5, help='Anteil der eigenen Kopien am Pool')
    p.add_argument('--selbst-max', type=int, default=8)
    p.add_argument('--breite', help='versteckte Schichten, z.B. 512,512 (Standard 256,256 bzw. die des Startmodells; '
                   'breiter als das Startmodell -> Net2Net-Verbreiterung, gleiches Spiel am Anfang)')
    p.add_argument('--start-modell', help='DQN-Netz (JSON) als Startpunkt der Policy; Breite wird uebernommen')
    p.add_argument('--fortsetzen', help='ppo_final.zip eines frueheren Laufs: Policy, Kritiker und Optimierer weiter nutzen '
                   '(kein Kritiker-Vorlauf noetig). --start-modell bleibt fuer Pool/Pruefung (start_modell.json)')
    p.add_argument('--tz-fest', type=int, help='Spezialisten-Test: Lerner darf nur diese Transitionszahl (1..20) waehlen; '
                   'exportierte Netze waehlen sie ebenfalls immer')
    p.add_argument('--privat', action='store_true',
                   help='asymmetrischer Kritiker: Kritiker sieht verdeckte Infos der Gegner, Policy nicht (H2)')
    p.add_argument('--start-temperatur', type=float, default=0.01,
                   help='Logits = Q/T; 0,01: bester Zug im Mittel 72 %% (0,05 nur 43 %%), gemessen am 512er 05.12.2026')
    p.add_argument('--kritiker-vorlauf', type=int, default=None,
                   help='so viele Schritte lernt anfangs nur der Kritiker (Standard: 200000 mit --start-modell, sonst 0)')
    p.add_argument('--max-spiele', type=int, default=10**12, help='Partien-Budget (fairer A/B wie train_nacht.py)')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--n-steps', type=int, default=128, help='Schritte je Partie-Bahn pro Rollout')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--epochen', type=int, default=4)
    p.add_argument('--gamma', type=float, default=0.997)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--entropie', type=float, default=0.01)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--target-kl', type=float, default=None)
    p.add_argument('--ohne-ueberlappung', action='store_true',
                   help='Spielen und Lernen nacheinander (wie bis 09.12.2026); Standard: ueberlappt (T8)')
    p.add_argument('--cpu', action='store_true', help='GPU nicht nutzen, auch wenn vorhanden')
    p.add_argument('--torch-threads', type=int, default=1)
    p.add_argument('--pruef-gegner', nargs='*', default=['regel'], help="'regel' und/oder Modell-JSONs; leer = keine Pruefung")
    p.add_argument('--pruef-spiele', type=int, default=300)
    p.add_argument('--seed', type=int, default=1)
    a, unbekannt = p.parse_known_args()
    if unbekannt:     # kaggle_lauf/kaggle_start schicken DQN-Optionen mit (--backend, --ohne-app-export, ...)
        print('ignoriert (nur fuer DQN):', ' '.join(unbekannt), flush=True)
    if a.stunden:
        a.minuten = 60 * a.stunden
    global TZ_FEST
    TZ_FEST = a.tz_fest
    if a.fortsetzen and a.privat:
        sys.exit('--fortsetzen mit --privat geht nicht (anderer Netzaufbau)')
    if a.kritiker_vorlauf is None:
        a.kritiker_vorlauf = 200_000 if a.start_modell and not a.fortsetzen else 0

    ordner = os.path.join(HIER, 'ergebnisse', a.name)
    if os.path.exists(ordner) and os.listdir(ordner):
        sys.exit(f'{ordner} existiert schon und ist nicht leer – Ergebnisse werden nie ueberschrieben')
    os.makedirs(ordner, exist_ok=True)        # leer anlegen darf kaggle_start.py vorher
    torch.set_num_threads(a.torch_threads)
    ende = time.time() + 60 * a.minuten
    spieler = [int(x) for x in a.spieler.split(',')]
    pool = lies_pool(a.pool)
    breite = [int(x) for x in a.breite.split(',')] if a.breite else None
    start_netz = None
    if a.start_modell and not a.fortsetzen:
        start_netz = MLP.aus_json(a.start_modell)
        alt_breite = list(start_netz.groessen[1:-1])
        if breite is None:
            breite = alt_breite
        elif breite != alt_breite:
            start_netz = start_netz.verbreitert(breite, seed=a.seed)
            print(f'Startmodell verbreitert {alt_breite} -> {breite} (Net2Net, Ausgaenge neuer Neuronen 0)', flush=True)
    breite = breite or [256, 256]
    with open(os.path.join(ordner, 'befehl.txt'), 'w') as f:
        f.write(repr(vars(a)) + '\n')

    vec = ViriaVecEnv(a.prozesse, a.envs, spieler if len(spieler) > 1 else spieler[0], a.stufe, a.variante, pool, a.seed,
                      privat=a.privat, tz_fest=a.tz_fest)
    print(f'{vec.num_envs} Partien parallel, Beobachtung {vec.observation_space.shape[0]} (Policy {vec.actor_dim}), '
          f'{vec.action_space.n} Aktionen, Pool {pool}, Netz {breite}', flush=True)
    geraet = 'cpu' if a.cpu or not torch.cuda.is_available() else 'cuda'
    if a.fortsetzen:
        # Hyperparameter kommen aus diesem Aufruf, Gewichte und Adam-Zustand aus der Datei
        modell = UeberlappPPO.load(a.fortsetzen, env=vec, device=geraet, custom_objects=dict(
            learning_rate=a.lr, lr_schedule=lambda _: a.lr, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochen,
            gamma=a.gamma, gae_lambda=a.gae_lambda, ent_coef=a.entropie, clip_range=lambda _: a.clip, target_kl=a.target_kl,
            seed=a.seed))
        modell.set_random_seed(a.seed)
        breite = [m.out_features for m in modell.policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)]
        print(f'fortgesetzt aus {a.fortsetzen} (Netz {breite}, bisher {modell.num_timesteps} Schritte)', flush=True)
    else:
        modell = UeberlappPPO('MlpPolicy', vec, learning_rate=a.lr, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochen,
                             gamma=a.gamma, gae_lambda=a.gae_lambda, ent_coef=a.entropie, clip_range=a.clip,
                             target_kl=a.target_kl, policy_kwargs=dict(net_arch=dict(pi=breite, vf=breite), activation_fn=nn.ReLU),
                             device=geraet, seed=a.seed, verbose=0)
    modell.ueberlappen = not a.ohne_ueberlappung
    if a.privat:
        actor_nur_sichtbar(modell.policy, vec.actor_dim, a.lr)
    if start_netz is not None:
        lade_actor(modell.policy, start_netz, a.start_temperatur)
    cb = Protokoll(ordner, vec, pool, a.selbst_alle, a.selbst_gewicht, a.selbst_max, ende, a.max_spiele, a.kritiker_vorlauf)
    try:
        modell.learn(total_timesteps=a.schritte, callback=cb)
    except KeyboardInterrupt:
        print('abgebrochen – speichere', flush=True)
    vec.close()

    modell.save(os.path.join(ordner, 'ppo_final.zip'))
    netz = als_mlp(modell.policy)
    meta = {'herkunft': f'train_ppo {a.name}', 'variante': a.variante, 'stufe': a.stufe,
            'schritte': int(modell.num_timesteps), 'spiele': cb.partien}
    for datei in ('modell_final.json', 'bestes.json'):          # bestes.json: so findet auswerten.py den Lauf
        netz.exportiere_json(os.path.join(ordner, datei), meta)
    print(f'gespeichert: {ordner}/bestes.json  ({cb.partien} Partien, {modell.num_timesteps} Schritte)', flush=True)

    from bewerte_modell import miss
    for gegner in a.pruef_gegner:
        for n in (2, 3, 4):
            q, pm, runden = miss(netz, n, a.pruef_spiele, gegner, a.variante, prozesse=a.prozesse)
            zeile = f'Pruefung gegen {gegner}, {n} Spieler: {100 * q:5.1f} % +- {100 * pm:.0f}  ({runden:.1f} Runden)'
            print(zeile, flush=True)
            with open(os.path.join(ordner, 'pruefung.txt'), 'a', encoding='utf-8') as f:
                f.write(zeile + '\n')


if __name__ == '__main__':
    main()
