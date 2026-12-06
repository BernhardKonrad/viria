"""Zeitanteile im PPO-Training auf der Zielmaschine: Umgebung (Node), Masken, Policy, Lernen.

Laeuft mehrere Einstellungen nacheinander auf demselben Rechner (Kaggle-Rechner streuen stark):
    python -E training/kaggle/kaggle_lauf.py starten --name ppotempo1 --stunden 1 --skript ppo_tempo.py         --zusatz <a.json> <b.json> --modelle modelle/a.json modelle/b.json --threads 1,2,3,4 [--gpu-auch]
Ergebnis: ergebnisse/<name>/tempo.csv"""
import sys, time, argparse
import os, csv
import torch, numpy as np
from torch import nn
from train_ppo import lies_pool, lade_actor     # installiert sb3-contrib bei Bedarf (Kaggle)
from sb3_contrib import MaskablePPO
from viria_gym import ViriaVecEnv
p = argparse.ArgumentParser()
p.add_argument('--prozesse', type=int, default=3); p.add_argument('--envs', type=int, default=32)
p.add_argument('--threads', default='1,2'); p.add_argument('--rollouts', type=int, default=4)
p.add_argument('--name', default='ppotempo'); p.add_argument('--modelle', nargs=2, required=True)
p.add_argument('--gpu-auch', action='store_true', help='zusaetzlich Lernen auf der GPU messen (falls vorhanden)')
p.add_argument('--n-steps', type=int, default=128); p.add_argument('--batch', type=int, default=1024)
p.add_argument('--epochen', type=int, default=4)
a, _ = p.parse_known_args()
HIER = os.path.dirname(os.path.abspath(__file__))
ordner = os.path.join(HIER, 'ergebnisse', a.name); os.makedirs(ordner, exist_ok=True)
pool = lies_pool([a.modelle[0] + ':0.5', a.modelle[1] + ':0.5'])
geraete = [('cpu', int(t)) for t in a.threads.split(',')]
if a.gpu_auch and torch.cuda.is_available():
    geraete += [('cuda', 1), ('cuda', 2)]
print('Rechner:', os.cpu_count(), 'Kerne, GPU:', torch.cuda.is_available(), flush=True)
neu = not os.path.exists(os.path.join(ordner, 'tempo.csv'))
f = open(os.path.join(ordner, 'tempo.csv'), 'a', newline='')
w = csv.writer(f)
if neu:
    w.writerow(['geraet', 'threads', 'prozesse', 'envs', 'n_steps', 'gesamt_s', 'env_s', 'lernen_s', 'rest_s', 'schritte_s'])
for geraet, threads in geraete:
    torch.set_num_threads(threads)
    vec = ViriaVecEnv(a.prozesse, a.envs, [2, 3, 4, 4], 2, 'original', pool, 7)
    m = MaskablePPO('MlpPolicy', vec, learning_rate=3e-5, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochen,
                    policy_kwargs=dict(net_arch=dict(pi=[512, 512], vf=[512, 512]), activation_fn=nn.ReLU), device=geraet, seed=7)
    lade_actor(m.policy, a.modelle[0], 1.0)
    T = dict(env=0.0, lernen=0.0)
    sw, tr = vec.step_wait, m.train
    def sw2(sw=sw):
        t = time.time(); r = sw(); T['env'] += time.time() - t; return r
    def tr2(tr=tr):
        t = time.time(); r = tr(); T['lernen'] += time.time() - t; return r
    vec.step_wait, m.train = sw2, tr2
    t0 = time.time()
    m.learn(total_timesteps=a.rollouts * a.n_steps * vec.num_envs)
    ges = time.time() - t0
    rest = ges - sum(T.values())
    sps = a.rollouts * a.n_steps * vec.num_envs / ges
    w.writerow([geraet, threads, a.prozesse, a.envs, a.n_steps, round(ges, 1), round(T['env'], 1), round(T['lernen'], 1), round(rest, 1), round(sps)])
    f.flush()
    print(f'{geraet} T{threads} P{a.prozesse} E{a.envs}: gesamt {ges:.1f}s  env {T["env"]:.1f}s  lernen {T["lernen"]:.1f}s  rest {rest:.1f}s  -> {sps:.0f} Schritte/s', flush=True)
    vec.close()
print('Fertig.', flush=True)
