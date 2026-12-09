"""Kritiker (Wertnetz V(s)) eines PPO-Laufs als App-JSON exportieren: liefert die Gewinnchance des staerksten Bots.

    python training/kritiker_export.py training/modelle_archiv/ppohaupt1-ppo.zip public/models/original-kritiker.json

Format wie die anderen Netze (MLP, ReLU, lineare Ausgabe), aber nur EIN Ausgang: V(s) aus Sicht des Spielers,
dessen Beobachtung (observe) hineingeht. Belohnung im Training: Sieg +1, sonst -1/(n-1) -> Gewinnchance
p = ((n-1) V + 1) / n (wie winChance in src/ui/Thoughts.tsx). Die App waehlt das Netz ueber index.json (rolle "kritiker").
"""
import os
import sys

from torch import nn

from nn import MLP


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    quelle, ziel = sys.argv[1:]
    from sb3_contrib import MaskablePPO
    m = MaskablePPO.load(quelle, device='cpu')
    p = m.policy
    schichten = [x for x in p.mlp_extractor.value_net if isinstance(x, nn.Linear)] + [p.value_net]
    netz = MLP([schichten[0].in_features] + [s.out_features for s in schichten])
    netz.W = [s.weight.detach().numpy().T.copy() for s in schichten]
    netz.b = [s.bias.detach().numpy().copy() for s in schichten]
    lauf = os.path.basename(os.path.dirname(os.path.abspath(quelle))) if quelle.endswith('ppo_final.zip') else os.path.basename(quelle)
    netz.exportiere_json(ziel, {'herkunft': f'kritiker {lauf}', 'rolle': 'kritiker', 'schritte': int(m.num_timesteps)})
    print(f'{quelle} -> {ziel}  Netz {netz.groessen}')


if __name__ == '__main__':
    main()
