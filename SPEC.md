# Viria – digital edition (v1 spec)

Source: original rules `viria - edit 2.tex` (2011), card list `Weihnachtsversion.tex`,
notes `Notizen.txt`, board `board11.png` (Dropbox `/Bernhard/Viria`).

## Product
- PWA (installable on Android, offline), landscape layout, English UI.
- v1: one human vs 1–3 bots (2–4 players). One solid bot level; smarter AI later.
- Architecture ready for online multiplayer: pure, serializable game engine
  (`applyAction(state, playerId, action)`), per-player redacted views, seeded RNG.
- Look: the original ballpoint drawings on a paper/sketchbook style.
- Gift touches: dedication screen, preset player name/colour, photos of the 2011 prototype.
- Animated d20, subtle sound effects, in-game rule hints, game log.
- Victory points to win: configurable (default 8).

## Rules decisions (where the 2011 rules were open)
1. Everyone starts with 1 infected, 1 productive, 1 latent T-cell → 1 VP at start.
2. Win immediately when reaching the target.
3. Half of the viruses on a dendritic cell → rounded down to the lymph node
   (director: +2 to lymph, −2 to house).
4. Odd virus left in the lymph node stays there.
5. Transmission: a bid needs ≥1 virus to win; the director's mutation points count too.
6. Mutation points are always placed on a phase bubble (no reserve); no cap per bubble.
7. Pre-Exposure Prophylaxis / Remove Super Virus last until the player who played/drew
   it is director again.
8. Empty deck → reshuffle discard pile, at most once per director turn (if the deck runs out
   again, e.g. only treatments are left, the director draws no further card). No hand limit. No starting hand.
9. 35 tokens per player is a hard limit (empty bag → nothing to produce/place).
10. Transition: roll < number → productive, > number → latent, = number → free choice;
    each mutation point widens the free-choice band by ±1.
11. Super viruses: max 2 per player; first needs 2 VP, second 5 VP; cost 5 viruses +
    4 mutation points (director / Director's Bonus: 3).
12. Personal cards are played any time between the director drawing and choosing the
    phase. Protection reactions appear as a popup for the human.
13. Notes from 2011: removed super virus doesn't count as VP; superinfection can't use the
    lymph node, attack mutations count, no director bonus; Virus Takeover — name amounts
    first, bad luck if the player has fewer; Director's Bonus not for transmission;
    nullified Antibody response protects everyone.
14. Producing is optional: a player may end their production turn without producing (only the
    Protease Inhibitor forces one production). Keeping a productive cell for one's own director
    turn (Focus on Mutation) is a real strategy, so the app never produces automatically.

## Deck (48)
Treatments (1 each): Antibody Immune Response, Reverse-Transcriptase Inhibitor,
Protease Inhibitor, Auranofin, CTL Immune Response, Pre-Exposure Prophylaxis,
Post-Exposure Prophylaxis.
Personal: Virus Rebound ×2, Personal Latency ×3, Spontaneous Infection ×2,
Positive/Negative Attack Mutation ×2 each, Positive/Negative Production Mutation ×2 each,
Spontaneous Activation ×4, Remove Super Virus ×3, Protection ×5, Superinfection ×4,
Virus Takeover ×4, Resistance Mutation ×3, Director's Bonus ×3.
Resistance costs: Infected T-cells 2 MP + 3 V, viruses in house 3 MP + 5 V,
Latent T-cells 4 MP + 7 V.

## Variants (added 30.11.)
- **Minimal**: no personal cards, no treatments.
- **Basic 2011**: the simplified version of the 2011 manual — no transmission phase, no dendritic cells.
- **Original**: full rules.
- **Standstill (Minimal only)**: if no player has viruses (house or dendritic cells), infected or productive
  cells left, nobody can act again → the game ends; most victory points win (tie: more latent cells, then
  seat order from the director). With cards this cannot happen for good (rescue cards keep coming).
  Note: with rule bots ~1 in 5 Minimal games ends this way — a candidate for a rule tweak.
