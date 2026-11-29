# Viria

A board game about the trade-off of HIV between production and latency — designed in 2011,
now a Progressive Web App for Android (landscape). Play against 1–3 computer opponents.

**Play:** https://bernhardkonrad.github.io/viria/

## Install on an Android phone
1. Open the link above in **Chrome**.
2. Menu ⋮ → **Install app** (or "Add to Home screen").
3. Start Viria from the home screen — it runs fullscreen and works offline.

## Development
```
npm install
npm run dev      # local dev server
npm test         # rules tests + 120 simulated bot games
npm run build    # production build (dist/)
```
Pushing to `main` deploys to GitHub Pages automatically.

- `src/engine/` — pure, serializable game engine (rules, cards, bots); ready for online multiplayer.
- `src/ui/` — React UI. `src/gift.ts` — dedication and preset player.
- `SPEC.md` — rule decisions for this digital edition.
