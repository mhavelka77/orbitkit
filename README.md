# OrbitKit

A real-physics 2D N-body gravity sandbox and solar-system simulator. Runs entirely in the browser — no build step, no backend.

## Live demo

→ Deployed via GitHub Pages (URL added after first deploy).

## Run locally

Either open `index.html` directly, or for a more reliable experience:

```sh
python3 -m http.server 8765
# then open http://localhost:8765
```

## Files

- `index.html` — markup
- `styles.css` — Mission Control theme
- `app.js` — physics, camera, predictor, renderer, scenarios, UI

## Physics notes

- Real-world SI units throughout (m, kg, s).
- Velocity-Verlet integrator (symplectic, energy-preserving over orbits).
- Plummer-style force softening at the physical-radius scale to prevent
  close-encounter blow-ups at high time-warp.
- Adaptive substepping per frame: max-safe-dt heuristic from fastest pair,
  capped at 2000 sub-steps.
- Two-body Keplerian element extraction (a, e, period, apo/peri, type)
  using the dominant attractor.

## Scenarios

Inner Solar System · Full Solar System · Earth–Moon Trans-Lunar · Jupiter
Slingshot · Binary Stars · Three-Body Figure-8 · Empty Sandbox.
