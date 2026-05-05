/* ============================================================
   OrbitKit  —  N-body Solar System Sandbox
   Real units (m, kg, s).  Velocity-Verlet integrator.
   ============================================================ */

(() => {
'use strict';

// ============================================================
// 1. CONSTANTS  (real-world SI)
// ============================================================
const G            = 6.67430e-11;          // gravitational constant
const AU           = 1.495978707e11;       // 1 astronomical unit, m
const DAY          = 86400;                // s
const YEAR         = 365.25 * DAY;
const J2000_MS     = Date.UTC(2000, 0, 1, 12, 0, 0);  // epoch reference

const SOLAR_MASS   = 1.98892e30;
const EARTH_MASS   = 5.972e24;
const MOON_MASS    = 7.342e22;
const JUPITER_MASS = 1.898e27;

// Used for "fit" zoom + clamps
const MIN_SCALE    = 1e-15;   // px / m  (zoomed waaay out)
const MAX_SCALE    = 1e2;     // px / m  (zoomed into a meter)


// ============================================================
// 2. BODY  +  WORLD STATE
// ============================================================
let nextId = 1;
class Body {
  constructor(opts) {
    this.id        = nextId++;
    this.name      = opts.name || 'Body ' + this.id;
    this.type      = opts.type || 'planet';     // sun, planet, moon, asteroid, comet, spacecraft, star
    this.mass      = opts.mass;                 // kg
    this.radius    = opts.radius;               // m  (physical)
    this.color     = opts.color || '#9ec1ff';
    this.glowColor = opts.glowColor || opts.color || '#9ec1ff';
    this.x         = opts.x;
    this.y         = opts.y;
    this.vx        = opts.vx || 0;
    this.vy        = opts.vy || 0;
    this.ax        = 0;
    this.ay        = 0;
    this.atmosphere   = !!opts.atmosphere;       // halo flag
    this.atmosphereColor = opts.atmosphereColor || '#7ec3ff';
    this.luminous = !!opts.luminous;             // emits light (sun, stars)
    this.alive     = true;
    this.trail     = [];                         // ring buffer of past positions
    this.maxTrail  = opts.maxTrail || 600;
    this.trailEvery = 0;                         // counter
    this.minDisplayPx = opts.minDisplayPx || 3;  // smallest screen radius
    this.parentHint = opts.parent || null;       // optional name of dominant body
    this.userAdded = !!opts.userAdded;
  }
}

const world = {
  bodies: [],
  simTime: 0,             // seconds since scenario start
  startEpochMs: J2000_MS, // wall-clock anchor for the scenario
  paused: false,
  timeWarp: 1,            // sim seconds per real second
  lastWarp: 1,            // remember last non-zero warp
  selectedId: null,
  hoveredId: null,
  followId: null,
  scenarioId: 'inner_solar',
};


// ============================================================
// 3. PHYSICS
// ============================================================
function computeAccelerations(bodies) {
  const n = bodies.length;
  for (let i = 0; i < n; i++) { bodies[i].ax = 0; bodies[i].ay = 0; }
  for (let i = 0; i < n; i++) {
    const a = bodies[i];
    if (!a.alive) continue;
    for (let j = i + 1; j < n; j++) {
      const b = bodies[j];
      if (!b.alive) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const r2 = dx * dx + dy * dy;
      // Plummer-like softening at the physical-radius scale.  When bodies
      // overlap (close encounter / tunneling) gravity stays finite — the
      // collision pass downstream merges them.  ε² is half the larger radius.
      const eps = (a.radius > b.radius ? a.radius : b.radius) * 0.5 + 1;
      const r2soft = r2 + eps * eps;
      const inv_r3 = 1 / (r2soft * Math.sqrt(r2soft));
      const fxOverM = G * dx * inv_r3;
      const fyOverM = G * dy * inv_r3;
      a.ax += b.mass * fxOverM;  a.ay += b.mass * fyOverM;
      b.ax -= a.mass * fxOverM;  b.ay -= a.mass * fyOverM;
    }
  }
}

// Velocity-Verlet step (symplectic, energy-preserving for orbits).
// Caller must have valid accelerations going in; we leave them valid going out.
function stepVerlet(bodies, dt) {
  const n = bodies.length;
  for (let i = 0; i < n; i++) {
    const b = bodies[i]; if (!b.alive) continue;
    b.vx += 0.5 * b.ax * dt;
    b.vy += 0.5 * b.ay * dt;
    b.x  += b.vx * dt;
    b.y  += b.vy * dt;
  }
  computeAccelerations(bodies);
  for (let i = 0; i < n; i++) {
    const b = bodies[i]; if (!b.alive) continue;
    b.vx += 0.5 * b.ax * dt;
    b.vy += 0.5 * b.ay * dt;
  }
}

// Detect & resolve collisions by perfectly inelastic merge — keeps the more massive body.
function resolveCollisions(bodies) {
  const n = bodies.length;
  let merged = false;
  for (let i = 0; i < n; i++) {
    const a = bodies[i]; if (!a.alive) continue;
    for (let j = i + 1; j < n; j++) {
      const b = bodies[j]; if (!b.alive) continue;
      const dx = b.x - a.x, dy = b.y - a.y;
      const rSum = a.radius + b.radius;
      if (dx * dx + dy * dy < rSum * rSum) {
        const big   = a.mass >= b.mass ? a : b;
        const small = a.mass >= b.mass ? b : a;
        const M = big.mass + small.mass;
        big.x  = (big.x  * big.mass + small.x  * small.mass) / M;
        big.y  = (big.y  * big.mass + small.y  * small.mass) / M;
        big.vx = (big.vx * big.mass + small.vx * small.mass) / M;
        big.vy = (big.vy * big.mass + small.vy * small.mass) / M;
        big.mass = M;
        big.radius = Math.cbrt(big.radius ** 3 + small.radius ** 3);
        small.alive = false;
        showTip(`💥 ${small.name} crashed into ${big.name}!`, 3500);
        merged = true;
        if (world.selectedId === small.id) world.selectedId = big.id;
        if (world.followId   === small.id) world.followId   = big.id;
      }
    }
  }
  if (merged) world.bodies = world.bodies.filter(b => b.alive);
}

// Heuristic max safe dt — keeps fastest pair from clipping through.
function maxSafeDt(bodies) {
  let worst = 0;
  for (let i = 0; i < bodies.length; i++) {
    const a = bodies[i];
    for (let j = i + 1; j < bodies.length; j++) {
      const b = bodies[j];
      const dx = b.x - a.x, dy = b.y - a.y;
      const dvx = b.vx - a.vx, dvy = b.vy - a.vy;
      const r = Math.sqrt(dx*dx + dy*dy);
      if (r < 1) continue;
      const v = Math.sqrt(dvx*dvx + dvy*dvy) + 1;
      const rate = v / r + Math.sqrt(G * (a.mass + b.mass) / (r*r*r));
      if (rate > worst) worst = rate;
    }
  }
  return worst > 0 ? 0.01 / worst : 60;
}

// Pick the body whose gravity dominates here (largest GM/r²).
function dominantAttractor(body, bodies) {
  let best = null, bestPull = 0;
  for (const b of bodies) {
    if (b === body || !b.alive) continue;
    const dx = b.x - body.x, dy = b.y - body.y;
    const r2 = dx*dx + dy*dy;
    if (r2 < 1) continue;
    const pull = G * b.mass / r2;
    if (pull > bestPull) { bestPull = pull; best = b; }
  }
  return best;
}

// Two-body Keplerian orbital elements relative to a primary.
function orbitalElements(body, primary) {
  const dx = body.x - primary.x;
  const dy = body.y - primary.y;
  const dvx = body.vx - primary.vx;
  const dvy = body.vy - primary.vy;
  const r = Math.sqrt(dx*dx + dy*dy);
  const v2 = dvx*dvx + dvy*dvy;
  const mu = G * (primary.mass + body.mass);
  const energy = v2 / 2 - mu / r;
  const h = dx * dvy - dy * dvx;             // specific ang. momentum (z)
  const ex = (v2 * dx - (dx * dvx + dy * dvy) * dvx) / mu - dx / r;
  const ey = (v2 * dy - (dx * dvx + dy * dvy) * dvy) / mu - dy / r;
  const e  = Math.sqrt(ex * ex + ey * ey);
  let a, period, apo, peri;
  if (Math.abs(energy) < 1e-20) {                   // parabolic
    a = Infinity; period = Infinity;
    peri = h*h / (2 * mu);
    apo  = Infinity;
  } else {
    a = -mu / (2 * energy);
    if (a > 0) {                                    // elliptic
      apo  = a * (1 + e);
      peri = a * (1 - e);
      period = 2 * Math.PI * Math.sqrt(a*a*a / mu);
    } else {                                        // hyperbolic
      apo  = Infinity;
      peri = a * (1 - e);   // negative a, e>1 → peri = |a|(e-1)
      period = Infinity;
    }
  }
  const argPeri = Math.atan2(ey, ex);
  const orbitType = energy < -1e-6 ? 'elliptic'
                  : energy > 1e-6  ? 'hyperbolic'
                  : 'parabolic';
  return { mu, r, v: Math.sqrt(v2), energy, h, a, e, period, apo, peri, argPeri, orbitType };
}


// ============================================================
// 4. CAMERA  (infinite pan + zoom)
// ============================================================
class Camera {
  constructor() { this.x = 0; this.y = 0; this.scale = 5e-9; }

  worldToScreen(wx, wy, W, H) {
    return [(wx - this.x) * this.scale + W / 2,
            (wy - this.y) * this.scale + H / 2];
  }
  screenToWorld(sx, sy, W, H) {
    return [(sx - W / 2) / this.scale + this.x,
            (sy - H / 2) / this.scale + this.y];
  }
  // Zoom keeping (sx,sy) in screen space anchored to its world point.
  zoomAt(sx, sy, factor, W, H) {
    const [wx, wy] = this.screenToWorld(sx, sy, W, H);
    let next = this.scale * factor;
    if (!Number.isFinite(next) || next <= 0) next = this.scale;
    this.scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, next));
    this.x = wx - (sx - W / 2) / this.scale;
    this.y = wy - (sy - H / 2) / this.scale;
  }
  panScreen(dxScreen, dyScreen) {
    this.x -= dxScreen / this.scale;
    this.y -= dyScreen / this.scale;
  }
  // Fit all bodies into the viewport.
  fitTo(bodies, W, H, paddingPct = 0.15) {
    if (!bodies.length) return;
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const b of bodies) {
      xmin = Math.min(xmin, b.x); xmax = Math.max(xmax, b.x);
      ymin = Math.min(ymin, b.y); ymax = Math.max(ymax, b.y);
    }
    const dx = Math.max(1, xmax - xmin);
    const dy = Math.max(1, ymax - ymin);
    this.x = (xmin + xmax) / 2;
    this.y = (ymin + ymax) / 2;
    const sx = (W * (1 - paddingPct)) / dx;
    const sy = (H * (1 - paddingPct)) / dy;
    this.scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, Math.min(sx, sy)));
  }
}
const cam = new Camera();


// ============================================================
// 5. PREDICTOR  (headless forward simulation)
// ============================================================
// Given a hypothetical new body and current world bodies, run an N-body
// forward simulation.  The new body is *included* in dynamics (full N+1
// gravity) but we don't pollute the live world — we work on a deep copy.
// Returns: { points: [[x,y],...], closest: [{name,dist,t},...], escape: bool }
function predictTrajectory(newOpts, bodies, opts = {}) {
  const horizon = opts.horizon || pickPredictionHorizon(newOpts, bodies);

  // Deep-copy bodies (small N — cheap).
  const sim = bodies.filter(b => b.alive).map(b => ({
    x: b.x, y: b.y, vx: b.vx, vy: b.vy,
    ax: 0, ay: 0, mass: b.mass, name: b.name, alive: true, radius: b.radius
  }));
  const probe = {
    x: newOpts.x, y: newOpts.y, vx: newOpts.vx, vy: newOpts.vy,
    ax: 0, ay: 0, mass: newOpts.mass || 1, name: '__probe__', alive: true,
    radius: newOpts.radius || 1
  };
  sim.push(probe);

  computeAccelerations(sim);

  // Pick step count adaptively so each step doesn't blow past stability.
  const safe = maxSafeDt(sim);
  const stepsRequested = opts.steps || 1500;
  const stepsForSafety = Math.ceil(horizon / safe);
  const steps = Math.max(stepsRequested, Math.min(8000, stepsForSafety));
  const dt    = horizon / steps;

  const pts = new Array(steps + 1);
  pts[0] = [probe.x, probe.y];

  // Track closest approach to each existing body.
  const closeTrack = {};
  for (const b of sim) if (b !== probe) closeTrack[b.name] = { dist: Infinity, t: 0 };

  let escaped = false;
  let crashed = null;

  for (let s = 1; s <= steps; s++) {
    stepVerlet(sim, dt);
    pts[s] = [probe.x, probe.y];

    // Closest-approach + crash detection.
    for (const b of sim) {
      if (b === probe || !b.alive) continue;
      const dx = b.x - probe.x, dy = b.y - probe.y;
      const r = Math.sqrt(dx*dx + dy*dy);
      if (r < closeTrack[b.name].dist) closeTrack[b.name] = { dist: r, t: s * dt };
      if (r < (b.radius + probe.radius)) {
        crashed = { name: b.name, t: s * dt };
        pts.length = s + 1;
        break;
      }
    }
    if (crashed) break;

    // Cull if it has clearly escaped the system.
    const px = probe.x, py = probe.y;
    const r0 = Math.sqrt(px*px + py*py);
    if (r0 > 1e15) { escaped = true; pts.length = s + 1; break; }
  }

  const closest = Object.entries(closeTrack)
    .map(([name, c]) => ({ name, ...c }))
    .sort((a, b) => a.dist - b.dist)
    .slice(0, 3);

  return { points: pts, closest, escaped, crashed, horizon, dt };
}

function pickPredictionHorizon(probe, bodies) {
  // Use a Keplerian estimate around the dominant attractor.
  const fakeBody = { x: probe.x, y: probe.y, vx: probe.vx, vy: probe.vy, mass: probe.mass };
  const primary = dominantAttractor(fakeBody, bodies);
  if (!primary) return 30 * DAY;
  const dx = fakeBody.x - primary.x, dy = fakeBody.y - primary.y;
  const r = Math.sqrt(dx*dx + dy*dy);
  const mu = G * primary.mass;
  const v2 = fakeBody.vx*fakeBody.vx + fakeBody.vy*fakeBody.vy;
  const energy = v2/2 - mu/r;
  if (energy >= 0) {                                  // unbound — predict by flight distance
    return Math.min(50 * YEAR, Math.max(DAY, 4 * r / Math.sqrt(v2 + 1)));
  }
  const a = -mu / (2 * energy);
  const T = 2 * Math.PI * Math.sqrt(a*a*a / mu);
  return Math.min(50 * YEAR, Math.max(60, 1.5 * T));
}


// ============================================================
// 6. SCENARIOS
// ============================================================
//  Helper: place a body in circular orbit around a primary at distance r.
//          Sign of v decides direction (positive = prograde, ccw on screen).
function circularOrbit(primary, distance, theta, dir = 1, opts = {}) {
  const v = dir * Math.sqrt(G * primary.mass / distance);
  const cx = Math.cos(theta), sx = Math.sin(theta);
  return Object.assign({}, opts, {
    x:  primary.x + distance * cx,
    y:  primary.y + distance * sx,
    // velocity perpendicular: rotate (cx,sx) by 90° → (-sx, cx)
    vx: primary.vx + v * (-sx),
    vy: primary.vy + v *  ( cx),
  });
}

const SCENARIOS = {
  inner_solar: {
    label: 'Inner Solar System',
    epochMs: J2000_MS,
    initialScale: () => fitScale(3.2 * AU),
    build() {
      const sun = new Body({ name: 'Sun', type: 'sun', mass: SOLAR_MASS, radius: 6.96e8,
        color: '#FFD93D', glowColor: '#FFB347', luminous: true,
        x: 0, y: 0, vx: 0, vy: 0 });
      const planets = [
        { name: 'Mercury', mass: 3.301e23, radius: 2.44e6, color: '#A6896D', a: 0.387 * AU, theta: 0.4 },
        { name: 'Venus',   mass: 4.867e24, radius: 6.05e6, color: '#E8C97A', atmosphere: true, atmosphereColor: '#f9cf68', a: 0.723 * AU, theta: 1.2 },
        { name: 'Earth',   mass: EARTH_MASS, radius: 6.371e6, color: '#4FC3F7', atmosphere: true, atmosphereColor: '#76d1ff', a: 1.000 * AU, theta: 0.0 },
        { name: 'Mars',    mass: 6.39e23, radius: 3.39e6, color: '#E07B53', atmosphere: true, atmosphereColor: '#f1956a', a: 1.524 * AU, theta: 2.6 },
      ].map(p => new Body(Object.assign({ type: 'planet' }, p,
                                         circularOrbit(sun, p.a, p.theta, 1))));
      return [sun, ...planets];
    }
  },

  full_solar: {
    label: 'Full Solar System',
    epochMs: J2000_MS,
    initialScale: () => fitScale(65 * AU),
    build() {
      const sun = new Body({ name: 'Sun', type: 'sun', mass: SOLAR_MASS, radius: 6.96e8,
        color: '#FFD93D', glowColor: '#FFB347', luminous: true });
      const data = [
        { name: 'Mercury', mass: 3.301e23,  radius: 2.44e6, color: '#A6896D', a: 0.387,  theta: 0.4 },
        { name: 'Venus',   mass: 4.867e24,  radius: 6.05e6, color: '#E8C97A', a: 0.723,  theta: 1.2, atmosphere: true, atmosphereColor: '#f9cf68' },
        { name: 'Earth',   mass: EARTH_MASS,radius: 6.371e6, color: '#4FC3F7', a: 1.000,  theta: 0.0, atmosphere: true, atmosphereColor: '#76d1ff' },
        { name: 'Mars',    mass: 6.39e23,   radius: 3.39e6, color: '#E07B53', a: 1.524,  theta: 2.6, atmosphere: true, atmosphereColor: '#f1956a' },
        { name: 'Jupiter', mass: JUPITER_MASS, radius: 6.99e7, color: '#D9A06B', a: 5.203, theta: 1.6, atmosphere: true, atmosphereColor: '#e3b074' },
        { name: 'Saturn',  mass: 5.683e26,  radius: 5.82e7, color: '#E0C57A', a: 9.537,  theta: 4.2, atmosphere: true, atmosphereColor: '#e6cd83' },
        { name: 'Uranus',  mass: 8.681e25,  radius: 2.54e7, color: '#9FE7E1', a: 19.191, theta: 5.1, atmosphere: true, atmosphereColor: '#a9eee9' },
        { name: 'Neptune', mass: 1.024e26,  radius: 2.46e7, color: '#5176C9', a: 30.07,  theta: 0.9, atmosphere: true, atmosphereColor: '#6a8be0' },
      ];
      const bodies = [sun];
      for (const d of data) {
        bodies.push(new Body(Object.assign({ type: 'planet' }, d,
                                           circularOrbit(sun, d.a * AU, d.theta, 1))));
      }
      return bodies;
    }
  },

  earth_moon: {
    label: 'Earth–Moon Free Return',
    epochMs: J2000_MS,
    initialScale: () => fitScale(1.0e9),
    build() {
      const earth = new Body({ name: 'Earth', type: 'planet', mass: EARTH_MASS, radius: 6.371e6,
        color: '#4FC3F7', glowColor: '#4FC3F7', atmosphere: true, atmosphereColor: '#76d1ff',
        x: 0, y: 0, vx: 0, vy: 0 });
      const moon = new Body(Object.assign(
        { name: 'Moon', type: 'moon', mass: MOON_MASS, radius: 1.737e6,
          color: '#bcbcbc', glowColor: '#aaaaaa' },
        circularOrbit(earth, 3.844e8, 0, 1)
      ));
      // Trans-lunar injection: launch from a low parking orbit on the Moon-facing side,
      // velocity perpendicular and prograde, magnitude tuned so apogee ≈ Moon's orbit.
      const apollo = new Body(Object.assign(
        { name: 'Apollo CSM', type: 'spacecraft', mass: 28800, radius: 60000,
          color: '#FF8C42', glowColor: '#FF8C42' },
        (() => {
          const r0 = 6.6e6;                        // ~230 km altitude parking orbit
          const ang = 0;                           // start on Moon side
          const v   = 10977;                       // perigee speed for r_apo = 3.844e8
          return {
            x:  earth.x + r0 * Math.cos(ang),
            y:  earth.y + r0 * Math.sin(ang),
            vx: earth.vx + v * Math.cos(ang + Math.PI / 2),
            vy: earth.vy + v * Math.sin(ang + Math.PI / 2),
          };
        })()
      ));
      return [earth, moon, apollo];
    }
  },

  slingshot: {
    label: 'Jupiter Slingshot',
    epochMs: J2000_MS,
    initialScale: () => fitScale(13 * AU),
    build() {
      const sun = new Body({ name: 'Sun', type: 'sun', mass: SOLAR_MASS, radius: 6.96e8,
        color: '#FFD93D', glowColor: '#FFB347', luminous: true });
      const earth = new Body(Object.assign(
        { name: 'Earth', type: 'planet', mass: EARTH_MASS, radius: 6.371e6, color: '#4FC3F7' },
        circularOrbit(sun, 1.0 * AU, 0, 1)
      ));
      const jupiter = new Body(Object.assign(
        { name: 'Jupiter', type: 'planet', mass: JUPITER_MASS, radius: 6.99e7,
          color: '#D9A06B', atmosphere: true, atmosphereColor: '#e3b074' },
        circularOrbit(sun, 5.2 * AU, 0, 1)
      ));
      // Probe inbound from below the ecliptic, on a prograde near-Jupiter intercept.
      // Numerically pre-tuned so a comfortable time-warp lets you watch the slingshot.
      const probe = new Body({
        name: 'Slingshot Probe', type: 'spacecraft',
        mass: 1500, radius: 80000,
        color: '#FF8C42', glowColor: '#FF8C42',
        x: -2.5 * AU, y: 6.5 * AU,
        vx:  9500, vy: -6500
      });
      return [sun, earth, jupiter, probe];
    }
  },

  binary: {
    label: 'Binary Stars',
    epochMs: J2000_MS,
    initialScale: () => fitScale(6 * AU),
    build() {
      const M = 0.9 * SOLAR_MASS;
      const sep = 2 * AU;
      const v = Math.sqrt(G * M / (2 * sep));
      const a = new Body({ name: 'Alpha', type: 'sun', mass: M, radius: 6.96e8,
        color: '#FFD93D', glowColor: '#FFB347', luminous: true,
        x: -sep, y: 0, vx: 0, vy:  v });
      const b = new Body({ name: 'Beta',  type: 'sun', mass: M, radius: 6.96e8,
        color: '#FF8E72', glowColor: '#FF6F4E', luminous: true,
        x:  sep, y: 0, vx: 0, vy: -v });
      // A hopeful planet on a wide circumbinary orbit.
      const p = new Body(Object.assign(
        { name: 'Tatooine-Like', type: 'planet', mass: EARTH_MASS, radius: 7e6,
          color: '#7BBE7E', atmosphere: true, atmosphereColor: '#9ce0a0' },
        circularOrbit({ x: 0, y: 0, vx: 0, vy: 0, mass: 2 * M }, 5 * AU, 0, 1)
      ));
      return [a, b, p];
    }
  },

  three_body: {
    label: 'Three-Body Choreography (Figure-8)',
    epochMs: J2000_MS,
    initialScale: () => fitScale(3.5e11),
    build() {
      // Classic Chenciner–Montgomery figure-eight (scaled).
      // Equal masses, on a stable choreography. Scale to AU-ish distances.
      // Reference IC (in unit system where G=M=1):
      //   r1 = ( 0.97000436, -0.24308753), v1 = ( 0.466203685,  0.43236573)
      //   r2 = (-0.97000436,  0.24308753), v2 = ( 0.466203685,  0.43236573)
      //   r3 = ( 0,            0),          v3 = (-0.93240737,  -0.86473146)
      const Lscale = 1.5e11;                  // 1 AU
      const M     = SOLAR_MASS;
      // velocity scale so that GM/L ratio is preserved
      const Vscale = Math.sqrt(G * M / Lscale);
      const r1 = [ 0.97000436, -0.24308753];
      const r2 = [-0.97000436,  0.24308753];
      const r3 = [ 0,            0];
      const v1 = [ 0.466203685,  0.43236573];
      const v2 = [ 0.466203685,  0.43236573];
      const v3 = [-0.93240737,  -0.86473146];
      const mk = (name, color, r, v) => new Body({
        name, type: 'sun', mass: M, radius: 6.96e8,
        color, glowColor: color, luminous: true,
        x: r[0]*Lscale, y: r[1]*Lscale,
        vx: v[0]*Vscale, vy: v[1]*Vscale
      });
      return [
        mk('Star A', '#FFD93D', r1, v1),
        mk('Star B', '#FF8E72', r2, v2),
        mk('Star C', '#7DDFFF', r3, v3),
      ];
    }
  },

  empty: {
    label: 'Empty Sandbox',
    epochMs: J2000_MS,
    initialScale: () => fitScale(2 * AU),
    build() { return []; }
  }
};

function fitScale(worldSize) {
  // Helper to roughly fit `worldSize` meters into ~80% of viewport width.
  return (W) => 0.8 * W / worldSize;
}

function loadScenario(id) {
  const s = SCENARIOS[id];
  if (!s) return;
  world.scenarioId = id;
  world.bodies = s.build();
  world.simTime = 0;
  world.startEpochMs = s.epochMs;
  computeAccelerations(world.bodies);
  world.selectedId = null;
  world.followId   = null;
  // initial camera: center on system, fit
  cam.x = 0; cam.y = 0;
  cam.scale = s.initialScale()(window.innerWidth);
  cam.scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, cam.scale));
  refreshUiAll();
}


// ============================================================
// 7. STARFIELD + NEBULA  (background)
// ============================================================
class Starfield {
  constructor() {
    this.layers = [
      { count: 250, depth: 0.0008, sizeMax: 0.9, alphaMax: 0.5, twinkle: 0.5, stars: null },
      { count: 130, depth: 0.003,  sizeMax: 1.4, alphaMax: 0.8, twinkle: 1.0, stars: null },
      { count:  55, depth: 0.012,  sizeMax: 2.4, alphaMax: 1.0, twinkle: 1.6, stars: null },
    ];
    this.ensure(window.innerWidth, window.innerHeight);
  }
  ensure(W, H) {
    for (const layer of this.layers) {
      if (!layer.stars || layer._W !== W || layer._H !== H) {
        layer.stars = Array.from({ length: layer.count }, () => ({
          x: Math.random() * W,
          y: Math.random() * H,
          r: Math.random() * layer.sizeMax + 0.3,
          a: 0.25 + Math.random() * 0.75 * layer.alphaMax,
          tw: Math.random() * Math.PI * 2,
          twSpeed: 0.5 + Math.random() * 1.5,
          tint: Math.random() < 0.1 ? '#cfe6ff' :
                Math.random() < 0.1 ? '#ffe7c0' : '#ffffff'
        }));
        layer._W = W; layer._H = H;
      }
    }
  }
  draw(ctx, W, H, time) {
    this.ensure(W, H);
    for (const layer of this.layers) {
      const ox = -cam.x * layer.depth;
      const oy = -cam.y * layer.depth;
      ctx.save();
      for (const s of layer.stars) {
        let sx = (s.x + ox) % W; if (sx < 0) sx += W;
        let sy = (s.y + oy) % H; if (sy < 0) sy += H;
        const tw = 0.6 + 0.4 * Math.sin(time * 0.001 * s.twSpeed * layer.twinkle + s.tw);
        ctx.globalAlpha = s.a * tw;
        ctx.fillStyle = s.tint;
        ctx.beginPath(); ctx.arc(sx, sy, s.r, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }
  }
}

function drawNebula(ctx, W, H, time) {
  // A few large, slow-drifting radial blobs in screen space.
  const blobs = [
    { x: 0.18, y: 0.30, r: 0.55, color: 'rgba(86, 38, 140, 0.07)',  freqX: 0.00007, freqY: 0.00009 },
    { x: 0.78, y: 0.42, r: 0.70, color: 'rgba(40, 100, 180, 0.09)', freqX: 0.00009, freqY: 0.00011 },
    { x: 0.46, y: 0.78, r: 0.55, color: 'rgba(180, 60, 100, 0.05)', freqX: 0.00006, freqY: 0.00008 },
    { x: 0.62, y: 0.16, r: 0.40, color: 'rgba(60, 200, 220, 0.04)', freqX: 0.00012, freqY: 0.00007 },
  ];
  ctx.save();
  ctx.globalCompositeOperation = 'screen';
  for (const b of blobs) {
    const cx = b.x * W + Math.sin(time * b.freqX + b.x * 8) * 24;
    const cy = b.y * H + Math.cos(time * b.freqY + b.y * 8) * 24;
    const r  = b.r * Math.min(W, H);
    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    grad.addColorStop(0, b.color);
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);
  }
  ctx.restore();
}


// ============================================================
// 8. RENDERER
// ============================================================
const canvas = document.getElementById('stage');
const ctx    = canvas.getContext('2d');
let DPR = window.devicePixelRatio || 1;
const stars = new Starfield();

function resizeCanvas() {
  DPR = window.devicePixelRatio || 1;
  canvas.width  = window.innerWidth  * DPR;
  canvas.height = window.innerHeight * DPR;
  canvas.style.width  = window.innerWidth + 'px';
  canvas.style.height = window.innerHeight + 'px';
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  stars.ensure(window.innerWidth, window.innerHeight);
}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();


// Body display radius in pixels — enforces a minimum so small things stay visible.
function bodyDisplayRadius(b) {
  const px = b.radius * cam.scale;
  if (!Number.isFinite(px)) return b.minDisplayPx;
  return Math.max(b.minDisplayPx, px);
}

function drawDistanceGrid(ctx, W, H) {
  // Choose a "nice" grid spacing in meters that gives ~80–200 px on screen.
  const targetPx = 130;
  const targetMeters = targetPx / cam.scale;
  // Round to 1, 2, 5 × 10^k.
  const exp = Math.floor(Math.log10(targetMeters));
  const mant = targetMeters / Math.pow(10, exp);
  const niceMant = mant < 1.5 ? 1 : mant < 3.5 ? 2 : mant < 7.5 ? 5 : 10;
  const step = niceMant * Math.pow(10, exp);
  const stepPx = step * cam.scale;

  const startX = Math.floor((cam.x - W / 2 / cam.scale) / step) * step;
  const startY = Math.floor((cam.y - H / 2 / cam.scale) / step) * step;
  const endX   =  cam.x + W / 2 / cam.scale;
  const endY   =  cam.y + H / 2 / cam.scale;

  ctx.save();
  ctx.strokeStyle = 'rgba(120, 200, 255, 0.07)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = startX; x <= endX; x += step) {
    const [sx] = cam.worldToScreen(x, 0, W, H);
    ctx.moveTo(sx, 0); ctx.lineTo(sx, H);
  }
  for (let y = startY; y <= endY; y += step) {
    const [, sy] = cam.worldToScreen(0, y, W, H);
    ctx.moveTo(0, sy); ctx.lineTo(W, sy);
  }
  ctx.stroke();

  // Label in the corner.
  ctx.fillStyle = 'rgba(120, 200, 255, 0.45)';
  ctx.font = '11px JetBrains Mono, monospace';
  ctx.textAlign = 'left';
  ctx.fillText(`grid: ${formatDistance(step)}`, 12, H - 44);
  ctx.restore();
}

function drawOrbitPath(ctx, body, primary, W, H) {
  if (!primary) return;
  const elem = orbitalElements(body, primary);
  if (elem.orbitType !== 'elliptic') return;       // only ellipses for now
  if (!isFinite(elem.a) || elem.a <= 0) return;

  ctx.save();
  ctx.lineWidth = 1;
  ctx.strokeStyle = `${body.color}33`;             // 20% alpha
  ctx.beginPath();
  const N = 96;
  for (let i = 0; i <= N; i++) {
    const theta = (i / N) * Math.PI * 2;
    const r = elem.a * (1 - elem.e * elem.e) / (1 + elem.e * Math.cos(theta));
    const wx = primary.x + r * Math.cos(theta + elem.argPeri);
    const wy = primary.y + r * Math.sin(theta + elem.argPeri);
    const [sx, sy] = cam.worldToScreen(wx, wy, W, H);
    if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
  }
  ctx.stroke();
  ctx.restore();
}

function drawTrail(ctx, body, W, H) {
  if (body.trail.length < 2) return;
  ctx.save();
  ctx.lineCap  = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = 1.2;
  const trail = body.trail;
  for (let i = 1; i < trail.length; i++) {
    const t0 = trail[i - 1], t1 = trail[i];
    const [x0, y0] = cam.worldToScreen(t0[0], t0[1], W, H);
    const [x1, y1] = cam.worldToScreen(t1[0], t1[1], W, H);
    if (!Number.isFinite(x0) || !Number.isFinite(x1)) continue;
    ctx.strokeStyle = body.color;
    ctx.globalAlpha = (i / trail.length) * 0.55;
    ctx.beginPath();
    ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }
  ctx.restore();
}

function drawVelocityVector(ctx, body, W, H) {
  const [sx, sy] = cam.worldToScreen(body.x, body.y, W, H);
  const speed = Math.hypot(body.vx, body.vy);
  if (speed < 1e-3) return;
  // Length scales with log of speed so it's always visible but never absurd.
  const len = 16 + 22 * Math.log10(1 + speed / 100);
  const nx = body.vx / speed, ny = body.vy / speed;
  const ex = sx + nx * len, ey = sy + ny * len;
  ctx.save();
  ctx.strokeStyle = '#FF8C42'; ctx.fillStyle = '#FF8C42';
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
  // Arrow head
  const ah = 5;
  const ang = Math.atan2(ny, nx);
  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - ah * Math.cos(ang - 0.4), ey - ah * Math.sin(ang - 0.4));
  ctx.lineTo(ex - ah * Math.cos(ang + 0.4), ey - ah * Math.sin(ang + 0.4));
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

function drawBody(ctx, b, W, H, isSelected, isHovered, useGlow) {
  const [sx, sy] = cam.worldToScreen(b.x, b.y, W, H);
  let r = bodyDisplayRadius(b);
  // Bail if anything is non-finite (extreme zoom, NaN positions, etc.)
  if (!Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(r)) return;
  // Clamp display radius so gigantic gradients don't kill the GPU at deep zoom.
  if (r > 1e5) r = 1e5;
  // Off-screen culling with margin.
  if (sx < -200 - r || sy < -200 - r || sx > W + 200 + r || sy > H + 200 + r) return;
  ctx.save();

  // Atmospheric halo
  if (useGlow && b.atmosphere && r > 2) {
    const haloR = r * 1.65 + 6;
    const grad = ctx.createRadialGradient(sx, sy, r * 0.6, sx, sy, haloR);
    grad.addColorStop(0, hexToRgba(b.atmosphereColor, 0.55));
    grad.addColorStop(1, hexToRgba(b.atmosphereColor, 0));
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.arc(sx, sy, haloR, 0, Math.PI * 2); ctx.fill();
  }

  // Sun / luminous glow
  if (useGlow && b.luminous) {
    const glowR = r * 4 + 14;
    const grad = ctx.createRadialGradient(sx, sy, r * 0.4, sx, sy, glowR);
    grad.addColorStop(0, hexToRgba(b.glowColor, 0.6));
    grad.addColorStop(0.4, hexToRgba(b.glowColor, 0.18));
    grad.addColorStop(1, hexToRgba(b.glowColor, 0));
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.arc(sx, sy, glowR, 0, Math.PI * 2); ctx.fill();
  }

  // Spacecraft / asteroid icon glow (small & punchy)
  if (useGlow && (b.type === 'spacecraft' || b.type === 'comet')) {
    ctx.shadowBlur = 12;
    ctx.shadowColor = b.glowColor;
  }

  // Comet tail — points away from the dominant attractor (usually the Sun).
  if (b.type === 'comet') {
    const primary = dominantAttractor(b, world.bodies);
    if (primary) {
      const dx = b.x - primary.x, dy = b.y - primary.y;
      const len = Math.hypot(dx, dy);
      const ux = dx / len, uy = dy / len;
      const tailLen = Math.min(60, 18 + 30 * Math.log10(1 + 1 / cam.scale * 1e-9));
      const ex = sx + ux * tailLen, ey = sy + uy * tailLen;
      const grad = ctx.createLinearGradient(sx, sy, ex, ey);
      grad.addColorStop(0, hexToRgba('#cfe6ff', 0.6));
      grad.addColorStop(1, hexToRgba('#cfe6ff', 0));
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
    }
  }

  // Body itself
  ctx.fillStyle = b.color;
  ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2); ctx.fill();

  // Subtle terminator on planets (lit from the system primary).
  if (!b.luminous && r > 6 && r < 5e4 && (b.type === 'planet' || b.type === 'moon')) {
    const primary = dominantAttractor(b, world.bodies);
    if (primary && primary.luminous) {
      const lx = primary.x - b.x, ly = primary.y - b.y;
      const lLen = Math.hypot(lx, ly) || 1;
      const lnx = lx / lLen, lny = ly / lLen;
      if (Number.isFinite(lnx) && Number.isFinite(lny)) {
        const grad = ctx.createRadialGradient(
          sx + lnx * r * 0.3, sy + lny * r * 0.3, r * 0.1,
          sx - lnx * r * 0.6, sy - lny * r * 0.6, r * 1.2);
        grad.addColorStop(0, 'rgba(0,0,0,0)');
        grad.addColorStop(1, 'rgba(0,0,0,0.55)');
        ctx.fillStyle = grad;
        ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  ctx.shadowBlur = 0;

  // Selection / hover ring
  if (isSelected || isHovered) {
    ctx.lineWidth = isSelected ? 2 : 1.2;
    ctx.strokeStyle = isSelected ? '#4FC3F7' : 'rgba(232,244,255,0.7)';
    ctx.setLineDash(isSelected ? [] : [3, 3]);
    const ringR = Math.max(r + 4, 9);
    ctx.beginPath(); ctx.arc(sx, sy, ringR, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.restore();
}

function drawBodyLabel(ctx, b, W, H) {
  const [sx, sy] = cam.worldToScreen(b.x, b.y, W, H);
  const r = bodyDisplayRadius(b);
  ctx.save();
  ctx.font = '11px Inter, system-ui, sans-serif';
  ctx.fillStyle = 'rgba(232,244,255,0.85)';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.shadowColor = 'rgba(0,0,0,0.9)';
  ctx.shadowBlur = 4;
  ctx.fillText(b.name, sx + r + 6, sy);
  ctx.restore();
}

// Predicted trajectory while placing a new body (or for any probe).
function drawPrediction(ctx, prediction, W, H) {
  const pts = prediction.points;
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = '#FF8C42';
  ctx.lineWidth = 1.4;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const [sx, sy] = cam.worldToScreen(pts[i][0], pts[i][1], W, H);
    if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    // Fade out toward the end with progressive alpha — done via stroke segments.
  }
  ctx.globalAlpha = 0.85;
  ctx.stroke();
  ctx.setLineDash([]);
  // Mark closest approach to top body.
  if (prediction.closest && prediction.closest.length) {
    const closest = prediction.closest[0];
    if (closest && isFinite(closest.dist)) {
      // find point at time closest.t
      const idx = Math.min(pts.length - 1, Math.round(closest.t / prediction.dt));
      const [sx, sy] = cam.worldToScreen(pts[idx][0], pts[idx][1], W, H);
      ctx.fillStyle = '#FFD93D';
      ctx.globalAlpha = 1;
      ctx.beginPath(); ctx.arc(sx, sy, 4, 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.restore();
}


// ============================================================
// 9. MAIN LOOP
// ============================================================
const display = {
  trails: true, orbits: true, labels: true, grid: false, vectors: false, nebula: true
};

let lastTime = performance.now();
let fps = 60, fpsAccum = 0, fpsFrames = 0, lastFpsUpdate = 0;
let _substepsLastFrame = 1;

function frame(now) {
  const dtReal = Math.min(0.1, (now - lastTime) / 1000);   // cap at 100 ms
  lastTime = now;

  // ------ PHYSICS -------------------------------------------------
  if (!world.paused && world.timeWarp > 0) {
    let totalSimDt = dtReal * world.timeWarp;
    let safe = maxSafeDt(world.bodies);
    let substeps = Math.max(1, Math.min(2000, Math.ceil(totalSimDt / safe)));
    _substepsLastFrame = substeps;
    const subDt = totalSimDt / substeps;
    for (let s = 0; s < substeps; s++) {
      stepVerlet(world.bodies, subDt);
      resolveCollisions(world.bodies);
    }
    // Cull anything that went to NaN/Infinity — keeps the renderer safe and the
    // user is told what happened.
    for (const b of world.bodies) {
      if (!b.alive) continue;
      if (!Number.isFinite(b.x) || !Number.isFinite(b.y) ||
          !Number.isFinite(b.vx) || !Number.isFinite(b.vy)) {
        b.alive = false;
        showTip(`⚠ Lost ${b.name} to a numerical singularity (try lower time warp).`, 4000);
      }
    }
    if (world.bodies.some(b => !b.alive)) {
      world.bodies = world.bodies.filter(b => b.alive);
      refreshBodyList();
    }
    world.simTime += totalSimDt;

    // Push trail samples (rate-limited).
    for (const b of world.bodies) {
      b.trailEvery++;
      if (b.trailEvery >= 1) {
        b.trail.push([b.x, b.y]);
        if (b.trail.length > b.maxTrail) b.trail.shift();
        b.trailEvery = 0;
      }
    }
  }

  // ------ FOLLOW CAM ---------------------------------------------
  if (world.followId) {
    const f = world.bodies.find(b => b.id === world.followId && b.alive);
    if (f) { cam.x = f.x; cam.y = f.y; }
  }

  // ------ DRAW ---------------------------------------------------
  const W = window.innerWidth, H = window.innerHeight;
  ctx.clearRect(0, 0, W, H);

  // Background gradient
  const bg = ctx.createRadialGradient(W * 0.5, H * 0.55, 0, W * 0.5, H * 0.55, Math.max(W, H));
  bg.addColorStop(0, '#08111e');
  bg.addColorStop(1, '#02040a');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  if (display.nebula) drawNebula(ctx, W, H, now);
  stars.draw(ctx, W, H, now);

  if (display.grid) drawDistanceGrid(ctx, W, H);

  // Orbit paths (for established bodies — ellipses around dominant attractor).
  if (display.orbits) {
    for (const b of world.bodies) {
      const primary = dominantAttractor(b, world.bodies);
      if (primary && primary.mass > b.mass * 50) {
        drawOrbitPath(ctx, b, primary, W, H);
      }
    }
  }

  // Trails
  if (display.trails) {
    for (const b of world.bodies) drawTrail(ctx, b, W, H);
  }

  // Body draws (luminous on top so glow lays over planets nicely)
  const bodiesSorted = [...world.bodies].sort((a, b) => (a.luminous ? 1 : 0) - (b.luminous ? 1 : 0));
  for (const b of bodiesSorted) {
    drawBody(ctx, b, W, H,
      b.id === world.selectedId,
      b.id === world.hoveredId,
      display.nebula);
  }

  if (display.labels) {
    for (const b of world.bodies) {
      const r = bodyDisplayRadius(b);
      // Don't label microscopic things unless hovered.
      if (r > 4 || b.id === world.hoveredId || b.id === world.selectedId || b.luminous) {
        drawBodyLabel(ctx, b, W, H);
      }
    }
  }

  if (display.vectors) {
    for (const b of world.bodies) drawVelocityVector(ctx, b, W, H);
  }

  // Placement / aiming preview
  if (place.mode === 'aiming' && place.last) {
    drawPlacementPreview(ctx, W, H);
  }

  // ------ HUD UPDATES (cheap) -----------------------------------
  fpsAccum += dtReal; fpsFrames++;
  if (now - lastFpsUpdate > 500) {
    fps = Math.round(fpsFrames / fpsAccum);
    fpsAccum = 0; fpsFrames = 0; lastFpsUpdate = now;
    document.getElementById('fps-count').textContent = fps;
    document.getElementById('substep-count').textContent = _substepsLastFrame.toLocaleString();
  }
  updateMissionTime();
  updateTelemetryPanel();
  updateScaleReadout();

  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);


// ============================================================
// 10. INPUT — pan, zoom, click, hover, keyboard
// ============================================================
const drag = { active: false, panMode: false, lastX: 0, lastY: 0, downX: 0, downY: 0, downTime: 0 };

canvas.addEventListener('mousedown', (e) => {
  if (e.button !== 0) return;
  drag.active = true;
  drag.lastX = e.clientX; drag.lastY = e.clientY;
  drag.downX = e.clientX; drag.downY = e.clientY;
  drag.downTime = performance.now();
  if (place.mode === 'placing') {
    // begin aim from this point
    const W = window.innerWidth, H = window.innerHeight;
    const [wx, wy] = cam.screenToWorld(e.clientX, e.clientY, W, H);
    place.last = { x: wx, y: wy, sx: e.clientX, sy: e.clientY, vx: 0, vy: 0 };
    place.mode = 'aiming';
    canvas.classList.remove('placing');
    canvas.classList.add('aiming');
    return;
  }
  // otherwise we'll either drag-pan or click-select on mouseup
  drag.panMode = false;     // decide based on movement amount
});

window.addEventListener('mousemove', (e) => {
  const W = window.innerWidth, H = window.innerHeight;

  if (place.mode === 'aiming' && place.last && drag.active) {
    // Update velocity vector based on drag distance from start point.
    const sx0 = place.last.sx, sy0 = place.last.sy;
    const dx_px = e.clientX - sx0;
    const dy_px = e.clientY - sy0;
    const sens = place.dragSensitivity; // m/s per px
    place.last.vx = dx_px * sens;
    place.last.vy = dy_px * sens;
    place.last.cursorX = e.clientX;
    place.last.cursorY = e.clientY;
    schedulePrediction();
    return;
  }

  if (drag.active) {
    const dx = e.clientX - drag.lastX;
    const dy = e.clientY - drag.lastY;
    const moved = Math.hypot(e.clientX - drag.downX, e.clientY - drag.downY);
    if (moved > 4) {
      drag.panMode = true;
      world.followId = null;
      syncFollowSelect();
      cam.panScreen(dx, dy);
      canvas.classList.add('grabbing');
    }
    drag.lastX = e.clientX; drag.lastY = e.clientY;
  } else {
    // Hover detection — only if cursor is actually over the canvas (not over a panel).
    const overCanvas = e.target === canvas;
    if (!overCanvas) {
      world.hoveredId = null;
      canvas.classList.remove('pointer');
      hideTooltip();
      return;
    }
    const id = bodyAtScreen(e.clientX, e.clientY, W, H);
    world.hoveredId = id;
    canvas.classList.toggle('pointer', !!id && place.mode === 'idle');
    if (id) showHoverTooltip(id, e.clientX, e.clientY);
    else hideTooltip();
  }
});

window.addEventListener('mouseup', (e) => {
  if (!drag.active && place.mode !== 'aiming') return;
  const W = window.innerWidth, H = window.innerHeight;
  if (place.mode === 'aiming' && place.last) {
    // Confirm placement
    confirmPlacement();
    place.mode = 'idle';
    canvas.classList.remove('aiming');
    canvas.classList.remove('placing');
    setActiveType(null);
    document.getElementById('placement-hint').classList.add('hidden');
  } else if (drag.active) {
    if (!drag.panMode) {
      // It's a click — select body or deselect
      const id = bodyAtScreen(e.clientX, e.clientY, W, H);
      world.selectedId = id;
      refreshBodyList();
    }
  }
  drag.active = false;
  drag.panMode = false;
  canvas.classList.remove('grabbing');
});

canvas.addEventListener('mouseleave', () => {
  world.hoveredId = null;
  hideTooltip();
});

canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const factor = Math.exp(-e.deltaY * 0.0014);
  cam.zoomAt(e.clientX, e.clientY, factor, window.innerWidth, window.innerHeight);
}, { passive: false });

// Right-click pan as alternative
canvas.addEventListener('contextmenu', (e) => e.preventDefault());

// ---- Hover hit-testing ----
function bodyAtScreen(sx, sy, W, H) {
  let best = null, bestDist = 12;   // px tolerance
  for (const b of world.bodies) {
    const [bx, by] = cam.worldToScreen(b.x, b.y, W, H);
    const r = bodyDisplayRadius(b);
    const d = Math.hypot(bx - sx, by - sy);
    if (d < Math.max(r + 5, bestDist)) {
      if (d < bestDist || best === null) {
        bestDist = d;
        best = b;
      }
    }
  }
  return best ? best.id : null;
}


// ============================================================
// 11. PLACEMENT  (Add Body workflow)
// ============================================================
const TYPE_PRESETS = {
  asteroid:  { mass: 1e15,  radius: 5e4,  color: '#A6896D', glowColor: '#A6896D', name: 'Asteroid' },
  comet:     { mass: 1e13,  radius: 3e4,  color: '#cfe6ff', glowColor: '#A6D8FF', name: 'Comet' },
  spacecraft:{ mass: 1e4,   radius: 8e3,  color: '#FF8C42', glowColor: '#FF8C42', name: 'Spacecraft' },
  moon:      { mass: 5e22,  radius: 1.6e6, color: '#bcbcbc', glowColor: '#9aa', name: 'Moonlet' },
  planet:    { mass: 5e24,  radius: 6e6,  color: '#7BBE7E', glowColor: '#7BBE7E', name: 'Planet', atmosphere: true, atmosphereColor: '#9ce0a0' },
  star:      { mass: 0.5 * SOLAR_MASS, radius: 5e8, color: '#FFB347', glowColor: '#FFB347', name: 'Star', luminous: true },
};
const TYPE_MASS_RANGE = {
  asteroid:  [1e10, 1e20],
  comet:     [1e8,  1e16],
  spacecraft:[1e2,  1e7],
  moon:      [1e20, 1e24],
  planet:    [1e22, 1e27],
  star:      [0.05 * SOLAR_MASS, 50 * SOLAR_MASS],
};

const place = {
  mode: 'idle',           // idle | placing | aiming
  type: null,
  massValue: 0.5,         // 0..1 → log-mapped within TYPE_MASS_RANGE[type]
  dragSensitivity: 100,   // m/s per pixel
  last: null,
  prediction: null,
};

function setActiveType(type) {
  place.type = type;
  document.querySelectorAll('.type-btn').forEach(el => {
    el.classList.toggle('active', el.dataset.type === type);
  });
  if (type) {
    place.mode = 'placing';
    canvas.classList.add('placing');
    canvas.classList.remove('grabbing', 'pointer');
    const hint = document.getElementById('placement-hint');
    hint.classList.remove('hidden');
    hint.textContent = `Drag in space to launch ${TYPE_PRESETS[type].name}.`;
    updateMassReadout();
  } else {
    place.mode = 'idle';
    canvas.classList.remove('placing', 'aiming');
    document.getElementById('placement-hint').classList.add('hidden');
  }
}

function effectiveMass() {
  if (!place.type) return 1;
  const [lo, hi] = TYPE_MASS_RANGE[place.type];
  const f = place.massValue;
  return lo * Math.pow(hi / lo, f);
}

function updateMassReadout() {
  if (!place.type) {
    document.getElementById('mass-val').textContent = '—';
    return;
  }
  document.getElementById('mass-val').textContent = formatMass(effectiveMass());
}

function buildProbeOpts() {
  if (!place.last || !place.type) return null;
  const preset = TYPE_PRESETS[place.type];
  return {
    type: place.type,
    name: `${preset.name} ${nextId}`,
    mass: effectiveMass(),
    radius: preset.radius,
    color: preset.color,
    glowColor: preset.glowColor,
    atmosphere: !!preset.atmosphere,
    atmosphereColor: preset.atmosphereColor,
    luminous: !!preset.luminous,
    x: place.last.x,
    y: place.last.y,
    vx: place.last.vx,
    vy: place.last.vy,
    userAdded: true,
  };
}

let _predictPending = false, _predictTimer = null;
function schedulePrediction() {
  if (_predictTimer) return;
  _predictTimer = setTimeout(() => {
    _predictTimer = null;
    const opts = buildProbeOpts();
    if (!opts) return;
    place.prediction = predictTrajectory(opts, world.bodies);
  }, 30);
}

function drawPlacementPreview(ctx, W, H) {
  if (!place.last) return;
  const [sx, sy] = cam.worldToScreen(place.last.x, place.last.y, W, H);
  const cursorX = place.last.cursorX || sx, cursorY = place.last.cursorY || sy;

  // Predicted trajectory (run if missing)
  if (!place.prediction) {
    const opts = buildProbeOpts();
    if (opts) place.prediction = predictTrajectory(opts, world.bodies);
  }
  if (place.prediction) drawPrediction(ctx, place.prediction, W, H);

  // Body marker
  const preset = TYPE_PRESETS[place.type] || TYPE_PRESETS.spacecraft;
  ctx.save();
  ctx.fillStyle = preset.color;
  ctx.shadowColor = preset.glowColor; ctx.shadowBlur = 14;
  ctx.beginPath(); ctx.arc(sx, sy, 5, 0, Math.PI * 2); ctx.fill();
  ctx.shadowBlur = 0;

  // Velocity arrow
  ctx.strokeStyle = '#FF8C42'; ctx.lineWidth = 2;
  ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(cursorX, cursorY); ctx.stroke();
  ctx.setLineDash([]);
  // Arrow head
  const dx = cursorX - sx, dy = cursorY - sy;
  const len = Math.hypot(dx, dy);
  if (len > 8) {
    const ang = Math.atan2(dy, dx);
    ctx.fillStyle = '#FF8C42';
    ctx.beginPath();
    ctx.moveTo(cursorX, cursorY);
    ctx.lineTo(cursorX - 7 * Math.cos(ang - 0.4), cursorY - 7 * Math.sin(ang - 0.4));
    ctx.lineTo(cursorX - 7 * Math.cos(ang + 0.4), cursorY - 7 * Math.sin(ang + 0.4));
    ctx.closePath(); ctx.fill();
  }

  // Velocity readout near cursor
  const v = Math.hypot(place.last.vx, place.last.vy);
  ctx.font = '11px JetBrains Mono, monospace';
  ctx.fillStyle = '#FF8C42';
  ctx.shadowColor = 'rgba(0,0,0,0.85)'; ctx.shadowBlur = 4;
  ctx.fillText(`v = ${formatSpeed(v)}`, cursorX + 10, cursorY - 6);

  // Closest-approach annotation
  if (place.prediction && place.prediction.closest && place.prediction.closest.length) {
    const c = place.prediction.closest[0];
    if (c && isFinite(c.dist)) {
      ctx.fillStyle = '#FFD93D';
      ctx.fillText(`closest: ${c.name} @ ${formatDistance(c.dist)} (T+${formatDuration(c.t)})`, cursorX + 10, cursorY + 10);
    }
  }
  if (place.prediction && place.prediction.crashed) {
    ctx.fillStyle = '#FF6B6B';
    ctx.fillText(`💥 impacts ${place.prediction.crashed.name} at T+${formatDuration(place.prediction.crashed.t)}`, cursorX + 10, cursorY + 24);
  }

  ctx.shadowBlur = 0;
  ctx.restore();
}

function confirmPlacement() {
  const opts = buildProbeOpts();
  if (!opts) return;
  const b = new Body(opts);
  world.bodies.push(b);
  computeAccelerations(world.bodies);
  world.selectedId = b.id;
  place.last = null;
  place.prediction = null;
  refreshBodyList();
  syncFollowSelect();
  showTip(`✓ ${b.name} launched. v = ${formatSpeed(Math.hypot(b.vx, b.vy))}`);
}

function cancelPlacement() {
  place.mode = 'idle';
  place.last = null;
  place.prediction = null;
  setActiveType(null);
}


// ============================================================
// 12. UI WIRING
// ============================================================
const $ = (id) => document.getElementById(id);

// Scenario select
$('scenario-select').addEventListener('change', (e) => loadScenario(e.target.value));
$('reset-btn').addEventListener('click', () => loadScenario(world.scenarioId));

// Help modal
const helpModal = $('help-modal');
$('help-btn').addEventListener('click', () => helpModal.classList.remove('hidden'));
$('help-close').addEventListener('click', () => helpModal.classList.add('hidden'));
$('help-go').addEventListener('click', () => helpModal.classList.add('hidden'));

// Type buttons
document.querySelectorAll('.type-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    if (place.type === btn.dataset.type) setActiveType(null);
    else setActiveType(btn.dataset.type);
  });
});
$('cancel-add-btn').addEventListener('click', cancelPlacement);

// Mass slider
$('mass-slider').addEventListener('input', (e) => {
  place.massValue = parseFloat(e.target.value);
  updateMassReadout();
  schedulePrediction();
});

// Drag sensitivity slider — log scale, exponent in [-1, 3] → [0.1, 1000] m/s/px
$('drag-slider').addEventListener('input', (e) => {
  const exp = parseFloat(e.target.value);
  place.dragSensitivity = Math.pow(10, exp);
  $('drag-val').textContent = `${formatSpeed(place.dragSensitivity)} / px`;
});

// Display toggles
['trails', 'orbits', 'labels', 'grid', 'vectors', 'nebula'].forEach(key => {
  $(`opt-${key}`).addEventListener('change', (e) => {
    display[key] = e.target.checked;
    if (key === 'trails' && !e.target.checked) {
      for (const b of world.bodies) b.trail = [];
    }
  });
});

// Warp buttons
document.querySelectorAll('.warp-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const w = parseFloat(btn.dataset.warp);
    setTimeWarp(w);
  });
});

// Camera controls
$('zoom-in-btn').addEventListener('click',
  () => cam.zoomAt(window.innerWidth / 2, window.innerHeight / 2, 1.5, window.innerWidth, window.innerHeight));
$('zoom-out-btn').addEventListener('click',
  () => cam.zoomAt(window.innerWidth / 2, window.innerHeight / 2, 1 / 1.5, window.innerWidth, window.innerHeight));
$('zoom-fit-btn').addEventListener('click',
  () => cam.fitTo(world.bodies, window.innerWidth, window.innerHeight));

// Follow select
$('follow-select').addEventListener('change', (e) => {
  const v = e.target.value;
  world.followId = v ? parseInt(v) : null;
});

// Telemetry panel buttons
$('follow-selected-btn').addEventListener('click', () => {
  if (world.selectedId) {
    world.followId = world.selectedId;
    syncFollowSelect();
  }
});
$('delete-selected-btn').addEventListener('click', () => {
  if (!world.selectedId) return;
  world.bodies = world.bodies.filter(b => b.id !== world.selectedId);
  world.selectedId = null;
  if (world.followId && !world.bodies.some(b => b.id === world.followId)) world.followId = null;
  refreshBodyList();
  syncFollowSelect();
});

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA')) return;
  switch (e.key) {
    case ' ':
      e.preventDefault();
      world.paused = !world.paused;
      updateWarpDisplay();
      break;
    case ',':
    case '<':
      stepWarp(-1); break;
    case '.':
    case '>':
      stepWarp(+1); break;
    case 'f':
    case 'F':
      if (world.selectedId) { world.followId = world.selectedId; syncFollowSelect(); }
      break;
    case 'r':
    case 'R':
      loadScenario(world.scenarioId); break;
    case 'Escape':
      if (place.mode !== 'idle') cancelPlacement();
      else { world.selectedId = null; world.followId = null; syncFollowSelect(); refreshBodyList(); }
      break;
    case 'Delete':
    case 'Backspace':
      if (world.selectedId) {
        world.bodies = world.bodies.filter(b => b.id !== world.selectedId);
        world.selectedId = null;
        refreshBodyList(); syncFollowSelect();
      }
      break;
  }
});

const WARP_LADDER = [0, 1, 10, 100, 1000, 3600, 86400, 604800, 2592000, 31557600];
function stepWarp(dir) {
  let i = WARP_LADDER.indexOf(world.timeWarp);
  if (i < 0) i = WARP_LADDER.findIndex(w => w >= world.timeWarp);
  if (i < 0) i = WARP_LADDER.length - 1;
  i = Math.max(0, Math.min(WARP_LADDER.length - 1, i + dir));
  setTimeWarp(WARP_LADDER[i]);
}
function setTimeWarp(w) {
  if (w === 0) {
    world.paused = true;
  } else {
    world.paused = false;
    world.timeWarp = w;
    world.lastWarp = w;
  }
  updateWarpDisplay();
}

function updateWarpDisplay() {
  document.querySelectorAll('.warp-btn').forEach(btn => {
    const w = parseFloat(btn.dataset.warp);
    btn.classList.toggle('active', !world.paused && w === world.timeWarp || (world.paused && w === 0));
  });
  $('warp-display').textContent = world.paused ? 'PAUSED' : formatWarp(world.timeWarp);
  const state = $('warp-state');
  state.textContent = world.paused ? 'PAUSED' : 'RUNNING';
  state.classList.toggle('paused', world.paused);
}

function syncFollowSelect() {
  const sel = $('follow-select');
  sel.value = world.followId == null ? '' : String(world.followId);
}

function refreshBodyList() {
  const list = $('body-list');
  list.innerHTML = '';
  for (const b of world.bodies) {
    const item = document.createElement('div');
    item.className = 'body-item' + (b.id === world.selectedId ? ' active' : '');
    item.innerHTML = `
      <span class="swatch" style="background:${b.color};color:${b.color}"></span>
      <span class="b-name">${escapeHtml(b.name)}</span>
      <span class="b-type">${b.type}</span>
    `;
    item.addEventListener('click', () => {
      world.selectedId = b.id;
      refreshBodyList();
    });
    list.appendChild(item);
  }
  $('body-count').textContent = world.bodies.length;
  // Refresh follow select
  const sel = $('follow-select');
  const cur = sel.value;
  sel.innerHTML = '<option value="">— None —</option>';
  for (const b of world.bodies) {
    const opt = document.createElement('option');
    opt.value = b.id;
    opt.textContent = b.name;
    sel.appendChild(opt);
  }
  sel.value = world.followId == null ? '' : String(world.followId);
}

function refreshUiAll() {
  refreshBodyList();
  updateWarpDisplay();
  syncFollowSelect();
}


// ============================================================
// 13. TELEMETRY READOUTS
// ============================================================
function updateMissionTime() {
  const t = world.simTime;
  $('mission-time').textContent = `T+ ${formatDuration(t)}`;
  const epoch = new Date(world.startEpochMs + t * 1000);
  $('sim-date').textContent = epoch.toISOString().substring(0, 10);
}

function updateScaleReadout() {
  const reads = formatScale(cam.scale);
  $('scale-readout').textContent = reads;
  $('center-readout').textContent = `${formatDistance(cam.x, true)}, ${formatDistance(cam.y, true)}`;
}

function updateTelemetryPanel() {
  const el = $('telemetry');
  const empty = $('telemetry-empty');
  const id = world.selectedId;
  const b = id != null ? world.bodies.find(x => x.id === id) : null;
  if (!b) {
    el.classList.add('hidden');
    empty.classList.remove('hidden');
    return;
  }
  el.classList.remove('hidden');
  empty.classList.add('hidden');

  $('tel-name').textContent = b.name;
  $('tel-type').textContent = b.type;
  $('tel-dot').style.background = b.color;
  $('tel-dot').style.color = b.color;
  $('tel-mass').textContent = formatMass(b.mass);

  const speed = Math.hypot(b.vx, b.vy);
  $('tel-speed').textContent = formatSpeed(speed);

  const primary = dominantAttractor(b, world.bodies);
  if (!primary) {
    $('tel-primary').textContent = '—';
    $('tel-alt').textContent = '—';
    $('tel-orbit').textContent = '—';
    $('tel-apo').textContent = '—';
    $('tel-peri').textContent = '—';
    $('tel-ecc').textContent = '—';
    $('tel-period').textContent = '—';
    return;
  }

  const dx = b.x - primary.x, dy = b.y - primary.y;
  const r = Math.sqrt(dx*dx + dy*dy);
  $('tel-primary').textContent = primary.name;
  // "altitude" — distance above primary's surface
  $('tel-alt').textContent = formatDistance(Math.max(0, r - primary.radius));

  const elem = orbitalElements(b, primary);
  $('tel-orbit').textContent = elem.orbitType;
  $('tel-ecc').textContent = elem.e.toFixed(3);
  if (elem.orbitType === 'elliptic') {
    $('tel-apo').textContent  = formatDistance(elem.apo  - primary.radius);
    $('tel-peri').textContent = formatDistance(elem.peri - primary.radius);
    $('tel-period').textContent = formatDuration(elem.period);
  } else if (elem.orbitType === 'hyperbolic') {
    $('tel-apo').textContent  = '∞ (escape)';
    $('tel-peri').textContent = formatDistance(Math.max(0, elem.peri - primary.radius));
    $('tel-period').textContent = '∞';
  } else {
    $('tel-apo').textContent  = '∞';
    $('tel-peri').textContent = formatDistance(Math.max(0, elem.peri - primary.radius));
    $('tel-period').textContent = '∞';
  }
}


// ============================================================
// 14. TOOLTIPS  + tip messages
// ============================================================
const tooltip = $('tooltip');
function showHoverTooltip(id, x, y) {
  const b = world.bodies.find(b => b.id === id);
  if (!b) return hideTooltip();
  const speed = Math.hypot(b.vx, b.vy);
  const primary = dominantAttractor(b, world.bodies);
  let html = `<div class="tt-name">${escapeHtml(b.name)}</div>
              <div class="tt-row">v = ${formatSpeed(speed)}</div>
              <div class="tt-row">m = ${formatMass(b.mass)}</div>`;
  if (primary) {
    const r = Math.hypot(b.x - primary.x, b.y - primary.y);
    html += `<div class="tt-row">r = ${formatDistance(r)} from ${escapeHtml(primary.name)}</div>`;
  }
  tooltip.innerHTML = html;
  tooltip.style.left = x + 'px';
  tooltip.style.top = y + 'px';
  tooltip.classList.remove('hidden');
}
function hideTooltip() { tooltip.classList.add('hidden'); }

let _tipTimer = null;
function showTip(msg, ms = 2500) {
  const el = $('tip-text');
  if (_tipTimer) clearTimeout(_tipTimer);
  el.textContent = msg;
  _tipTimer = setTimeout(() => {
    el.textContent = 'Tip: Scroll to zoom · Drag empty space to pan · Click any body to see its orbit data.';
    _tipTimer = null;
  }, ms);
}


// ============================================================
// 15. FORMATTERS  +  HELPERS
// ============================================================
function hexToRgba(hex, a) {
  if (hex.startsWith('rgba') || hex.startsWith('rgb')) return hex;
  const h = hex.replace('#', '');
  const v = h.length === 3
    ? h.split('').map(c => parseInt(c + c, 16))
    : [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  return `rgba(${v[0]},${v[1]},${v[2]},${a})`;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function formatDistance(m, signed = false) {
  const sign = m < 0 ? '-' : (signed ? '+' : '');
  const v = Math.abs(m);
  if (v >= AU * 0.05)        return `${sign}${(v / AU).toFixed(v >= AU * 10 ? 1 : 3)} AU`;
  if (v >= 1e9)              return `${sign}${(v / 1e9).toFixed(2)} Mkm`;
  if (v >= 1e6)              return `${sign}${(v / 1e6).toFixed(2)} kkm`;   // thousand km
  if (v >= 1e3)              return `${sign}${(v / 1e3).toFixed(1)} km`;
  return `${sign}${v.toFixed(0)} m`;
}

function formatSpeed(mps) {
  const v = Math.abs(mps);
  if (v >= 1e6) return `${(v / 1000).toFixed(0)} km/s`;
  if (v >= 1000) return `${(v / 1000).toFixed(2)} km/s`;
  if (v >= 1)    return `${v.toFixed(1)} m/s`;
  if (v >= 0.01) return `${v.toFixed(2)} m/s`;
  return `${v.toFixed(3)} m/s`;
}

function formatMass(kg) {
  if (!isFinite(kg) || kg <= 0) return '—';
  if (kg >= 1e29) return `${(kg / SOLAR_MASS).toFixed(2)} M☉`;
  if (kg >= 1e23) return `${(kg / EARTH_MASS).toFixed(2)} M⊕`;
  if (kg >= 1e3)  return `${kg.toExponential(2)} kg`;
  return `${kg.toFixed(1)} kg`;
}

function formatDuration(s) {
  if (!isFinite(s)) return '∞';
  if (s < 60)         return `${s.toFixed(1)} s`;
  if (s < 3600)       return `${(s / 60).toFixed(1)} min`;
  if (s < 86400)      return `${(s / 3600).toFixed(2)} h`;
  if (s < 30 * DAY)   return `${(s / DAY).toFixed(2)} d`;
  if (s < YEAR)       return `${(s / DAY).toFixed(0)} d`;
  return `${(s / YEAR).toFixed(2)} y`;
}

function formatWarp(w) {
  if (w < 1)        return `${w.toFixed(2)}×`;
  if (w < 1000)     return `${w.toFixed(0)}×`;
  if (w < 100000)   return `${(w / 1000).toFixed(1)}k×`;
  if (w < 1e8)      return `${(w / 1e6).toFixed(2)}M×`;
  return `${w.toExponential(1)}×`;
}

function formatScale(scale) {
  // "100 px = X" style
  const metersPerPx = 1 / scale;
  return `100 px ≈ ${formatDistance(100 * metersPerPx)}`;
}


// ============================================================
// 16. BOOT
// ============================================================
loadScenario('inner_solar');
updateMassReadout();
$('drag-val').textContent = `${formatSpeed(place.dragSensitivity)} / px`;

// Show help on first visit only
try {
  if (!localStorage.getItem('orbitkit-seen')) {
    helpModal.classList.remove('hidden');
    localStorage.setItem('orbitkit-seen', '1');
  }
} catch (_) { /* localStorage may be blocked */ }

})();
