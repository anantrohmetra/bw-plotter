// ═══════════════════════════════════════════════════════════════════
//  NEURAL NETWORK  [4 → 12 → 8 → 3]
//  Xavier init · ReLU hidden · Sigmoid output
//  Outputs: separation, alignment, cohesion ∈ [0,1]
// ═══════════════════════════════════════════════════════════════════
class NeuralNet {
  constructor() { this.init(); }

  init() {
    this.W1 = this._x(4,  12);  this.b1 = new Float32Array(12);
    this.W2 = this._x(12,  8);  this.b2 = new Float32Array(8);
    this.W3 = this._x(8,   3);  this.b3 = new Float32Array(3);
  }

  _x(fi, fo) {
    const lim = Math.sqrt(6 / (fi + fo));
    return Float32Array.from({ length: fi * fo }, () => (Math.random() * 2 - 1) * lim);
  }

  _layer(x, W, b, ni, no, fn) {
    const o = new Float32Array(no);
    for (let j = 0; j < no; j++) {
      let s = b[j];
      for (let i = 0; i < ni; i++) s += x[i] * W[i * no + j];
      o[j] = fn(s);
    }
    return o;
  }

  forward(x4) {
    const h1 = this._layer(x4, this.W1, this.b1, 4,  12, x => Math.max(0, x));
    const h2 = this._layer(h1, this.W2, this.b2, 12,  8, x => Math.max(0, x));
    const o  = this._layer(h2, this.W3, this.b3, 8,   3, x => 1 / (1 + Math.exp(-x)));
    return { sep: o[0], ali: o[1], coh: o[2] };
  }
}

// ═══════════════════════════════════════════════════════════════════
//  BOID — renders as a flocking LINE (no silhouette, just a stroke)
//  Each boid records its path as vector data for SVG export
// ═══════════════════════════════════════════════════════════════════
class Boid {
  constructor(x, y) {
    this.pos     = createVector(x ?? random(W), y ?? random(H));
    this.vel     = p5.Vector.random2D().mult(random(0.8, 2.5));
    this.acc     = createVector(0, 0);

    // Similar but not identical visual size per boid
    this.weight    = random(0.4, 2.0);          // base stroke thickness
    this.lineAlpha = random(190, 255);          // jet-black, high opacity
    this.phase     = random(TWO_PI);            // for calligraphic modulation

    // Vector path data for infinite-resolution SVG export
    // Entries are {x, y} points; `null` marks a sub-path break (wrap)
    this.svgPts    = [];
    this.lastSvgPt = null;

    this.prevPos = null;
  }

  // ── Flocking ─────────────────────────────────────────────────
  flock(boids) {
    const per    = PARAMS.perception;
    const sepR   = per * 0.42;
    const spd    = PARAMS.speed;
    const maxF   = 0.14;

    let sx = 0, sy = 0, nS = 0;
    let ax = 0, ay = 0;
    let cx = 0, cy = 0, nF = 0;

    for (const o of boids) {
      if (o === this) continue;
      const dx = o.pos.x - this.pos.x;
      const dy = o.pos.y - this.pos.y;
      const d2 = dx * dx + dy * dy;
      if (d2 > per * per) continue;
      const d = Math.sqrt(d2) || 0.001;

      ax += o.vel.x;  ay += o.vel.y;
      cx += o.pos.x;  cy += o.pos.y;
      nF++;

      if (d < sepR) {
        sx -= dx / d;  sy -= dy / d;
        nS++;
      }
    }

    if (nS > 0) {
      const f = createVector(sx / nS, sy / nS).setMag(spd).sub(this.vel).limit(maxF);
      this.acc.add(f.mult(PARAMS.separation));
    }
    if (nF > 0) {
      const af = createVector(ax / nF, ay / nF).setMag(spd).sub(this.vel).limit(maxF);
      this.acc.add(af.mult(PARAMS.alignment));

      const cf = createVector(cx / nF - this.pos.x, cy / nF - this.pos.y)
                   .setMag(spd).sub(this.vel).limit(maxF);
      this.acc.add(cf.mult(PARAMS.cohesion));
    }
  }

  applyField() {
    if (!forceField) return;
    const cell  = sampleField(this.pos.x, this.pos.y);
    const force = createVector(cell.fx, cell.fy).mult(PARAMS.fieldPull).limit(0.22);
    this.acc.add(force);
  }

  // ── Physics update ────────────────────────────────────────────
  update(boids) {
    this.prevPos = this.pos.copy();

    this.flock(boids);
    this.applyField();

    this.vel.add(this.acc).limit(PARAMS.speed);
    if (this.vel.mag() < 0.25) this.vel.setMag(0.25);
    this.pos.add(this.vel);
    this.acc.set(0, 0);

    // Toroidal wrap
    if      (this.pos.x < -20)     this.pos.x = W + 20;
    else if (this.pos.x > W + 20)  this.pos.x = -20;
    if      (this.pos.y < -20)     this.pos.y = H + 20;
    else if (this.pos.y > H + 20)  this.pos.y = -20;

    // ── Record SVG point ────────────────────────────────────────
    const px = Math.round(this.pos.x * 10) / 10;
    const py = Math.round(this.pos.y * 10) / 10;

    if (this.lastSvgPt) {
      const dx  = px - this.lastSvgPt.x;
      const dy  = py - this.lastSvgPt.y;
      const d   = Math.hypot(dx, dy);

      // Wrap detected: big jump → start a new sub-path
      if (d > W * 0.25) {
        this.svgPts.push(null);
        this.lastSvgPt = null;
      } else if (d < 1.2) {
        return;  // skip points that are too close (keeps file small)
      }
    }

    const pt = { x: px, y: py };
    this.svgPts.push(pt);
    this.lastSvgPt = pt;
  }

  // ── Canvas line rendering (calligraphic segment this frame) ───
  drawLine() {
    if (!this.prevPos) return;

    // Skip wrap-teleport lines on canvas
    const dx  = this.pos.x - this.prevPos.x;
    const dy  = this.pos.y - this.prevPos.y;
    const len = Math.hypot(dx, dy);
    if (len > 50) return;

    // Velocity-reactive calligraphic weight: slower = thicker
    const spd = this.vel.mag();
    const k   = 1 - Math.min(spd / (PARAMS.speed + 0.001), 1) * 0.55;
    const w   = this.weight * (0.75 + k * 0.6)
              + Math.sin(frameCount * 0.04 + this.phase) * 0.12;

    // Jet black, no RGB wobble
    stroke(FG_VAL, this.lineAlpha);
    strokeWeight(Math.max(0.35, w));
    line(this.prevPos.x, this.prevPos.y, this.pos.x, this.pos.y);
  }
}

// ═══════════════════════════════════════════════════════════════════
//  GLOBALS
//  A3 portrait @ ~96 DPI: 794 × 1123 px  (ratio = √2)
// ═══════════════════════════════════════════════════════════════════
const W = 794, H = 1123;

let net, boids, forceField;
let BG_VAL = 255, FG_VAL = 0;   // flipped via invert button
let genCount = 0;

const PARAMS = {
  separation: 1.5,
  alignment:  1.2,
  cohesion:   1.0,
  boids:      160,
  speed:      2.0,
  perception: 65,
  trail:      45,    // kept for slider compatibility (unused by line rendering)
  fade:       9,
  fieldPull:  1.0,
};

const SLIDER_DEFS = [
  ['separation', 'SEPARATION',  0,     3.5,  0.01,  2],
  ['alignment',  'ALIGNMENT',   0,     3.5,  0.01,  2],
  ['cohesion',   'COHESION',    0,     3.5,  0.01,  2],
  ['boids',      'BOIDS',       10,    500,  1,     0],
  ['speed',      'SPEED',       0.2,   6,    0.05,  2],
  ['perception', 'PERCEPTION',  15,    200,  1,     0],
  ['fieldPull',  'FIELD PULL',  0,     3,    0.01,  2],
  ['fade',       'FADE',        1,     40,   1,     0],
];

// ═══════════════════════════════════════════════════════════════════
//  P5 SETUP
// ═══════════════════════════════════════════════════════════════════
function setup() {
  const cnv = createCanvas(W, H);
  cnv.parent('canvas-container');
  pixelDensity(1);
  strokeCap(ROUND);
  strokeJoin(ROUND);
  net = new NeuralNet();
  initSliders();
  generate();
}

function keyPressed() {
  // Ignore keys while typing in inputs (shouldn't happen here, but safe)
  if (document.activeElement && document.activeElement.tagName === 'INPUT') return;

  if (keyCode === ENTER) generate();
  else if (key === 'r' || key === 'R') { net.init(); generate(); }
  else if (key === 's' || key === 'S') saveSVG();
  else if (key === 'i' || key === 'I') invertBW();
}

// ═══════════════════════════════════════════════════════════════════
//  DRAW LOOP
// ═══════════════════════════════════════════════════════════════════
function draw() {
  // Slow background fade — lines accumulate into a painting
  noStroke();
  fill(BG_VAL, BG_VAL, BG_VAL, PARAMS.fade);
  rect(0, 0, W, H);

  reconcileBoidCount();

  // Update physics then draw each boid as a single line segment
  for (const b of boids) b.update(boids);
  for (const b of boids) b.drawLine();
}

// ═══════════════════════════════════════════════════════════════════
//  GENERATE
//  NN → flocking weights   |   random → rendering style + B/W flip
// ═══════════════════════════════════════════════════════════════════
function generate() {
  genCount++;

  const t   = millis() * 0.0002 + random(500);
  const inp = new Float32Array([
    noise(t,       0,    0),
    noise(0,       t,    0.5),
    noise(0.7,     0,    t),
    noise(t * 1.3, t,    0.3),
  ]);
  const out = net.forward(inp);

  PARAMS.separation = out.sep * 3.2;
  PARAMS.alignment  = out.ali * 3.2;
  PARAMS.cohesion   = out.coh * 3.2;

  PARAMS.boids      = floor(random(55,  300));
  PARAMS.speed      = random(0.4,  4.0);
  PARAMS.perception = floor(random(20,  160));
  PARAMS.fade       = floor(random(2,   18));
  PARAMS.fieldPull  = random(0,    2.5);

  buildForceField(out.ali, out.coh, out.sep);
  buildBoids();     // also clears all SVG path data

  background(BG_VAL);
  syncSliders();

  document.getElementById('gen-info').textContent =
    `#${String(genCount).padStart(3, '0')}  ` +
    `SEP ${out.sep.toFixed(2)} · ALI ${out.ali.toFixed(2)} · COH ${out.coh.toFixed(2)}`;
}

// ═══════════════════════════════════════════════════════════════════
//  BOID LIFECYCLE
// ═══════════════════════════════════════════════════════════════════
function buildBoids() {
  boids = Array.from({ length: floor(PARAMS.boids) }, () => new Boid());
}

function reconcileBoidCount() {
  const n = floor(PARAMS.boids);
  while (boids.length < n) boids.push(new Boid(random(W), random(H)));
  while (boids.length > n) boids.pop();
}

// ═══════════════════════════════════════════════════════════════════
//  JULIA FORCE FIELD  — 80×80 gradient of Julia iteration count
// ═══════════════════════════════════════════════════════════════════
function buildForceField(ali, coh, sep) {
  const RES   = 80;
  const cMag  = 0.35 + coh * 0.50;
  const c_re  = cMag * Math.cos(ali * Math.PI * 2);
  const c_im  = cMag * Math.sin(ali * Math.PI * 2);
  const zoom  = 0.5 + sep * 2.2;
  const MAX   = 64;
  const DELTA = 10;

  forceField = [];
  for (let gy = 0; gy < RES; gy++) {
    forceField.push([]);
    for (let gx = 0; gx < RES; gx++) {
      const px = (gx + 0.5) / RES * W;
      const py = (gy + 0.5) / RES * H;

      const i0 = _juliaIter(px,         py,         c_re, c_im, zoom, MAX);
      const iR = _juliaIter(px + DELTA, py,         c_re, c_im, zoom, MAX);
      const iD = _juliaIter(px,         py + DELTA, c_re, c_im, zoom, MAX);

      const dx  = iR - i0;
      const dy  = iD - i0;
      const mag = Math.sqrt(dx * dx + dy * dy) || 1;

      forceField[gy].push({ fx: dx / mag, fy: dy / mag });
    }
  }
}

function _juliaIter(px, py, c_re, c_im, zoom, MAX) {
  let re = (px / W - 0.5) * zoom;
  let im = (py / H - 0.5) * zoom;
  let n  = 0;
  while (re * re + im * im <= 4 && n < MAX) {
    const tmp = re * re - im * im + c_re;
    im  = 2 * re * im + c_im;
    re  = tmp;
    n++;
  }
  return n;
}

function sampleField(px, py) {
  const RES = forceField.length;
  const gx  = Math.min(Math.max(Math.floor(px / W * RES), 0), RES - 1);
  const gy  = Math.min(Math.max(Math.floor(py / H * RES), 0), RES - 1);
  return forceField[gy][gx];
}

// ═══════════════════════════════════════════════════════════════════
//  SVG EXPORT  — infinite resolution, true A3 (297mm × 420mm)
//  Each boid's path becomes one <path> element with move-to/line-to
// ═══════════════════════════════════════════════════════════════════
function invertBW() {
  const tmp = BG_VAL;
  BG_VAL = FG_VAL;
  FG_VAL = tmp;
  background(BG_VAL);

  // Reflect theme onto the control panel
  document.body.classList.toggle('theme-dark', BG_VAL === 0);
}

function saveSVG() {
  const bgHex = BG_VAL === 0 ? '#000000' : '#ffffff';
  const fgHex = FG_VAL === 0 ? '#000000' : '#ffffff';

  let svg =
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<svg xmlns="http://www.w3.org/2000/svg"\n` +
    `     width="297mm" height="420mm"\n` +
    `     viewBox="0 0 ${W} ${H}">\n` +
    `  <rect width="${W}" height="${H}" fill="${bgHex}"/>\n` +
    `  <g fill="none" stroke="${fgHex}" stroke-linecap="round" stroke-linejoin="round">\n`;

  let nSegs = 0;
  for (const b of boids) {
    if (b.svgPts.length < 2) continue;

    // Build `d` attribute — M starts a new sub-path, L continues it
    let d = '';
    let startNew = true;
    for (const pt of b.svgPts) {
      if (pt === null) { startNew = true; continue; }
      if (startNew) { d += `M${pt.x} ${pt.y}`; startNew = false; }
      else          { d += ` L${pt.x} ${pt.y}`; }
    }
    if (!d) continue;

    const opacity = (b.lineAlpha / 255).toFixed(3);
    svg += `    <path d="${d}" stroke-width="${b.weight.toFixed(2)}" stroke-opacity="${opacity}"/>\n`;
    nSegs++;
  }

  svg += `  </g>\n</svg>\n`;

  // Trigger download
  const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url;
  a.download = `neural-boids-a3-${String(genCount).padStart(3, '0')}-${Date.now()}.svg`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  // Brief UI feedback
  const btn = document.getElementById('save-btn');
  if (btn) {
    const prev = btn.textContent;
    btn.textContent = `SAVED · ${nSegs} PATHS`;
    setTimeout(() => { btn.textContent = prev; }, 1400);
  }
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDER SYSTEM
// ═══════════════════════════════════════════════════════════════════
function initSliders() {
  for (const [id, , min, max, step, dec] of SLIDER_DEFS) {
    const sl = document.getElementById(`sl-${id}`);
    const vl = document.getElementById(`vl-${id}`);
    if (!sl || !vl) continue;
    sl.min = min;  sl.max = max;  sl.step = step;
    sl.value = PARAMS[id];
    vl.textContent = Number(PARAMS[id]).toFixed(dec);
    _setFill(sl, min, max);

    sl.addEventListener('input', () => {
      const v = parseFloat(sl.value);
      PARAMS[id] = v;
      vl.textContent = v.toFixed(dec);
      _setFill(sl, min, max);
    });
  }
}

function syncSliders() {
  for (const [id, , min, max, , dec] of SLIDER_DEFS) {
    const sl = document.getElementById(`sl-${id}`);
    const vl = document.getElementById(`vl-${id}`);
    if (!sl || !vl) continue;
    sl.value = PARAMS[id];
    vl.textContent = Number(PARAMS[id]).toFixed(dec);
    _setFill(sl, min, max);
  }
}

function _setFill(sl, min, max) {
  const pct = ((sl.value - min) / (max - min) * 100).toFixed(1);
  sl.style.setProperty('--fill', `${pct}%`);
}
