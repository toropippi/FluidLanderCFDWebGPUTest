const N = 128;
const L = 5.0;
const U = 0.75;
const DX = L / N;
const CFL = 0.1;
const DT = CFL * DX / Math.abs(U);

const canvas = document.getElementById("plotCanvas");
const ctx = canvas.getContext("2d", { alpha: false });
const timeValue = document.getElementById("timeValue");
const stepValue = document.getElementById("stepValue");
const pauseButton = document.getElementById("pauseButton");
const resetButton = document.getElementById("resetButton");
const schemeSelect = document.getElementById("schemeSelect");
const stepsPerTickInput = document.getElementById("stepsPerTick");
const selectedSwatch = document.getElementById("selectedSwatch");
const selectedLegend = document.getElementById("selectedLegend");

let running = true;
let stepCount = 0;
let t = 0;
let initial = new Float64Array(N);
let field = new Float64Array(N);
let fieldGrad = new Float64Array(N);

function wrapIndex(i) {
  return ((i % N) + N) % N;
}

function initialProfile(x) {
  return x > 0.25 && x < 0.75 ? 1.0 : 0.0;
}

function reset() {
  stepCount = 0;
  t = 0;
  for (let i = 0; i < N; i++) {
    const x = (i + 0.5) * DX;
    initial[i] = initialProfile(x);
  }
  field.set(initial);
  recomputeGradient();
  draw();
}

function recomputeGradient() {
  for (let i = 0; i < N; i++) {
    fieldGrad[i] = 0.5 * (field[wrapIndex(i + 1)] - field[wrapIndex(i - 1)]);
  }
}

function stepUpwind(src) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    if (U >= 0) {
      dst[i] = src[i] - c * (src[i] - src[wrapIndex(i - 1)]);
    } else {
      dst[i] = src[i] - c * (src[wrapIndex(i + 1)] - src[i]);
    }
  }
  return dst;
}

function stepRk3(src, eulerStep) {
  const u1 = eulerStep(src);
  const fe1 = eulerStep(u1);
  const u2 = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    u2[i] = 0.75 * src[i] + 0.25 * fe1[i];
  }
  const fe2 = eulerStep(u2);
  const dst = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    dst[i] = (src[i] + 2 * fe2[i]) / 3;
  }
  return dst;
}

function stepSemiLinear(src) {
  const dst = new Float64Array(N);
  const back = U * DT / DX;
  for (let i = 0; i < N; i++) {
    const x = i - back;
    const i0 = Math.floor(x);
    const frac = x - i0;
    const a = src[wrapIndex(i0)];
    const b = src[wrapIndex(i0 + 1)];
    dst[i] = a * (1 - frac) + b * frac;
  }
  return dst;
}

function stepLaxWendroff(src) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    const im = src[wrapIndex(i - 1)];
    const ip = src[wrapIndex(i + 1)];
    dst[i] = src[i] - 0.5 * c * (ip - im) + 0.5 * c * c * (ip - 2 * src[i] + im);
  }
  return dst;
}

function stepCentral(src) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    dst[i] = src[i] - 0.5 * c * (src[wrapIndex(i + 1)] - src[wrapIndex(i - 1)]);
  }
  return dst;
}

function quickFace(src, i, c) {
  if (c >= 0) {
    return (-src[wrapIndex(i - 1)] + 6 * src[wrapIndex(i)] + 3 * src[wrapIndex(i + 1)]) / 8;
  }
  return (-src[wrapIndex(i + 2)] + 6 * src[wrapIndex(i + 1)] + 3 * src[wrapIndex(i)]) / 8;
}

function stepQuick(src) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    dst[i] = src[i] - c * (quickFace(src, i, c) - quickFace(src, i - 1, c));
  }
  return dst;
}

function quickestFace(src, i, c) {
  const a = Math.abs(c);
  if (c >= 0) {
    const fm = src[wrapIndex(i - 1)];
    const f0 = src[wrapIndex(i)];
    const fp = src[wrapIndex(i + 1)];
    return 0.5 * (f0 + fp) - ((1 - a * a) / 6) * (fp - 2 * f0 + fm);
  }
  const fm = src[wrapIndex(i + 2)];
  const f0 = src[wrapIndex(i + 1)];
  const fp = src[wrapIndex(i)];
  return 0.5 * (f0 + fp) - ((1 - a * a) / 6) * (fp - 2 * f0 + fm);
}

function stepQuickest(src) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    dst[i] = src[i] - c * (quickestFace(src, i, c) - quickestFace(src, i - 1, c));
  }
  return dst;
}

function stepKawamuraKuwabara(src) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    if (c >= 0) {
      const d =
        (2 * src[wrapIndex(i + 1)] + 3 * src[i] - 6 * src[wrapIndex(i - 1)] + src[wrapIndex(i - 2)]) / 6;
      dst[i] = src[i] - c * d;
    } else {
      const d =
        (-2 * src[wrapIndex(i - 1)] - 3 * src[i] + 6 * src[wrapIndex(i + 1)] - src[wrapIndex(i + 2)]) / 6;
      dst[i] = src[i] - c * d;
    }
  }
  return dst;
}

function stepEno(src) {
  return stepEnoRkEuler(src);
}

function enoFace(src, i, c) {
  const positive = c >= 0;
  const sign = positive ? 1 : -1;
  const base = positive ? i : i + 1;
  const fmm = src[wrapIndex(base - 2 * sign)];
  const fm = src[wrapIndex(base - sign)];
  const f0 = src[wrapIndex(base)];
  const fp = src[wrapIndex(base + sign)];
  const fpp = src[wrapIndex(base + 2 * sign)];
  const smoothLeft = Math.abs(fmm - 2 * fm + f0);
  const smoothCenter = Math.abs(fm - 2 * f0 + fp);
  const smoothRight = Math.abs(f0 - 2 * fp + fpp);
  if (smoothLeft <= smoothCenter && smoothLeft <= smoothRight) {
    return (2 * fmm - 7 * fm + 11 * f0) / 6;
  }
  if (smoothCenter <= smoothRight) {
    return (-fm + 5 * f0 + 2 * fp) / 6;
  }
  return (2 * f0 + 5 * fp - fpp) / 6;
}

function stepEnoRkEuler(src) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    dst[i] = src[i] - c * (enoFace(src, i, c) - enoFace(src, i - 1, c));
  }
  return dst;
}

function wenoFace(src, i, c) {
  const positive = c >= 0;
  const sign = positive ? 1 : -1;
  const base = positive ? i : i + 1;
  const fm2 = src[wrapIndex(base - 2 * sign)];
  const fm1 = src[wrapIndex(base - sign)];
  const f0 = src[wrapIndex(base)];
  const fp1 = src[wrapIndex(base + sign)];
  const fp2 = src[wrapIndex(base + 2 * sign)];
  const q0 = (2 * fm2 - 7 * fm1 + 11 * f0) / 6;
  const q1 = (-fm1 + 5 * f0 + 2 * fp1) / 6;
  const q2 = (2 * f0 + 5 * fp1 - fp2) / 6;
  const b0 = (13 / 12) * (fm2 - 2 * fm1 + f0) ** 2 + 0.25 * (fm2 - 4 * fm1 + 3 * f0) ** 2;
  const b1 = (13 / 12) * (fm1 - 2 * f0 + fp1) ** 2 + 0.25 * (fm1 - fp1) ** 2;
  const b2 = (13 / 12) * (f0 - 2 * fp1 + fp2) ** 2 + 0.25 * (3 * f0 - 4 * fp1 + fp2) ** 2;
  const eps = 1e-6;
  const a0 = 0.1 / (eps + b0) ** 2;
  const a1 = 0.6 / (eps + b1) ** 2;
  const a2 = 0.3 / (eps + b2) ** 2;
  const s = a0 + a1 + a2;
  return (a0 * q0 + a1 * q1 + a2 * q2) / s;
}

function stepWeno(src) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    dst[i] = src[i] - c * (wenoFace(src, i, c) - wenoFace(src, i - 1, c));
  }
  return dst;
}

function stepSemiLinearWithC(src, c) {
  const dst = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const x = i - c;
    const i0 = Math.floor(x);
    const frac = x - i0;
    dst[i] = src[wrapIndex(i0)] * (1 - frac) + src[wrapIndex(i0 + 1)] * frac;
  }
  return dst;
}

function stepBfecc(src) {
  const c = U * DT / DX;
  const forward = stepSemiLinearWithC(src, c);
  const backward = stepSemiLinearWithC(forward, -c);
  const corrected = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    corrected[i] = src[i] + 0.5 * (src[i] - backward[i]);
  }
  return stepSemiLinearWithC(corrected, c);
}

function stepMacCormack(src) {
  const dst = new Float64Array(N);
  const pred = new Float64Array(N);
  const c = U * DT / DX;
  for (let i = 0; i < N; i++) {
    if (c >= 0) {
      pred[i] = src[i] - c * (src[i] - src[wrapIndex(i - 1)]);
    } else {
      pred[i] = src[i] - c * (src[wrapIndex(i + 1)] - src[i]);
    }
  }
  for (let i = 0; i < N; i++) {
    if (c >= 0) {
      dst[i] = 0.5 * (src[i] + pred[i] - c * (pred[wrapIndex(i + 1)] - pred[i]));
    } else {
      dst[i] = 0.5 * (src[i] + pred[i] - c * (pred[i] - pred[wrapIndex(i - 1)]));
    }
  }
  return dst;
}

function stepCipCore() {
  const dst = new Float64Array(N);
  const gradDst = new Float64Array(N);
  const xi = -U * DT / DX;
  const isn = xi === 0 ? 0 : (xi > 0 ? -1 : 1);

  for (let i = 0; i < N; i++) {
    const up = wrapIndex(i - isn);
    const f0 = field[i];
    const f1 = field[up];
    const g0 = fieldGrad[i];
    const g1 = fieldGrad[up];

    const a = g1 + g0 - 2 * isn * (f0 - f1);
    const b = 3 * (f1 - f0) + (g1 + 2 * g0) * isn;
    dst[i] = ((a * xi + b) * xi + g0) * xi + f0;
    gradDst[i] = (3 * a * xi + 2 * b) * xi + g0;
  }

  field = dst;
  fieldGrad = gradDst;
}

function stepCip() {
  stepCipCore();
}

function stepRcip() {
  const dst = new Float64Array(N);
  const gradDst = new Float64Array(N);
  const xi = -U * DT / DX;
  const isn = xi === 0 ? 0 : (xi > 0 ? -1 : 1);
  const eps = 1e-12;

  for (let i = 0; i < N; i++) {
    const up = wrapIndex(i - isn);
    const f0 = field[i];
    const f1 = field[up];
    const d0 = fieldGrad[i];
    const d1 = fieldGrad[up];
    const interval = -isn;
    const slope = (f1 - f0) / interval;
    const left = slope - d0;
    const right = d1 - slope;

    let beta = 0;
    if (Math.abs(left) > eps || Math.abs(right) > eps) {
      const safeRight = Math.abs(right) > eps ? right : Math.sign(right || left || 1) * eps;
      beta = (Math.abs(left / safeRight) - 1) / interval;
    }

    const a1 = d0 + f0 * beta;
    const a3 = (d0 - slope + (d1 - slope) * (1 + beta * interval)) / (interval * interval);
    const a2 = slope * beta + (slope - d0) / interval - a3 * interval;

    const numerator = f0 + a1 * xi + a2 * xi * xi + a3 * xi * xi * xi;
    const denominator = 1 + beta * xi;
    const safeDenominator = Math.abs(denominator) > eps
      ? denominator
      : Math.sign(denominator || 1) * eps;
    const numeratorDx = a1 + 2 * a2 * xi + 3 * a3 * xi * xi;

    dst[i] = numerator / safeDenominator;
    gradDst[i] = (numeratorDx * safeDenominator - beta * numerator) / (safeDenominator * safeDenominator);
  }

  field = dst;
  fieldGrad = gradDst;
}

function minmod(a, b) {
  if (a * b <= 0) return 0;
  return Math.sign(a) * Math.min(Math.abs(a), Math.abs(b));
}

function linearSlope(src, i) {
  return minmod(src[wrapIndex(i)] - src[wrapIndex(i - 1)], src[wrapIndex(i + 1)] - src[wrapIndex(i)]);
}

function lagrangeValue(points, xs, x) {
  let sum = 0;
  for (let k = 0; k < points.length; k++) {
    let basis = 1;
    for (let m = 0; m < points.length; m++) {
      if (m !== k) {
        basis *= (x - xs[m]) / (xs[k] - xs[m]);
      }
    }
    sum += points[k] * basis;
  }
  return sum;
}

function reconstructionValue(src, i, s, order) {
  if (order <= 1) {
    return src[wrapIndex(i)];
  }
  if (order === 2) {
    return src[wrapIndex(i)] + linearSlope(src, i) * s;
  }
  if (order === 3) {
    return lagrangeValue(
      [src[wrapIndex(i - 1)], src[wrapIndex(i)], src[wrapIndex(i + 1)]],
      [-1, 0, 1],
      s
    );
  }
  return lagrangeValue(
    [src[wrapIndex(i - 1)], src[wrapIndex(i)], src[wrapIndex(i + 1)], src[wrapIndex(i + 2)]],
    [-1, 0, 1, 2],
    s
  );
}

function integrateSliver(src, cell, a, b, order) {
  const mid = 0.5 * (a + b);
  const half = 0.5 * (b - a);
  const q = [0.3399810435848563, 0.8611363115940526];
  const w = [0.6521451548625461, 0.34785484513745385];
  let sum = 0;
  for (let k = 0; k < 2; k++) {
    const s0 = mid - half * q[k];
    const s1 = mid + half * q[k];
    sum += w[k] * (reconstructionValue(src, cell, s0, order) + reconstructionValue(src, cell, s1, order));
  }
  return half * sum;
}

function stepConservativeOrder(src, order) {
  const dst = new Float64Array(N);
  const c = U * DT / DX;
  const amount = Math.min(1, Math.abs(c));
  for (let i = 0; i < N; i++) {
    if (c >= 0) {
      const outflow = integrateSliver(src, i, 0.5 - amount, 0.5, order);
      const inflow = integrateSliver(src, wrapIndex(i - 1), 0.5 - amount, 0.5, order);
      dst[i] = src[i] - outflow + inflow;
    } else {
      const outflow = integrateSliver(src, i, -0.5, -0.5 + amount, order);
      const inflow = integrateSliver(src, wrapIndex(i + 1), -0.5, -0.5 + amount, order);
      dst[i] = src[i] - outflow + inflow;
    }
  }
  return dst;
}

function advanceOneStep() {
  if (schemeSelect.value === "semiLinear") {
    field = stepSemiLinear(field);
  } else if (schemeSelect.value === "laxWendroff") {
    field = stepLaxWendroff(field);
  } else if (schemeSelect.value === "cip") {
    stepCip();
  } else if (schemeSelect.value === "central") {
    field = stepCentral(field);
  } else if (schemeSelect.value === "centralRk") {
    field = stepRk3(field, stepCentral);
  } else if (schemeSelect.value === "quick") {
    field = stepQuick(field);
  } else if (schemeSelect.value === "quickRk") {
    field = stepRk3(field, stepQuick);
  } else if (schemeSelect.value === "quickest") {
    field = stepQuickest(field);
  } else if (schemeSelect.value === "quickestRk") {
    field = stepRk3(field, stepQuickest);
  } else if (schemeSelect.value === "kawamuraKuwabara") {
    field = stepKawamuraKuwabara(field);
  } else if (schemeSelect.value === "kawamuraKuwabaraRk") {
    field = stepRk3(field, stepKawamuraKuwabara);
  } else if (schemeSelect.value === "eno") {
    field = stepEno(field);
  } else if (schemeSelect.value === "enoRk") {
    field = stepRk3(field, stepEnoRkEuler);
  } else if (schemeSelect.value === "weno") {
    field = stepWeno(field);
  } else if (schemeSelect.value === "wenoRk") {
    field = stepRk3(field, stepWeno);
  } else if (schemeSelect.value === "bfecc") {
    field = stepBfecc(field);
  } else if (schemeSelect.value === "maccormack") {
    field = stepMacCormack(field);
  } else if (schemeSelect.value === "rcip") {
    stepRcip();
  } else if (schemeSelect.value === "cipCsl2") {
    field = stepConservativeOrder(field, 2);
  } else if (schemeSelect.value === "cipCsl3") {
    field = stepConservativeOrder(field, 3);
  } else if (schemeSelect.value === "cipCsl4") {
    field = stepConservativeOrder(field, 4);
  } else if (schemeSelect.value === "conservativeSemiLagrangian") {
    field = stepConservativeOrder(field, 1);
  } else if (schemeSelect.value === "upwind") {
    field = stepUpwind(field);
  } else if (schemeSelect.value === "upwindRk") {
    field = stepRk3(field, stepUpwind);
  } else {
    return;
  }
  stepCount += 1;
  t += DT;
}

function drawAxes(plot) {
  ctx.strokeStyle = "#334052";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(plot.x, plot.y + plot.h);
  ctx.lineTo(plot.x + plot.w, plot.y + plot.h);
  ctx.moveTo(plot.x, plot.y);
  ctx.lineTo(plot.x, plot.y + plot.h);
  ctx.stroke();
}

function yToScreen(value, plot) {
  const v = (value + 0.25) / 1.5;
  return plot.y + plot.h * (1 - v);
}

function drawLine(values, color, plot, width = 2, dashed = false) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dashed) {
    ctx.setLineDash([7, 6]);
  }
  ctx.beginPath();
  for (let i = 0; i < N; i++) {
    const x = plot.x + (i / (N - 1)) * plot.w;
    const y = yToScreen(values[i], plot);
    if (i === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
  ctx.restore();
}

function draw() {
  ctx.fillStyle = "#090b10";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const plot = { x: 56, y: 40, w: canvas.width - 86, h: canvas.height - 98 };
  drawAxes(plot);

  ctx.fillStyle = "#aeb9c8";
  ctx.font = "18px system-ui, sans-serif";
  ctx.fillText("1D advection: box profile deformation over time", plot.x, 25);
  ctx.font = "13px system-ui, sans-serif";
  ctx.fillText("periodic boundary, N=128, L=5.0, u=0.75, dt=0.1*dx/u", plot.x, canvas.height - 22);

  const selected = selectedScheme();
  drawLine(field, selected.color, plot, 2);
  selectedSwatch.style.background = selected.color;
  selectedLegend.textContent = selected.label;

  timeValue.textContent = t.toFixed(3);
  stepValue.textContent = String(stepCount);
}

function selectedScheme() {
  if (schemeSelect.value === "semiLinear") {
    return { color: "#63a6ff", label: "semi-Lagrangian linear" };
  }
  if (schemeSelect.value === "laxWendroff") {
    return { color: "#f4c84f", label: "Lax-Wendroff" };
  }
  if (schemeSelect.value === "cip") {
    return { color: "#55e38f", label: "CIP" };
  }
  const selectedOption = schemeSelect.options[schemeSelect.selectedIndex];
  return { color: "#d7dce5", label: selectedOption ? selectedOption.textContent : "scheme" };
}

function tick() {
  if (running) {
    const steps = Math.max(1, Math.min(200, Number.parseInt(stepsPerTickInput.value, 10) || 1));
    for (let i = 0; i < steps; i++) {
      advanceOneStep();
    }
    draw();
  }
  requestAnimationFrame(tick);
}

pauseButton.addEventListener("click", () => {
  running = !running;
  pauseButton.textContent = running ? "Pause" : "Resume";
});

resetButton.addEventListener("click", reset);
schemeSelect.addEventListener("change", reset);

reset();
requestAnimationFrame(tick);
