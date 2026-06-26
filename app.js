const WX = 192;
const WY = 144;
const CELL_COUNT = WX * WY;
const CELL_STRIDE = 19;
const WALL_STRIDE = 4;
const SUBSTEPS_PER_DRAW = 12;
const PRESSURE_LOOPS = 32;
const SPEED = 1.0;
const PRESSURER = 0.0015;

const F = {
  YU: 0,
  YUN: 1,
  YUV: 2,
  YV: 3,
  YVN: 4,
  YVU: 5,
  GXU: 6,
  GYU: 7,
  GXV: 8,
  GYV: 9,
  GXD0: 10,
  GYD0: 11,
  GXD1: 12,
  GYD1: 13,
  YPN: 14,
  DIV: 15,
  DIVEX: 16,
};

const W = {
  KABEP: 0,
  KABEPORI: 1,
  KABEX: 2,
  KABEY: 3,
};

const $ = (id) => document.getElementById(id);
const messageEl = $("message");
const frameEl = $("frame");
const energyEl = $("energy");
const maxSpeedEl = $("maxSpeed");
const pauseButton = $("pauseButton");
const resetButton = $("resetButton");
const stageSelect = $("stageSelect");
const advectionModeSelect = $("advectionModeSelect");
const velocityCanvas = $("velocityCanvas");
const velocityCtx = velocityCanvas.getContext("2d", { alpha: false });
const velocityImage = velocityCtx.createImageData(WX, WY);

let device;
let pipelines;
let bindGroup;
let cellsBuffer;
let wallsBuffer;
let editBuffer;
let readbackBuffer;
let initialCells;
let initialWalls;
let kabePoriCpu;
let running = true;
let busy = false;
let cfdStep = 0;
let paintActive = false;
let paintMakeWall = true;
let lastPaintKey = "";
let advectionMode = 0;
let currentStageId = 1;
let currentStageSpeed = 0;

function cellOff(c, field) {
  return c * CELL_STRIDE + field;
}

function wallOff(c, field) {
  return c * WALL_STRIDE + field;
}

function idx(x, y) {
  return ((x % WX + WX) % WX) + ((y % WY + WY) % WY) * WX;
}

async function loadBmp(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`stage BMP load failed: ${path}`);
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  const view = new DataView(bytes.buffer);
  const width = view.getUint32(18, true);
  const height = view.getUint32(22, true);
  const dataOffset = view.getUint32(10, true);
  if (width !== WX || height !== WY) {
    throw new Error(`unexpected BMP size ${width}x${height}: ${path}`);
  }
  const rowStride = Math.ceil((width * 3) / 4) * 4;
  const data = new Uint32Array(width * height);
  for (let fileY = 0; fileY < height; fileY++) {
    let pos = dataOffset + fileY * rowStride;
    const y = height - fileY - 1;
    for (let x = 0; x < width; x++) {
      const b = bytes[pos++];
      const g = bytes[pos++];
      const r = bytes[pos++];
      data[x + y * width] = (b << 16) + (g << 8) + r;
    }
  }
  return data;
}

function floatParce(value) {
  const parts = value.trim().split(".");
  let ans = Number.parseInt(parts[0], 10);
  if (!Number.isFinite(ans)) {
    ans = 0;
  }
  if (parts.length > 1) {
    let scale = 1.0;
    for (const ch of parts[1]) {
      scale /= 10.0;
      if (ch >= "0" && ch <= "9") {
        ans += scale * (ch.charCodeAt(0) - 48);
      }
    }
  }
  return ans;
}

async function loadStageSpeed(stageId) {
  const response = await fetch(`./data/data${stageId}.txt`, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`stage data load failed: data${stageId}.txt`);
  }
  const lines = (await response.text()).split("\n");
  return floatParce(lines[92] ?? "0");
}

function buildStage(kabexBmp, kabeyBmp, kabepBmp, kabewBmp, stageSpeed) {
  const cells = new Float32Array(CELL_COUNT * CELL_STRIDE);
  const walls = new Uint32Array(CELL_COUNT * WALL_STRIDE);

  for (let c = 0; c < CELL_COUNT; c++) {
    walls[wallOff(c, W.KABEP)] = 255;
    walls[wallOff(c, W.KABEPORI)] = 255;
    walls[wallOff(c, W.KABEX)] = 255;
    walls[wallOff(c, W.KABEY)] = 255;
  }

  function texToKb(bmp, wallField, velocityField) {
    for (let y = 0; y < WY; y++) {
      for (let x = 0; x < WX; x++) {
        const c = x + y * WX;
        const r = bmp[c] & 255;
        if (r > 128) {
          walls[wallOff(c, wallField)] = 255;
        } else {
          walls[wallOff(c, wallField)] = 0;
          cells[cellOff(c, velocityField)] = (1.0 / 64.0) * (r - 64) * SPEED * stageSpeed;
        }
      }
    }
  }

  texToKb(kabexBmp, W.KABEX, F.YUN);
  texToKb(kabeyBmp, W.KABEY, F.YVN);

  for (let x = 0; x < WX; x++) {
    for (let y = 0; y < WY; y++) {
      const c = x + y * WX;
      let r = kabepBmp[c] & 255;
      if (r === 0) {
        r = 1;
      }
      walls[wallOff(c, W.KABEPORI)] = r;
      walls[wallOff(c, W.KABEP)] = r;
      if (r !== 255) {
        cells[cellOff(c, F.YPN)] = PRESSURER * (r - 96);
      }
    }
  }

  for (let y = 0; y < WY; y++) {
    for (let x = 0; x < WX; x++) {
      const c = x + y * WX;
      const r = kabewBmp[c] & 255;
      const b = kabewBmp[c] >>> 16;
      if (r === 0) {
        if (walls[wallOff(c, W.KABEPORI)] === 255) {
          walls[wallOff(c, W.KABEPORI)] = 0;
          walls[wallOff(c, W.KABEP)] = 0;
        }
        const cx1 = idx(x + 1, y);
        const cy1 = idx(x, y + 1);
        walls[wallOff(c, W.KABEX)] = 0;
        cells[cellOff(c, F.YUN)] = 0;
        walls[wallOff(cx1, W.KABEX)] = 0;
        cells[cellOff(cx1, F.YUN)] = 0;
        walls[wallOff(c, W.KABEY)] = 0;
        cells[cellOff(c, F.YVN)] = 0;
        walls[wallOff(cy1, W.KABEY)] = 0;
        cells[cellOff(cy1, F.YVN)] = 0;
      }
      if (b === 0) {
        walls[wallOff(c, W.KABEPORI)] = 1;
        walls[wallOff(c, W.KABEP)] = 1;
      }
    }
  }

  return { cells, walls };
}

async function loadStage(stageId) {
  const [stageSpeed, kabex, kabey, kabep, kabew] = await Promise.all([
    loadStageSpeed(stageId),
    loadBmp(`./stage/${stageId}/kabex.bmp`),
    loadBmp(`./stage/${stageId}/kabey.bmp`),
    loadBmp(`./stage/${stageId}/kabep.bmp`),
    loadBmp(`./stage/${stageId}/kabew.bmp`),
  ]);
  return { ...buildStage(kabex, kabey, kabep, kabew, stageSpeed), stageSpeed };
}

function stageLabel(stageId) {
  if (stageId === 2) {
    return "1-2";
  }
  return "1-1";
}

function updateStageMessage() {
  messageEl.textContent =
    `FL1 stage ${stageLabel(currentStageId)}: speed ${currentStageSpeed}, 12 steps/draw, 32 pressure iterations`;
}

async function loadInitialStage(stageId) {
  const stage = await loadStage(stageId);
  currentStageId = stageId;
  currentStageSpeed = stage.stageSpeed;
  initialCells = stage.cells;
  initialWalls = stage.walls;
}

async function waitForIdle() {
  while (busy) {
    await new Promise((resolve) => setTimeout(resolve, 16));
  }
}

function makeBuffer(label, bytes, usage, data = null) {
  const buffer = device.createBuffer({ label, size: bytes, usage });
  if (data) {
    device.queue.writeBuffer(buffer, 0, data);
  }
  return buffer;
}

function dispatchGrid(pass, pipeline) {
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(1, WY, 1);
}

function dispatchPressure(pass, pipeline) {
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(CELL_COUNT / 2 / 128, 1, 1);
}

function isRkAdvectionMode() {
  return advectionMode >= 12 && advectionMode <= 15;
}

function isCipAdvectionMode() {
  return advectionMode === 0 || advectionMode === 16;
}

function encodeGameFrame(encoder) {
  const pass = encoder.beginComputePass();
  dispatchGrid(pass, pipelines.copy_kabep);
  dispatchGrid(pass, pipelines.kabemapping_x);
  dispatchGrid(pass, pipelines.kabemapping_y);

  for (let step = 0; step < SUBSTEPS_PER_DRAW; step++) {
    dispatchGrid(pass, pipelines.copy_uv_current);
    dispatchGrid(pass, pipelines.veloc);
    if (isCipAdvectionMode()) {
      dispatchGrid(pass, pipelines.snapshot_grad);
      dispatchGrid(pass, pipelines.dcip0);
      dispatchGrid(pass, pipelines.dcip1);
    } else if (isRkAdvectionMode()) {
      dispatchGrid(pass, pipelines.rk_store_base);
      dispatchGrid(pass, pipelines.advect_non_cip);
      dispatchGrid(pass, pipelines.copy_uv_current);
      dispatchGrid(pass, pipelines.veloc);
      dispatchGrid(pass, pipelines.advect_non_cip);
      dispatchGrid(pass, pipelines.rk_stage2_blend);
      dispatchGrid(pass, pipelines.copy_uv_current);
      dispatchGrid(pass, pipelines.veloc);
      dispatchGrid(pass, pipelines.advect_non_cip);
      dispatchGrid(pass, pipelines.rk_stage3_blend);
    } else {
      dispatchGrid(pass, pipelines.advect_non_cip);
    }
    dispatchGrid(pass, pipelines.copy_uv_current);
    dispatchGrid(pass, pipelines.div_kernel);
    for (let i = 0; i < PRESSURE_LOOPS; i++) {
      dispatchPressure(pass, pipelines.pressure0);
      dispatchPressure(pass, pipelines.pressure1);
    }
    dispatchGrid(pass, pipelines.rhs);
    if (isCipAdvectionMode()) {
      dispatchGrid(pass, pipelines.newgrad_v);
      dispatchGrid(pass, pipelines.newgrad_u);
    }
  }
  pass.end();
  cfdStep += SUBSTEPS_PER_DRAW;
}

async function stepAndDraw() {
  if (busy) {
    return;
  }
  busy = true;
  const encoder = device.createCommandEncoder();
  encodeGameFrame(encoder);
  encoder.copyBufferToBuffer(cellsBuffer, 0, readbackBuffer, 0, initialCells.byteLength);
  device.queue.submit([encoder.finish()]);
  await readbackBuffer.mapAsync(GPUMapMode.READ);
  const cells = new Float32Array(readbackBuffer.getMappedRange());
  draw(cells);
  readbackBuffer.unmap();
  frameEl.textContent = String(cfdStep);
  busy = false;
}

function velocityColor(uValue, vValue, isWall) {
  if (isWall) {
    return [34, 38, 44];
  }
  const maxAxisSpeed = 0.34;
  const highSpeedThreshold = 0.18;
  const highSpeedRange = 0.28;
  const gamma = 0.45;
  const u = Math.abs(uValue);
  const v = Math.abs(vValue);
  const speed = Math.sqrt(u * u + v * v);
  const uMapped = Math.pow(Math.max(0, Math.min(1, u / maxAxisSpeed)), gamma);
  const vMapped = Math.pow(Math.max(0, Math.min(1, v / maxAxisSpeed)), gamma);
  const highMapped = Math.pow(Math.max(0, Math.min(1, (speed - highSpeedThreshold) / highSpeedRange)), gamma);
  const r = Math.round(uMapped * 255);
  const b = Math.round(vMapped * 255);
  const g = Math.round(highMapped * 255);
  return [r, g, b];
}

function draw(cells) {
  let energy = 0;
  let maxSpeed = 0;
  for (let y = 0; y < WY; y++) {
    const drawY = y;
    for (let x = 0; x < WX; x++) {
      const c = x + y * WX;
      const p = kabePoriCpu[c];
      const isWall = p <= 64;
      const u = cells[cellOff(c, F.YUN)];
      const v = cells[cellOff(c, F.YVN)];
      const speed2 = u * u + v * v;
      energy += speed2;
      maxSpeed = Math.max(maxSpeed, Math.sqrt(speed2));

      const p4 = (x + drawY * WX) * 4;
      const color = velocityColor(u, v, isWall);
      velocityImage.data[p4 + 0] = color[0];
      velocityImage.data[p4 + 1] = color[1];
      velocityImage.data[p4 + 2] = color[2];
      velocityImage.data[p4 + 3] = 255;
    }
  }
  velocityCtx.putImageData(velocityImage, 0, 0);
  energyEl.textContent = energy.toExponential(3);
  maxSpeedEl.textContent = maxSpeed.toFixed(4);
}

function loop() {
  if (running) {
    stepAndDraw().catch((error) => {
      running = false;
      messageEl.textContent = error.message;
      console.error(error);
    });
  }
  requestAnimationFrame(loop);
}

function resetSimulation() {
  cfdStep = 0;
  kabePoriCpu = new Uint32Array(CELL_COUNT);
  for (let c = 0; c < CELL_COUNT; c++) {
    kabePoriCpu[c] = initialWalls[wallOff(c, W.KABEPORI)];
  }
  device.queue.writeBuffer(cellsBuffer, 0, initialCells);
  device.queue.writeBuffer(wallsBuffer, 0, initialWalls);
  frameEl.textContent = "0";
}

function canvasToCell(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  const localX = event.clientX - rect.left;
  const localY = event.clientY - rect.top;
  if (localX < 0 || localY < 0 || localX >= rect.width || localY >= rect.height) {
    return null;
  }
  const x = Math.max(0, Math.min(WX - 1, Math.floor((localX / rect.width) * WX)));
  const y = Math.max(0, Math.min(WY - 1, Math.floor((localY / rect.height) * WY)));
  return { x, y };
}

function applyWallEdit(x, y, makeWall) {
  const c = idx(x, y);
  const next = makeWall ? 1 : 255;
  if (kabePoriCpu[c] === next) {
    return;
  }
  kabePoriCpu[c] = next;
  const editData = new Uint32Array([x, y, makeWall ? 1 : 0, advectionMode]);
  device.queue.writeBuffer(editBuffer, 0, editData);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipelines.edit_wall);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(1, 1, 1);
  pass.end();
  device.queue.submit([encoder.finish()]);
}

function paintFromPointer(event) {
  const cell = canvasToCell(event, velocityCanvas);
  if (!cell) {
    return;
  }
  const key = `${cell.x},${cell.y},${paintMakeWall ? 1 : 0}`;
  if (key === lastPaintKey) {
    return;
  }
  lastPaintKey = key;
  applyWallEdit(cell.x, cell.y, paintMakeWall);
}

function stopPainting(event) {
  paintActive = false;
  lastPaintKey = "";
  if (event && velocityCanvas.hasPointerCapture?.(event.pointerId)) {
    velocityCanvas.releasePointerCapture(event.pointerId);
  }
}

async function init() {
  if (!("gpu" in navigator)) {
    messageEl.textContent = "この端末/ブラウザではWebGPU不可";
    pauseButton.disabled = true;
    resetButton.disabled = true;
    stageSelect.disabled = true;
    advectionModeSelect.disabled = true;
    return;
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    messageEl.textContent = "この端末/ブラウザではWebGPU不可";
    pauseButton.disabled = true;
    resetButton.disabled = true;
    stageSelect.disabled = true;
    advectionModeSelect.disabled = true;
    return;
  }

  device = await adapter.requestDevice();
  device.lost.then((info) => {
    running = false;
    messageEl.textContent = `WebGPU device lost: ${info.message}`;
  });

  currentStageId = Number.parseInt(stageSelect.value, 10) || 1;
  await loadInitialStage(currentStageId);
  kabePoriCpu = new Uint32Array(CELL_COUNT);
  for (let c = 0; c < CELL_COUNT; c++) {
    kabePoriCpu[c] = initialWalls[wallOff(c, W.KABEPORI)];
  }

  const shaderCode = await (await fetch("./fl1.wgsl", { cache: "no-store" })).text();
  const module = device.createShaderModule({ label: "fl1.wgsl", code: shaderCode });
  const bindGroupLayout = device.createBindGroupLayout({
    label: "sim bind group layout",
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  const makePipeline = (entryPoint) => device.createComputePipeline({
    label: entryPoint,
    layout: pipelineLayout,
    compute: { module, entryPoint },
  });

  pipelines = {
    copy_kabep: makePipeline("copy_kabep"),
    kabemapping_x: makePipeline("kabemapping_x"),
    kabemapping_y: makePipeline("kabemapping_y"),
    copy_uv_current: makePipeline("copy_uv_current"),
    snapshot_grad: makePipeline("snapshot_grad"),
    veloc: makePipeline("veloc"),
    dcip0: makePipeline("dcip0"),
    dcip1: makePipeline("dcip1"),
    advect_non_cip: makePipeline("advect_non_cip"),
    div_kernel: makePipeline("div_kernel"),
    pressure0: makePipeline("pressure0"),
    pressure1: makePipeline("pressure1"),
    rhs: makePipeline("rhs"),
    newgrad_v: makePipeline("newgrad_v"),
    newgrad_u: makePipeline("newgrad_u"),
    rk_store_base: makePipeline("rk_store_base"),
    rk_stage2_blend: makePipeline("rk_stage2_blend"),
    rk_stage3_blend: makePipeline("rk_stage3_blend"),
    edit_wall: makePipeline("edit_wall"),
  };

  cellsBuffer = makeBuffer(
    "cells",
    initialCells.byteLength,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    initialCells,
  );
  wallsBuffer = makeBuffer(
    "walls",
    initialWalls.byteLength,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    initialWalls,
  );
  editBuffer = makeBuffer(
    "edit",
    16,
    GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    new Uint32Array([0, 0, 0, advectionMode]),
  );
  readbackBuffer = makeBuffer(
    "readback",
    initialCells.byteLength,
    GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  );
  bindGroup = device.createBindGroup({
    label: "sim bind group",
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: cellsBuffer } },
      { binding: 1, resource: { buffer: wallsBuffer } },
      { binding: 2, resource: { buffer: editBuffer } },
    ],
  });

  pauseButton.addEventListener("click", () => {
    running = !running;
    pauseButton.textContent = running ? "Pause" : "Resume";
  });
  resetButton.addEventListener("click", resetSimulation);
  stageSelect.addEventListener("change", async () => {
    const nextStageId = Number.parseInt(stageSelect.value, 10) || 1;
    const wasRunning = running;
    running = false;
    stageSelect.disabled = true;
    try {
      await waitForIdle();
      await loadInitialStage(nextStageId);
      resetSimulation();
      updateStageMessage();
      await stepAndDraw();
    } catch (error) {
      messageEl.textContent = error.message;
      console.error(error);
    } finally {
      stageSelect.disabled = false;
      running = wasRunning;
      pauseButton.textContent = running ? "Pause" : "Resume";
    }
  });
  advectionModeSelect.addEventListener("change", () => {
    advectionMode = Number.parseInt(advectionModeSelect.value, 10) || 0;
    device.queue.writeBuffer(editBuffer, 12, new Uint32Array([advectionMode]));
  });
  velocityCanvas.addEventListener("contextmenu", (event) => {
    event.preventDefault();
  });
  velocityCanvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 && event.button !== 2) {
      return;
    }
    event.preventDefault();
    paintActive = true;
    paintMakeWall = event.button === 0;
    lastPaintKey = "";
    velocityCanvas.setPointerCapture?.(event.pointerId);
    paintFromPointer(event);
  });
  velocityCanvas.addEventListener("pointermove", (event) => {
    if (!paintActive) {
      return;
    }
    const expectedButtonMask = paintMakeWall ? 1 : 2;
    if ((event.buttons & expectedButtonMask) === 0) {
      stopPainting(event);
      return;
    }
    event.preventDefault();
    paintFromPointer(event);
  });
  velocityCanvas.addEventListener("pointerup", stopPainting);
  velocityCanvas.addEventListener("pointercancel", stopPainting);
  velocityCanvas.addEventListener("lostpointercapture", stopPainting);

  updateStageMessage();
  resetSimulation();
  await stepAndDraw();
  requestAnimationFrame(loop);
}

init().catch((error) => {
  running = false;
  messageEl.textContent = error.message;
  console.error(error);
});
