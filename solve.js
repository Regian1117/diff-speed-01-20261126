import fs from 'node:fs';
import { getWasmEngine, solveInMemory, SCRATCH_BYTES } from './wasm-core.js';

const NEG = -1073741824;
const CONTEXT = 3;

function tokenizeStr(text) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const hasTail = parts[last] !== '';
  const n = last + (hasTail ? 1 : 0);
  const out = new Array(n);
  for (let i = 0; i < last; i++) out[i] = parts[i] + '\n';
  if (hasTail) out[last] = parts[last];
  return out;
}

function countLines(text) {
  if (text.length === 0) return 0;
  let count = 0;
  let pos = -1;
  while ((pos = text.indexOf('\n', pos + 1)) !== -1) count++;
  if (text.charCodeAt(text.length - 1) !== 10) count++;
  return count;
}

/**
 * Exact Snake-Dominance-Pruned Forward Myers on stripped sequences Ap[0..nap-1], Bp[0..nbp-1].
 * Preserves makefun-diff's deletion-over-insertion tie-break.
 */
function snakeDomMyers(Ap, nap, Bp, nbp, cntA, cntB) {
  Ap[nap] = -1;
  Bp[nbp] = -2;

  const uPrefA = new Int32Array(nap + 1);
  for (let i = 0, c = 0; i < nap; i++) {
    const id = Ap[i];
    if (cntA[id] === 1 && cntB[id] === 1) c++;
    uPrefA[i + 1] = c;
  }
  const uPrefB = new Int32Array(nbp + 1);
  for (let j = 0, c = 0; j < nbp; j++) {
    const id = Bp[j];
    if (cntA[id] === 1 && cntB[id] === 1) c++;
    uPrefB[j + 1] = c;
  }

  const maxD = nap + nbp;
  const off = maxD + 2;
  const V = new Int32Array(2 * maxD + 5);
  V.fill(NEG);

  let x0 = 0;
  while (Ap[x0] === Bp[x0]) x0++;
  V[off] = x0;

  let trCap = 4096;
  let trData = new Int32Array(trCap);
  const trOff = new Int32Array(maxD + 2);
  const trK0 = new Int32Array(maxD + 2);
  trOff[0] = 0;
  trK0[0] = 0;
  trData[0] = x0;
  let tPtr = 1;

  const delta = nap - nbp;
  let foundD = (x0 >= nap && x0 >= nbp) ? 0 : -1;
  let activeLo = 0;
  let activeHi = 0;

  for (let d = 1; d <= maxD && foundD < 0; d++) {
    const kMin = activeLo - 1;
    const kMax = activeHi + 1;
    V[off + kMin - 1] = NEG;
    V[off + kMax + 1] = NEG;

    let bestU = 0;
    let bestK = 0;
    let bestX0 = 0;
    let bestX1 = 0;
    let newLo = 1073741824;
    let newHi = -1073741824;

    for (let k = kMin; k <= kMax; k += 2) {
      const idx = off + k;
      const r = V[idx - 1];
      const av = V[idx + 1];
      const byD = (r >= 0 && r < nap) ? r + 1 : NEG;
      const byI = (av >= 0 && av - k <= nbp) ? av : NEG;
      let nx = byD >= byI ? byD : byI;
      if (nx < 0) {
        V[idx] = NEG;
        continue;
      }
      const sx = nx;
      let ny = nx - k;
      while (Ap[nx] === Bp[ny]) {
        nx++;
        ny++;
      }
      V[idx] = nx;
      if (k < newLo) newLo = k;
      newHi = k;

      const u = uPrefA[nx] - uPrefA[sx];
      if (u > bestU || (u === bestU && u > 0 && nx > bestX1)) {
        bestU = u;
        bestK = k;
        bestX0 = sx;
        bestX1 = nx;
      }
      if (k === delta && nx >= nap) {
        foundD = d;
        trOff[d] = tPtr;
        break;
      }
    }

    if (foundD >= 0) break;

    if (bestU > 0) {
      const y0 = bestX0 - bestK;
      const y1 = bestX1 - bestK;
      const uA1 = uPrefA[bestX1];
      const uB1 = uPrefB[y1];
      for (let k = newLo; k <= newHi; k += 2) {
        if (k === bestK) continue;
        const nx = V[off + k];
        if (nx < 0 || nx > bestX1) continue;
        const ny = nx - k;
        if (ny > y1) continue;
        const ua = uA1 - uPrefA[nx > bestX0 ? nx : bestX0];
        const ub = uB1 - uPrefB[ny > y0 ? ny : y0];
        if ((ub << 1) > (k - bestK) && (ua << 1) > (bestK - k)) {
          V[off + k] = NEG;
        }
      }
    }

    let liveLo = newHi + 1;
    let liveHi = newLo - 1;
    for (let k = newLo; k <= newHi; k += 2) {
      if (V[off + k] >= 0) {
        if (k < liveLo) liveLo = k;
        liveHi = k;
      }
    }

    const len = ((liveHi - liveLo) >> 1) + 1;
    if (tPtr + len > trCap) {
      while (tPtr + len > trCap) trCap <<= 1;
      const grown = new Int32Array(trCap);
      grown.set(trData);
      trData = grown;
    }
    trOff[d] = tPtr;
    trK0[d] = liveLo;
    for (let k = liveLo; k <= liveHi; k += 2) trData[tPtr++] = V[off + k];
    activeLo = liveLo;
    activeHi = liveHi;
  }

  const snakes = [];
  let curK = delta;
  let curX = nap;
  for (let d = foundD; d >= 1; d--) {
    const pOff = trOff[d - 1];
    const pK0 = trK0[d - 1];
    const pLen = trOff[d] - pOff;
    const idxR = (curK - 1 - pK0) >> 1;
    const idxA = (curK + 1 - pK0) >> 1;
    const r = (idxR >= 0 && idxR < pLen) ? trData[pOff + idxR] : NEG;
    const av = (idxA >= 0 && idxA < pLen) ? trData[pOff + idxA] : NEG;
    const byD = (r >= 0 && r < nap) ? r + 1 : NEG;
    const byI = (av >= 0 && av - curK <= nbp) ? av : NEG;
    const isDel = byD >= byI;
    const startX = isDel ? byD : byI;
    const snakeLen = curX - startX;
    if (snakeLen > 0) snakes.push(startX, startX - curK, snakeLen);
    if (isDel) { curX = r; curK--; }
    else { curX = av; curK++; }
  }
  if (curX > 0) snakes.push(0, 0, curX);
  return snakes;
}

/** makefun-diff 1.0.0 exact drop-in for one case { old, new }. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  if (input.old === input.new) {
    const n = countLines(input.old);
    return `makefun-diff/1 old=${n} new=${n} hunks=0 deleted=0 inserted=0\n`;
  }

  const aStr = tokenizeStr(input.old);
  const bStr = tokenizeStr(input.new);
  const n = aStr.length;
  const m = bStr.length;

  let pre = 0;
  while (pre < n && pre < m && aStr[pre] === bStr[pre]) pre++;
  let suf = 0;
  while (suf < n - pre && suf < m - pre && aStr[n - 1 - suf] === bStr[m - 1 - suf]) suf++;

  const na = n - pre - suf;
  const nb = m - pre - suf;
  const changes = [];
  let deleted = 0;
  let inserted = 0;

  if (na === 0 && nb > 0) {
    changes.push({ o: pre, p: pre, dels: 0, ins: nb });
    inserted = nb;
  } else if (nb === 0 && na > 0) {
    changes.push({ o: pre, p: pre, dels: na, ins: 0 });
    deleted = na;
  } else if (na > 0 && nb > 0) {
    const map = new Map();
    let nxt = 1;
    const aId = new Int32Array(na);
    const bId = new Int32Array(nb);
    for (let i = 0; i < na; i++) {
      const s = aStr[pre + i];
      let id = map.get(s);
      if (id === undefined) { id = nxt++; map.set(s, id); }
      aId[i] = id;
    }
    for (let j = 0; j < nb; j++) {
      const s = bStr[pre + j];
      let id = map.get(s);
      if (id === undefined) { id = nxt++; map.set(s, id); }
      bId[j] = id;
    }

    const cntA = new Int32Array(nxt);
    const cntB = new Int32Array(nxt);
    for (let i = 0; i < na; i++) cntA[aId[i]]++;
    for (let j = 0; j < nb; j++) cntB[bId[j]]++;

    const Ap = new Int32Array(na + 2);
    const Bp = new Int32Array(nb + 2);
    const mapA = new Int32Array(na);
    const mapB = new Int32Array(nb);
    let nap = 0;
    let nbp = 0;
    for (let i = 0; i < na; i++) {
      const id = aId[i];
      if (cntB[id] > 0) { mapA[nap] = i; Ap[nap++] = id; }
    }
    for (let j = 0; j < nb; j++) {
      const id = bId[j];
      if (cntA[id] > 0) { mapB[nbp] = j; Bp[nbp++] = id; }
    }

    if (nap === 0 || nbp === 0) {
      changes.push({ o: pre, p: pre, dels: na, ins: nb });
      deleted = na;
      inserted = nb;
    } else {
      const snakes = snakeDomMyers(Ap, nap, Bp, nbp, cntA, cntB);
      let curO = 0;
      let curP = 0;
      for (let si = snakes.length - 3; si >= 0; si -= 3) {
        const sx = snakes[si];
        const sy = snakes[si + 1];
        const sl = snakes[si + 2];
        for (let t = 0; t < sl; t++) {
          const ox = mapA[sx + t];
          const oy = mapB[sy + t];
          if (ox > curO || oy > curP) {
            const dels = ox - curO;
            const ins = oy - curP;
            changes.push({ o: pre + curO, p: pre + curP, dels, ins });
            deleted += dels;
            inserted += ins;
          }
          curO = ox + 1;
          curP = oy + 1;
        }
      }
      if (na > curO || nb > curP) {
        const dels = na - curO;
        const ins = nb - curP;
        changes.push({ o: pre + curO, p: pre + curP, dels, ins });
        deleted += dels;
        inserted += ins;
      }
    }
  }

  let nHunks = 0;
  for (let i = 0; i < changes.length; i++) {
    if (i === 0 || changes[i].o - (changes[i - 1].o + changes[i - 1].dels) > 2 * CONTEXT) nHunks++;
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${nHunks} deleted=${deleted} inserted=${inserted}\n`];
  const written = (op, line) => (line.endsWith('\n') ? `${op}${line}` : `${op}${line}\n%\n`);
  let hs = 0;
  while (hs < changes.length) {
    let he = hs;
    while (he + 1 < changes.length && changes[he + 1].o - (changes[he].o + changes[he].dels) <= 2 * CONTEXT) he++;
    const oldStart = Math.max(0, changes[hs].o - CONTEXT);
    const newStart = changes[hs].p - (changes[hs].o - oldStart);
    const after = Math.min(CONTEXT, n - (changes[he].o + changes[he].dels));
    const oldEnd = changes[he].o + changes[he].dels + after;
    const newEnd = changes[he].p + changes[he].ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = hs; ci <= he; ci++) {
      const c = changes[ci];
      for (; at < c.o; at++) out.push(written('=', aStr[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', aStr[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', bStr[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aStr[at]));
    hs = he + 1;
  }
  return out.join('');
}

function layoutForInput(inLen) {
  const scratchBase = (inLen + 64) & ~63;
  const outBase = (scratchBase + SCRATCH_BYTES + 64) & ~63;
  const outCap = Math.max(4 * 1024 * 1024, inLen * 2 + 1024 * 1024);
  return { scratchBase, outBase, outEnd: outBase + outCap, totalBytes: outBase + outCap };
}

function solveFallbackJson(buf) {
  const cases = JSON.parse(buf.toString('utf8'));
  const answers = new Array(cases.length);
  for (let i = 0; i < cases.length; i++) answers[i] = run(cases[i].input);
  return JSON.stringify(answers);
}

/** Fast batch solver over raw /input/cases.json Buffer; falls back cleanly to pure JS on edge shapes. */
export function solveCasesBuffer(buf) {
  const inLen = buf.length;
  const { scratchBase, outBase, outEnd, totalBytes } = layoutForInput(inLen);
  const eng = getWasmEngine(totalBytes);
  eng.u8.set(buf, 0);
  const res = solveInMemory(eng, inLen, scratchBase, outBase, outEnd);
  if (res === null) return Buffer.from(solveFallbackJson(buf), 'utf8');
  return Buffer.from(eng.u8.subarray(res.outOff, res.outOff + res.outLen));
}

/** Zero-copy file-to-file batch solver reading /input/cases.json directly into WASM memory. */
export function solveCasesFile(inPath, outPath) {
  const fd = fs.openSync(inPath, 'r');
  const inLen = fs.fstatSync(fd).size;
  const { scratchBase, outBase, outEnd, totalBytes } = layoutForInput(inLen);
  const eng = getWasmEngine(totalBytes);
  let off = 0;
  while (off < inLen) {
    const nRead = fs.readSync(fd, eng.u8, off, inLen - off, off);
    if (nRead === 0) break;
    off += nRead;
  }
  fs.closeSync(fd);

  const res = solveInMemory(eng, inLen, scratchBase, outBase, outEnd);
  if (res !== null) {
    fs.writeFileSync(outPath, eng.u8.subarray(res.outOff, res.outOff + res.outLen));
    return true;
  }
  const buf = Buffer.from(eng.u8.subarray(0, inLen));
  fs.writeFileSync(outPath, solveFallbackJson(buf));
  return false;
}
