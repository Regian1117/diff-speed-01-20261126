const NEG = -1073741824;
const CONTEXT = 3;
const STRIDE = 64;

const B_BS = 92;    // \
const B_N = 110;    // n
const B_U = 117;    // u
const B_SL = 47;    // /
const B_QT = 34;    // "
const B_EQ = 61;    // =
const B_MIN = 45;   // -
const B_PLS = 43;   // +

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

class MyersPool {
  constructor() {
    this.smallV = new Int32Array(4096);
    this.V = new Int32Array(16384);
    this.locV = new Int32Array(16384);
    this.locTraceOff = new Int32Array(STRIDE + 4);
    this.locTraceK0 = new Int32Array(STRIDE + 4);
    this.locTrace = new Int32Array((STRIDE + 4) * (2 * STRIDE + 8));

    this.ckptMetaCap = 256;
    this.ckptD = new Int32Array(this.ckptMetaCap);
    this.ckptK0 = new Int32Array(this.ckptMetaCap);
    this.ckptOff = new Int32Array(this.ckptMetaCap);
    this.ckptLen = new Int32Array(this.ckptMetaCap);
    this.ckptBuf = new Int32Array(65536);
    this.snakes = new Int32Array(16384);

    this.maxIdCap = 65536;
    this.cntA = new Int32Array(this.maxIdCap);
    this.cntB = new Int32Array(this.maxIdCap);
    this.posB = new Int32Array(this.maxIdCap);

    this.seqCap = 65536;
    this.Ap = new Int32Array(this.seqCap);
    this.Bp = new Int32Array(this.seqCap);
    this.mapA = new Int32Array(this.seqCap);
    this.mapB = new Int32Array(this.seqCap);
    this.uX = new Int32Array(this.seqCap);
    this.uY = new Int32Array(this.seqCap);
    this.tails = new Int32Array(this.seqCap);
    this.tailIdx = new Int32Array(this.seqCap);
    this.prevL = new Int32Array(this.seqCap);
    this.ancX = new Int32Array(this.seqCap);
    this.ancY = new Int32Array(this.seqCap);

    this.chCap = 8192;
    this.chO = new Int32Array(this.chCap);
    this.chP = new Int32Array(this.chCap);
    this.chDels = new Int32Array(this.chCap);
    this.chIns = new Int32Array(this.chCap);
  }

  ensureIdCap(maxId) {
    if (maxId <= this.maxIdCap) return;
    let nc = this.maxIdCap;
    while (nc < maxId) nc <<= 1;
    this.cntA = new Int32Array(nc);
    this.cntB = new Int32Array(nc);
    this.posB = new Int32Array(nc);
    this.maxIdCap = nc;
  }

  ensureSeqCap(n) {
    if (n <= this.seqCap) return;
    let nc = this.seqCap;
    while (nc < n) nc <<= 1;
    this.Ap = new Int32Array(nc);
    this.Bp = new Int32Array(nc);
    this.mapA = new Int32Array(nc);
    this.mapB = new Int32Array(nc);
    this.uX = new Int32Array(nc);
    this.uY = new Int32Array(nc);
    this.tails = new Int32Array(nc);
    this.tailIdx = new Int32Array(nc);
    this.prevL = new Int32Array(nc);
    this.ancX = new Int32Array(nc);
    this.ancY = new Int32Array(nc);
    this.seqCap = nc;
  }

  ensureV(needed) {
    if (needed <= this.V.length) return;
    let nc = this.V.length;
    while (nc < needed) nc <<= 1;
    this.V = new Int32Array(nc);
    this.locV = new Int32Array(nc);
  }

  ensureCkptMeta(cnt) {
    if (cnt <= this.ckptMetaCap) return;
    const nc = this.ckptMetaCap << 1;
    const g = (a) => { const b = new Int32Array(nc); b.set(a); return b; };
    this.ckptD = g(this.ckptD);
    this.ckptK0 = g(this.ckptK0);
    this.ckptOff = g(this.ckptOff);
    this.ckptLen = g(this.ckptLen);
    this.ckptMetaCap = nc;
  }

  ensureCkptBuf(needed) {
    if (needed <= this.ckptBuf.length) return;
    let nc = this.ckptBuf.length;
    while (nc < needed) nc <<= 1;
    const b = new Int32Array(nc);
    b.set(this.ckptBuf);
    this.ckptBuf = b;
  }

  ensureSnakes(needed) {
    if (needed <= this.snakes.length) return;
    let nc = this.snakes.length;
    while (nc < needed) nc <<= 1;
    const b = new Int32Array(nc);
    b.set(this.snakes);
    this.snakes = b;
  }

  ensureChCap(needed) {
    if (needed <= this.chCap) return;
    let nc = this.chCap;
    while (nc < needed) nc <<= 1;
    const g = (a) => { const b = new Int32Array(nc); b.set(a); return b; };
    this.chO = g(this.chO);
    this.chP = g(this.chP);
    this.chDels = g(this.chDels);
    this.chIns = g(this.chIns);
    this.chCap = nc;
  }
}

function calcSmallD(Ap, Bp, a0, a1, b0, b1, mpool) {
  while (a0 < a1 && b0 < b1 && Ap[a0] === Bp[b0]) { a0++; b0++; }
  while (a0 < a1 && b0 < b1 && Ap[a1 - 1] === Bp[b1 - 1]) { a1--; b1--; }
  const la = a1 - a0;
  const lb = b1 - b0;
  if (la === 0) return lb;
  if (lb === 0) return la;
  const mD = la + lb;
  if (2 * mD + 3 > mpool.smallV.length) mpool.smallV = new Int32Array(2 * mD + 32);
  const smallV = mpool.smallV;
  const off = mD + 1;
  smallV[off - 1] = NEG;
  smallV[off] = 0;
  smallV[off + 1] = NEG;
  for (let d = 1; d <= mD; d++) {
    smallV[off - d - 1] = NEG;
    smallV[off + d + 1] = NEG;
    for (let k = -d; k <= d; k += 2) {
      const r = smallV[off + k - 1];
      const av = smallV[off + k + 1];
      const byD = r < la ? r + 1 : NEG;
      const byI = av - k <= lb ? av : NEG;
      let nx = byD >= byI ? byD : byI;
      if (nx < 0) { smallV[off + k] = NEG; continue; }
      let ny = nx - k;
      while (nx < la && ny < lb && Ap[a0 + nx] === Bp[b0 + ny]) { nx++; ny++; }
      if (nx >= la && ny >= lb) return d;
      smallV[off + k] = nx;
    }
  }
  return mD;
}

/**
 * Exact Myers search on stripped integer sequences Ap[0..nap-1], Bp[0..nbp-1].
 * Stores reverse snakes in mpool.snakes[0..snakeCount-1] and returns snakeCount.
 */
function strippedMyersSnakes(Ap, nap, Bp, nbp, cntA, cntB, maxId, mpool) {
  Ap[nap] = -1;
  Bp[nbp] = -2;

  const posB = mpool.posB;
  posB.fill(-1, 0, maxId);
  for (let j = 0; j < nbp; j++) {
    const id = Bp[j];
    if (cntA[id] === 1 && cntB[id] === 1) posB[id] = j;
  }

  const uX = mpool.uX;
  const uY = mpool.uY;
  const tails = mpool.tails;
  const tailIdx = mpool.tailIdx;
  const prevL = mpool.prevL;
  let uCnt = 0;
  let tLen = 0;

  for (let i = 0; i < nap; i++) {
    const j = posB[Ap[i]];
    if (j >= 0) {
      uX[uCnt] = i;
      uY[uCnt] = j;
      let lo = 0;
      let hi = tLen;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (tails[mid] < j) lo = mid + 1;
        else hi = mid;
      }
      tails[lo] = j;
      tailIdx[lo] = uCnt;
      prevL[uCnt] = lo > 0 ? tailIdx[lo - 1] : -1;
      if (lo === tLen) tLen++;
      uCnt++;
    }
  }

  const ancX = mpool.ancX;
  const ancY = mpool.ancY;
  for (let idx = tLen > 0 ? tailIdx[tLen - 1] : -1, p = tLen - 1; idx >= 0; idx = prevL[idx], p--) {
    ancX[p] = uX[idx];
    ancY[p] = uY[idx];
  }

  let dUpper = 0;
  let pa = 0;
  let pb = 0;
  for (let t = 0; t < tLen; t++) {
    const ax = ancX[t];
    const ay = ancY[t];
    if (ax === pa) dUpper += ay - pb;
    else if (ay === pb) dUpper += ax - pa;
    else dUpper += calcSmallD(Ap, Bp, pa, ax, pb, ay, mpool);
    pa = ax + 1;
    pb = ay + 1;
  }
  if (nap === pa) dUpper += nbp - pb;
  else if (nbp === pb) dUpper += nap - pa;
  else dUpper += calcSmallD(Ap, Bp, pa, nap, pb, nbp, mpool);

  const delta = nap - nbp;
  const maxD = dUpper;
  const off = maxD + 1;
  mpool.ensureV(2 * maxD + 3);
  const V = mpool.V;
  V.fill(NEG, 0, 2 * maxD + 3);

  let x0 = 0;
  while (Ap[x0] === Bp[x0]) x0++;
  V[off] = x0;

  let nCkpt = 1;
  let ckPtr = 1;
  mpool.ckptD[0] = 0;
  mpool.ckptK0[0] = 0;
  mpool.ckptOff[0] = 0;
  mpool.ckptLen[0] = 1;
  mpool.ckptBuf[0] = x0;

  let foundD = (x0 >= nap && x0 >= nbp) ? 0 : -1;

  for (let d = 1; d <= maxD && foundD < 0; d++) {
    const rem = maxD - d;
    let kMin = delta - rem;
    if (-d > kMin) kMin = -d;
    let kMax = delta + rem;
    if (d < kMax) kMax = d;
    if (((kMin + d) & 1) !== 0) kMin++;

    for (let k = kMin; k <= kMax; k += 2) {
      const idx = off + k;
      const r = V[idx - 1];
      const av = V[idx + 1];
      const byD = r < nap ? r + 1 : NEG;
      const byI = av - k <= nbp ? av : NEG;
      let nx = byD >= byI ? byD : byI;
      if (nx < 0) { V[idx] = NEG; continue; }
      let ny = nx - k;
      while (Ap[nx] === Bp[ny]) { nx++; ny++; }
      V[idx] = nx;
    }
    V[off + kMin - 1] = NEG;
    V[off + kMax + 1] = NEG;

    if (delta >= kMin && delta <= kMax && V[off + delta] >= nap) {
      foundD = d;
      break;
    }
    if ((d & (STRIDE - 1)) === 0) {
      if (nCkpt >= mpool.ckptMetaCap) mpool.ensureCkptMeta(nCkpt + 1);
      const len = ((kMax - kMin) >> 1) + 1;
      if (ckPtr + len > mpool.ckptBuf.length) mpool.ensureCkptBuf(ckPtr + len);
      mpool.ckptD[nCkpt] = d;
      mpool.ckptK0[nCkpt] = kMin;
      mpool.ckptOff[nCkpt] = ckPtr;
      mpool.ckptLen[nCkpt] = len;
      nCkpt++;
      const cbuf = mpool.ckptBuf;
      for (let k = kMin; k <= kMax; k += 2) cbuf[ckPtr++] = V[off + k];
    }
  }

  if (foundD < 0) {
    throw new Error('strippedMyersSnakes: upper bound failed to reach target');
  }

  let sPtr = 0;
  let curK = delta;
  let curX = nap;
  const locV = mpool.locV;
  const locTraceOff = mpool.locTraceOff;
  const locTraceK0 = mpool.locTraceK0;
  const locTrace = mpool.locTrace;
  const ckptD = mpool.ckptD;
  const ckptK0 = mpool.ckptK0;
  const ckptOff = mpool.ckptOff;
  const ckptLen = mpool.ckptLen;
  const ckptBuf = mpool.ckptBuf;

  for (let ci = nCkpt - 1; ci >= 0; ci--) {
    const d0 = ckptD[ci];
    const d1 = ci === nCkpt - 1 ? foundD : ckptD[ci + 1];
    if (d1 === 0) break;
    const k0 = ckptK0[ci];
    const cOff = ckptOff[ci];
    const cLen = ckptLen[ci];
    const steps = d1 - d0;

    const baseMin = curK - steps;
    const baseMax = curK + steps;
    let loadMin = k0;
    if (baseMin > loadMin) loadMin = baseMin;
    if (((loadMin - k0) & 1) !== 0) loadMin++;
    let loadMax = k0 + 2 * (cLen - 1);
    if (baseMax < loadMax) loadMax = baseMax;
    if (((loadMax - k0) & 1) !== 0) loadMax--;

    const fillLo = Math.max(0, off + loadMin - steps - 2);
    const fillHi = Math.min(locV.length, off + loadMax + steps + 3);
    locV.fill(NEG, fillLo, fillHi);

    let lPtr = 0;
    locTraceOff[0] = 0;
    locTraceK0[0] = loadMin;
    for (let k = loadMin; k <= loadMax; k += 2) {
      const val = ckptBuf[cOff + ((k - k0) >> 1)];
      locV[off + k] = val;
      locTrace[lPtr++] = val;
    }

    for (let s = 1; s <= steps; s++) {
      const d = d0 + s;
      const rem = d1 - d;
      let sMin = curK - rem;
      if (loadMin - s > sMin) sMin = loadMin - s;
      if (-d > sMin) sMin = -d;
      let sMax = curK + rem;
      if (loadMax + s < sMax) sMax = loadMax + s;
      if (d < sMax) sMax = d;
      if (((sMin + d) & 1) !== 0) sMin++;

      locTraceOff[s] = lPtr;
      locTraceK0[s] = sMin;
      for (let k = sMin; k <= sMax; k += 2) {
        const idx = off + k;
        const r = locV[idx - 1];
        const av = locV[idx + 1];
        const byD = r < nap ? r + 1 : NEG;
        const byI = av - k <= nbp ? av : NEG;
        let nx = byD >= byI ? byD : byI;
        if (nx < 0) { locV[idx] = NEG; locTrace[lPtr++] = NEG; continue; }
        let ny = nx - k;
        while (Ap[nx] === Bp[ny]) { nx++; ny++; }
        locV[idx] = nx;
        locTrace[lPtr++] = nx;
      }
      locV[off + sMin - 1] = NEG;
      locV[off + sMax + 1] = NEG;
    }
    locTraceOff[steps + 1] = lPtr;

    for (let s = steps; s >= 1; s--) {
      const pOff = locTraceOff[s - 1];
      const pK0 = locTraceK0[s - 1];
      const pLen = locTraceOff[s] - pOff;
      const idxR = (curK - 1 - pK0) >> 1;
      const idxA = (curK + 1 - pK0) >> 1;
      const r = (idxR >= 0 && idxR < pLen) ? locTrace[pOff + idxR] : NEG;
      const av = (idxA >= 0 && idxA < pLen) ? locTrace[pOff + idxA] : NEG;
      const byD = (r !== NEG && r < nap) ? r + 1 : NEG;
      const byI = (av !== NEG && av - curK <= nbp) ? av : NEG;
      const isDel = byD >= byI;
      const startX = isDel ? byD : byI;
      const snakeLen = curX - startX;
      if (snakeLen > 0) {
        if (sPtr + 3 > mpool.snakes.length) mpool.ensureSnakes(sPtr + 3);
        const sn = mpool.snakes;
        sn[sPtr] = startX;
        sn[sPtr + 1] = startX - curK;
        sn[sPtr + 2] = snakeLen;
        sPtr += 3;
      }
      if (isDel) { curX = r; curK = curK - 1; }
      else { curX = av; curK = curK + 1; }
    }
  }
  if (curX > 0) {
    if (sPtr + 3 > mpool.snakes.length) mpool.ensureSnakes(sPtr + 3);
    const sn = mpool.snakes;
    sn[sPtr] = 0;
    sn[sPtr + 1] = 0;
    sn[sPtr + 2] = curX;
    sPtr += 3;
  }
  return sPtr;
}

function buildChangesFlat(aId, bId, n, m, mpool) {
  let pre = 0;
  while (pre < n && pre < m && aId[pre] === bId[pre]) pre++;
  let suf = 0;
  while (suf < n - pre && suf < m - pre && aId[n - 1 - suf] === bId[m - 1 - suf]) suf++;

  const na = n - pre - suf;
  const nb = m - pre - suf;
  let nCh = 0;
  let deleted = 0;
  let inserted = 0;

  if (na === 0 && nb === 0) return { nCh, deleted, inserted };
  if (na === 0) {
    mpool.chO[0] = pre; mpool.chP[0] = pre; mpool.chDels[0] = 0; mpool.chIns[0] = nb;
    return { nCh: 1, deleted: 0, inserted: nb };
  }
  if (nb === 0) {
    mpool.chO[0] = pre; mpool.chP[0] = pre; mpool.chDels[0] = na; mpool.chIns[0] = 0;
    return { nCh: 1, deleted: na, inserted: 0 };
  }

  let maxId = 0;
  for (let i = 0; i < na; i++) { const id = aId[pre + i]; if (id > maxId) maxId = id; }
  for (let j = 0; j < nb; j++) { const id = bId[pre + j]; if (id > maxId) maxId = id; }
  maxId += 1;

  mpool.ensureIdCap(maxId);
  mpool.ensureSeqCap(Math.max(na, nb) + 2);

  const cntA = mpool.cntA;
  const cntB = mpool.cntB;
  cntA.fill(0, 0, maxId);
  cntB.fill(0, 0, maxId);
  for (let i = 0; i < na; i++) cntA[aId[pre + i]]++;
  for (let j = 0; j < nb; j++) cntB[bId[pre + j]]++;

  const Ap = mpool.Ap;
  const Bp = mpool.Bp;
  const mapA = mpool.mapA;
  const mapB = mpool.mapB;
  let nap = 0;
  let nbp = 0;
  for (let i = 0; i < na; i++) {
    const id = aId[pre + i];
    if (cntB[id] > 0) { mapA[nap] = i; Ap[nap++] = id; }
  }
  for (let j = 0; j < nb; j++) {
    const id = bId[pre + j];
    if (cntA[id] > 0) { mapB[nbp] = j; Bp[nbp++] = id; }
  }

  if (nap === 0 || nbp === 0) {
    mpool.chO[0] = pre; mpool.chP[0] = pre; mpool.chDels[0] = na; mpool.chIns[0] = nb;
    return { nCh: 1, deleted: na, inserted: nb };
  }

  const sPtr = strippedMyersSnakes(Ap, nap, Bp, nbp, cntA, cntB, maxId, mpool);
  const sn = mpool.snakes;
  let curO = 0;
  let curP = 0;
  let chO = mpool.chO;
  let chP = mpool.chP;
  let chDels = mpool.chDels;
  let chIns = mpool.chIns;
  let chCap = mpool.chCap;

  for (let si = sPtr - 3; si >= 0; si -= 3) {
    const sx = sn[si];
    const sy = sn[si + 1];
    const sl = sn[si + 2];
    for (let t = 0; t < sl; t++) {
      const ox = mapA[sx + t];
      const oy = mapB[sy + t];
      if (ox > curO || oy > curP) {
        const dels = ox - curO;
        const ins = oy - curP;
        if (nCh >= chCap) {
          mpool.ensureChCap(nCh + 1);
          chO = mpool.chO; chP = mpool.chP; chDels = mpool.chDels; chIns = mpool.chIns; chCap = mpool.chCap;
        }
        chO[nCh] = pre + curO;
        chP[nCh] = pre + curP;
        chDels[nCh] = dels;
        chIns[nCh] = ins;
        nCh++;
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
    if (nCh >= chCap) {
      mpool.ensureChCap(nCh + 1);
      chO = mpool.chO; chP = mpool.chP; chDels = mpool.chDels; chIns = mpool.chIns;
    }
    chO[nCh] = pre + curO;
    chP[nCh] = pre + curP;
    chDels[nCh] = dels;
    chIns[nCh] = ins;
    nCh++;
    deleted += dels;
    inserted += ins;
  }

  return { nCh, deleted, inserted };
}

function countLines(text) {
  if (text.length === 0) return 0;
  let count = 0;
  let pos = -1;
  while ((pos = text.indexOf('\n', pos + 1)) !== -1) count++;
  if (text.charCodeAt(text.length - 1) !== 10) count++;
  return count;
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
  const map = new Map();
  let nxt = 1;
  const aId = new Int32Array(n);
  const bId = new Int32Array(m);
  for (let i = 0; i < na; i++) {
    const s = aStr[pre + i];
    let id = map.get(s);
    if (id === undefined) { id = nxt++; map.set(s, id); }
    aId[pre + i] = id;
  }
  for (let j = 0; j < nb; j++) {
    const s = bStr[pre + j];
    let id = map.get(s);
    if (id === undefined) { id = nxt++; map.set(s, id); }
    bId[pre + j] = id;
  }

  const mpool = new MyersPool();
  const { nCh, deleted, inserted } = buildChangesFlat(aId, bId, n, m, mpool);
  const chO = mpool.chO;
  const chP = mpool.chP;
  const chDels = mpool.chDels;
  const chIns = mpool.chIns;

  let nHunks = 0;
  for (let i = 0; i < nCh; i++) {
    if (i === 0 || chO[i] - (chO[i - 1] + chDels[i - 1]) > 2 * CONTEXT) nHunks++;
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${nHunks} deleted=${deleted} inserted=${inserted}\n`];
  const written = (op, line) => (line.endsWith('\n') ? `${op}${line}` : `${op}${line}\n%\n`);
  let hs = 0;
  while (hs < nCh) {
    let he = hs;
    while (he + 1 < nCh && chO[he + 1] - (chO[he] + chDels[he]) <= 2 * CONTEXT) he++;
    const oldStart = Math.max(0, chO[hs] - CONTEXT);
    const newStart = chP[hs] - (chO[hs] - oldStart);
    const after = Math.min(CONTEXT, n - (chO[he] + chDels[he]));
    const oldEnd = chO[he] + chDels[he] + after;
    const newEnd = chP[he] + chIns[he] + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = hs; ci <= he; ci++) {
      const co = chO[ci];
      const cp = chP[ci];
      const dels = chDels[ci];
      const ins = chIns[ci];
      for (; at < co; at++) out.push(written('=', aStr[at]));
      for (let i = 0; i < dels; i++) out.push(written('-', aStr[co + i]));
      for (let i = 0; i < ins; i++) out.push(written('+', bStr[cp + i]));
      at = co + dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aStr[at]));
    hs = he + 1;
  }
  return out.join('');
}

// ---------------- Raw-Buffer JSON batch fast path ----------------

function eqBytes(buf, s1, s2, len) {
  let i = 0;
  for (; i + 4 <= len; i += 4) {
    if (
      buf[s1 + i] !== buf[s2 + i] ||
      buf[s1 + i + 1] !== buf[s2 + i + 1] ||
      buf[s1 + i + 2] !== buf[s2 + i + 2] ||
      buf[s1 + i + 3] !== buf[s2 + i + 3]
    ) return false;
  }
  for (; i < len; i++) {
    if (buf[s1 + i] !== buf[s2 + i]) return false;
  }
  return true;
}

function skipWs(buf, pos, len) {
  while (pos < len) {
    const c = buf[pos];
    if (c === 32 || c === 9 || c === 10 || c === 13) pos++;
    else break;
  }
  return pos;
}

function scanJsonStringSpan(buf, pos, len) {
  if (pos >= len || buf[pos] !== B_QT) return null;
  const start = pos + 1;
  let p = start;
  while (true) {
    const q = buf.indexOf(B_QT, p);
    if (q < 0) return null;
    let bs = 0;
    let k = q - 1;
    while (k >= start && buf[k] === B_BS) { bs++; k--; }
    if ((bs & 1) === 0) return { start, end: q, next: q + 1 };
    p = q + 1;
  }
}

function skipJsonValue(buf, pos, len) {
  pos = skipWs(buf, pos, len);
  if (pos >= len) return -1;
  const c = buf[pos];
  if (c === B_QT) {
    const sp = scanJsonStringSpan(buf, pos, len);
    return sp ? sp.next : -1;
  }
  if (c === 123 || c === 91) {
    const open = c;
    const close = c === 123 ? 125 : 93;
    let depth = 1;
    pos++;
    while (pos < len && depth > 0) {
      const ch = buf[pos];
      if (ch === B_QT) {
        const sp = scanJsonStringSpan(buf, pos, len);
        if (!sp) return -1;
        pos = sp.next;
      } else {
        if (ch === open) depth++;
        else if (ch === close) depth--;
        pos++;
      }
    }
    return depth === 0 ? pos : -1;
  }
  while (pos < len) {
    const ch = buf[pos];
    if (ch === 44 || ch === 125 || ch === 93 || ch === 32 || ch === 9 || ch === 10 || ch === 13) break;
    pos++;
  }
  return pos;
}

function hasComplexKey(buf, s, e) {
  for (let i = s; i < e; i++) if (buf[i] === B_BS) return true;
  return false;
}

function parseInputObject(buf, pos, len) {
  pos = skipWs(buf, pos, len);
  if (pos >= len || buf[pos] !== 123) return null;
  pos = skipWs(buf, pos + 1, len);
  let oldSpan = null;
  let newSpan = null;
  let keyCount = 0;

  while (pos < len && buf[pos] !== 125) {
    const ksp = scanJsonStringSpan(buf, pos, len);
    if (!ksp || hasComplexKey(buf, ksp.start, ksp.end)) return null;
    const kLen = ksp.end - ksp.start;
    pos = skipWs(buf, ksp.next, len);
    if (pos >= len || buf[pos] !== 58) return null;
    pos = skipWs(buf, pos + 1, len);
    const vsp = scanJsonStringSpan(buf, pos, len);
    if (!vsp) return null;
    if (kLen === 3 && buf[ksp.start] === 111 && buf[ksp.start + 1] === 108 && buf[ksp.start + 2] === 100) {
      oldSpan = vsp;
    } else if (kLen === 3 && buf[ksp.start] === 110 && buf[ksp.start + 1] === 101 && buf[ksp.start + 2] === 119) {
      newSpan = vsp;
    } else {
      return null;
    }
    keyCount++;
    pos = skipWs(buf, vsp.next, len);
    if (pos < len && buf[pos] === 44) pos = skipWs(buf, pos + 1, len);
    else if (pos < len && buf[pos] === 125) break;
    else return null;
  }
  if (pos >= len || buf[pos] !== 125 || keyCount !== 2 || !oldSpan || !newSpan) return null;
  return { oldSpan, newSpan, next: pos + 1 };
}

function parseCasesArray(buf) {
  const len = buf.length;
  let pos = skipWs(buf, 0, len);
  if (pos >= len || buf[pos] !== 91) return null;
  pos = skipWs(buf, pos + 1, len);
  const list = [];
  while (pos < len && buf[pos] !== 93) {
    if (buf[pos] !== 123) return null;
    const caseStart = pos;
    pos = skipWs(buf, pos + 1, len);
    let inp = null;
    while (pos < len && buf[pos] !== 125) {
      const ksp = scanJsonStringSpan(buf, pos, len);
      if (!ksp || hasComplexKey(buf, ksp.start, ksp.end)) return null;
      const kLen = ksp.end - ksp.start;
      pos = skipWs(buf, ksp.next, len);
      if (pos >= len || buf[pos] !== 58) return null;
      pos = skipWs(buf, pos + 1, len);
      if (kLen === 5 && buf[ksp.start] === 105 && buf[ksp.start + 1] === 110 && buf[ksp.start + 2] === 112 && buf[ksp.start + 3] === 117 && buf[ksp.start + 4] === 116) {
        inp = parseInputObject(buf, pos, len);
        if (!inp) return null;
        pos = inp.next;
      } else {
        pos = skipJsonValue(buf, pos, len);
        if (pos < 0) return null;
      }
      pos = skipWs(buf, pos, len);
      if (pos < len && buf[pos] === 44) pos = skipWs(buf, pos + 1, len);
      else if (pos < len && buf[pos] === 125) break;
      else return null;
    }
    if (pos >= len || buf[pos] !== 125 || !inp) return null;
    const caseEnd = pos + 1;
    list.push({ caseStart, caseEnd, oldSpan: inp.oldSpan, newSpan: inp.newSpan });
    pos = skipWs(buf, caseEnd, len);
    if (pos < len && buf[pos] === 44) pos = skipWs(buf, pos + 1, len);
    else if (pos < len && buf[pos] === 93) break;
    else return null;
  }
  if (pos >= len || buf[pos] !== 93) return null;
  pos = skipWs(buf, pos + 1, len);
  if (pos !== len) return null;
  return list;
}

class ScratchPool {
  constructor() {
    this.htSize = 131072;
    this.htMask = 131071;
    this.htGen = new Int32Array(this.htSize);
    this.htId = new Int32Array(this.htSize);
    this.htHash = new Int32Array(this.htSize);
    this.htOff = new Int32Array(this.htSize);
    this.htLen = new Int32Array(this.htSize);
    this.gen = 1;

    this.lineCap = 65536;
    this.aOff = new Int32Array(this.lineCap);
    this.aLen = new Int32Array(this.lineCap);
    this.aId = new Int32Array(this.lineCap);
    this.bOff = new Int32Array(this.lineCap);
    this.bLen = new Int32Array(this.lineCap);
    this.bId = new Int32Array(this.lineCap);
    this.firstOld = new Int32Array(this.lineCap);
    this.myers = new MyersPool();
  }

  ensureLineCap(needed) {
    if (needed <= this.lineCap) return;
    let nc = this.lineCap;
    while (nc < needed) nc <<= 1;
    const grow = (old) => { const a = new Int32Array(nc); a.set(old); return a; };
    this.aOff = grow(this.aOff);
    this.aLen = grow(this.aLen);
    this.aId = grow(this.aId);
    this.bOff = grow(this.bOff);
    this.bLen = grow(this.bLen);
    this.bId = grow(this.bId);
    this.firstOld = grow(this.firstOld);
    this.lineCap = nc;
  }

  growHashTable() {
    const newSize = this.htSize << 1;
    const newMask = newSize - 1;
    const g = this.gen;
    const nGen = new Int32Array(newSize);
    const nId = new Int32Array(newSize);
    const nHash = new Int32Array(newSize);
    const nOff = new Int32Array(newSize);
    const nLen = new Int32Array(newSize);

    for (let i = 0; i < this.htSize; i++) {
      if (this.htGen[i] === g) {
        const h = this.htHash[i];
        let s = h & newMask;
        while (nGen[s] === g) s = (s + 1) & newMask;
        nGen[s] = g;
        nId[s] = this.htId[i];
        nHash[s] = h;
        nOff[s] = this.htOff[i];
        nLen[s] = this.htLen[i];
      }
    }
    this.htSize = newSize;
    this.htMask = newMask;
    this.htGen = nGen;
    this.htId = nId;
    this.htHash = nHash;
    this.htOff = nOff;
    this.htLen = nLen;
  }
}

function hashSpan(buf, ls, le) {
  const len = le - ls;
  let h = len | 0;
  if (len >= 8) {
    const q1 = ls + (len >> 2);
    const q2 = ls + (len >> 1);
    const end4 = le - 4;
    h = Math.imul(h ^ (buf[ls] | (buf[ls + 1] << 8) | (buf[ls + 2] << 16) | (buf[ls + 3] << 24)), -2048144789);
    h = Math.imul(h ^ (buf[q1] | (buf[q1 + 1] << 8) | (buf[q1 + 2] << 16) | (buf[q1 + 3] << 24)), -2048144789);
    h = Math.imul(h ^ (buf[q2] | (buf[q2 + 1] << 8) | (buf[q2 + 2] << 16) | (buf[q2 + 3] << 24)), -2048144789);
    h = Math.imul(h ^ (buf[end4] | (buf[end4 + 1] << 8) | (buf[end4 + 2] << 16) | (buf[end4 + 3] << 24)), -2048144789);
    h ^= h >>> 16;
  } else if (len >= 4) {
    const end4 = le - 4;
    h = Math.imul(h ^ (buf[ls] | (buf[ls + 1] << 8) | (buf[ls + 2] << 16) | (buf[ls + 3] << 24)), -2048144789);
    h = Math.imul(h ^ (buf[end4] | (buf[end4 + 1] << 8) | (buf[end4 + 2] << 16) | (buf[end4 + 3] << 24)), -2048144789);
    h ^= h >>> 16;
  } else {
    for (let k = ls; k < le; k++) h = Math.imul(h ^ buf[k], 16777619);
  }
  return h | 0;
}

function scanOldBuffer(buf, s, e, pool) {
  let n = 0;
  let ls = s;
  let p = s;
  let nxt = 1;
  const g = pool.gen;

  let htGen = pool.htGen;
  let htId = pool.htId;
  let htHash = pool.htHash;
  let htOff = pool.htOff;
  let htLen = pool.htLen;
  let mask = pool.htMask;
  let htGrowAt = (pool.htSize * 2) / 3;

  let aOff = pool.aOff;
  let aLen = pool.aLen;
  let aId = pool.aId;
  let firstOld = pool.firstOld;
  let lineCap = pool.lineCap;

  while (p < e) {
    const bs = buf.indexOf(B_BS, p);
    if (bs < 0 || bs >= e) break;
    if (bs + 1 >= e) return null;
    const c2 = buf[bs + 1];
    if (c2 === B_U || c2 === B_SL) return null;
    if (c2 !== B_N) {
      p = bs + 2;
      continue;
    }
    const le = bs + 2;
    const len = le - ls;
    const h = hashSpan(buf, ls, le);
    if (n >= lineCap) {
      pool.ensureLineCap(n + 1);
      aOff = pool.aOff; aLen = pool.aLen; aId = pool.aId; firstOld = pool.firstOld; lineCap = pool.lineCap;
    }
    if (nxt >= htGrowAt) {
      pool.growHashTable();
      htGen = pool.htGen; htId = pool.htId; htHash = pool.htHash; htOff = pool.htOff; htLen = pool.htLen;
      mask = pool.htMask; htGrowAt = (pool.htSize * 2) / 3;
    }
    let slot = h & mask;
    while (true) {
      if (htGen[slot] !== g) {
        htGen[slot] = g;
        htId[slot] = nxt;
        htHash[slot] = h;
        htOff[slot] = ls;
        htLen[slot] = len;
        if (nxt >= lineCap) {
          pool.ensureLineCap(nxt + 1);
          aOff = pool.aOff; aLen = pool.aLen; aId = pool.aId; firstOld = pool.firstOld; lineCap = pool.lineCap;
        }
        firstOld[nxt] = n;
        aOff[n] = ls;
        aLen[n] = len;
        aId[n] = nxt++;
        n++;
        break;
      }
      if (htHash[slot] === h && htLen[slot] === len && eqBytes(buf, htOff[slot], ls, len)) {
        const id = htId[slot];
        firstOld[id] = -1;
        aOff[n] = ls;
        aLen[n] = len;
        aId[n] = id;
        n++;
        break;
      }
      slot = (slot + 1) & mask;
    }
    ls = le;
    p = le;
  }

  let endedWithNL = true;
  if (ls < e) {
    endedWithNL = false;
    const len = e - ls;
    const h = hashSpan(buf, ls, e);
    if (n >= lineCap) {
      pool.ensureLineCap(n + 1);
      aOff = pool.aOff; aLen = pool.aLen; aId = pool.aId; firstOld = pool.firstOld; lineCap = pool.lineCap;
    }
    if (nxt >= htGrowAt) {
      pool.growHashTable();
      htGen = pool.htGen; htId = pool.htId; htHash = pool.htHash; htOff = pool.htOff; htLen = pool.htLen;
      mask = pool.htMask;
    }
    let slot = h & mask;
    while (true) {
      if (htGen[slot] !== g) {
        htGen[slot] = g;
        htId[slot] = nxt;
        htHash[slot] = h;
        htOff[slot] = ls;
        htLen[slot] = len;
        if (nxt >= lineCap) {
          pool.ensureLineCap(nxt + 1);
          aOff = pool.aOff; aLen = pool.aLen; aId = pool.aId; firstOld = pool.firstOld; lineCap = pool.lineCap;
        }
        firstOld[nxt] = n;
        aOff[n] = ls;
        aLen[n] = len;
        aId[n] = nxt++;
        n++;
        break;
      }
      if (htHash[slot] === h && htLen[slot] === len && eqBytes(buf, htOff[slot], ls, len)) {
        const id = htId[slot];
        firstOld[id] = -1;
        aOff[n] = ls;
        aLen[n] = len;
        aId[n] = id;
        n++;
        break;
      }
      slot = (slot + 1) & mask;
    }
  }
  return { n, nxt, endedWithNL };
}

function scanNewBufferSynced(buf, s, e, nOld, oldEndedWithNL, nxt, pool) {
  let m = 0;
  let ls = s;
  let hint = 0;
  const g = pool.gen;
  const syncLimit = oldEndedWithNL ? nOld : (nOld > 0 ? nOld - 1 : 0);
  let newEndedWithNL = true;

  let htGen = pool.htGen;
  let htId = pool.htId;
  let htHash = pool.htHash;
  let htOff = pool.htOff;
  let htLen = pool.htLen;
  let mask = pool.htMask;
  let htGrowAt = (pool.htSize * 2) / 3;

  let aOff = pool.aOff;
  let aLen = pool.aLen;
  let aId = pool.aId;
  let bOff = pool.bOff;
  let bLen = pool.bLen;
  let bId = pool.bId;
  let firstOld = pool.firstOld;
  let lineCap = pool.lineCap;

  while (ls < e) {
    while (hint < syncLimit) {
      const hl = aLen[hint];
      const ao = aOff[hint];
      if (ls + hl > e || buf[ls] !== buf[ao] || !eqBytes(buf, ao, ls, hl)) break;
      if (m >= lineCap) {
        pool.ensureLineCap(m + 1);
        aOff = pool.aOff; aLen = pool.aLen; aId = pool.aId;
        bOff = pool.bOff; bLen = pool.bLen; bId = pool.bId;
        firstOld = pool.firstOld; lineCap = pool.lineCap;
      }
      bOff[m] = ls;
      bLen[m] = hl;
      bId[m] = aId[hint];
      m++;
      ls += hl;
      hint++;
      newEndedWithNL = true;
    }
    if (ls >= e) break;

    let p = ls;
    let le = e;
    let hitNL = false;
    while (p < e) {
      const bs = buf.indexOf(B_BS, p);
      if (bs < 0 || bs >= e) break;
      if (bs + 1 >= e) return null;
      const c2 = buf[bs + 1];
      if (c2 === B_U || c2 === B_SL) return null;
      if (c2 === B_N) {
        le = bs + 2;
        hitNL = true;
        break;
      }
      p = bs + 2;
    }
    newEndedWithNL = hitNL;
    const len = le - ls;
    const h = hashSpan(buf, ls, le);
    if (m >= lineCap) {
      pool.ensureLineCap(m + 1);
      aOff = pool.aOff; aLen = pool.aLen; aId = pool.aId;
      bOff = pool.bOff; bLen = pool.bLen; bId = pool.bId;
      firstOld = pool.firstOld; lineCap = pool.lineCap;
    }
    if (nxt >= htGrowAt) {
      pool.growHashTable();
      htGen = pool.htGen; htId = pool.htId; htHash = pool.htHash; htOff = pool.htOff; htLen = pool.htLen;
      mask = pool.htMask; htGrowAt = (pool.htSize * 2) / 3;
    }
    let slot = h & mask;
    let id = 0;
    while (true) {
      if (htGen[slot] !== g) {
        htGen[slot] = g;
        htId[slot] = nxt;
        htHash[slot] = h;
        htOff[slot] = ls;
        htLen[slot] = len;
        if (nxt >= lineCap) {
          pool.ensureLineCap(nxt + 1);
          aOff = pool.aOff; aLen = pool.aLen; aId = pool.aId;
          bOff = pool.bOff; bLen = pool.bLen; bId = pool.bId;
          firstOld = pool.firstOld; lineCap = pool.lineCap;
        }
        firstOld[nxt] = -1;
        id = nxt++;
        break;
      }
      if (htHash[slot] === h && htLen[slot] === len && eqBytes(buf, htOff[slot], ls, len)) {
        id = htId[slot];
        break;
      }
      slot = (slot + 1) & mask;
    }
    bOff[m] = ls;
    bLen[m] = len;
    bId[m] = id;
    m++;
    ls = le;
    const fo = firstOld[id];
    if (fo >= 0) hint = fo + 1;
  }
  return { m, nxt, newEndedWithNL };
}

class JsonWriter {
  constructor(initialCap) {
    this.buf = Buffer.allocUnsafe(initialCap);
    this.pos = 0;
  }
  ensure(extra) {
    const req = this.pos + extra;
    if (req <= this.buf.length) return;
    let cap = this.buf.length;
    while (cap < req) cap <<= 1;
    const nb = Buffer.allocUnsafe(cap);
    this.buf.copy(nb, 0, 0, this.pos);
    this.buf = nb;
  }
  writeByte(b) {
    this.ensure(1);
    this.buf[this.pos++] = b;
  }
  writeUint(val) {
    this.ensure(12);
    const out = this.buf;
    if (val === 0) {
      out[this.pos++] = 48;
      return;
    }
    let v = val;
    let p = this.pos;
    // Count digits fast
    let digits = 1;
    if (v >= 100000) {
      if (v >= 10000000) digits = v >= 100000000 ? (v >= 1000000000 ? 10 : 9) : 8;
      else digits = v >= 1000000 ? 7 : 6;
    } else if (v >= 100) {
      digits = v >= 1000 ? (v >= 10000 ? 5 : 4) : 3;
    } else if (v >= 10) {
      digits = 2;
    }
    this.pos = p + digits;
    let q = this.pos - 1;
    while (v > 0) {
      const nq = (v / 10) | 0;
      out[q--] = 48 + (v - nq * 10);
      v = nq;
    }
  }
  writeAscii(str) {
    const len = str.length;
    this.ensure(len);
    const out = this.buf;
    let p = this.pos;
    for (let i = 0; i < len; i++) out[p++] = str.charCodeAt(i);
    this.pos = p;
  }
  writeHeader(n, m, hunks, deleted, inserted) {
    this.ensure(96);
    this.writeByte(B_QT);
    this.writeAscii('makefun-diff/1 old=');
    this.writeUint(n);
    this.writeAscii(' new=');
    this.writeUint(m);
    this.writeAscii(' hunks=');
    this.writeUint(hunks);
    this.writeAscii(' deleted=');
    this.writeUint(deleted);
    this.writeAscii(' inserted=');
    this.writeUint(inserted);
    this.writeByte(B_BS);
    this.writeByte(B_N);
  }
  writeHunkHeader(os, ol, ns, nl) {
    this.ensure(64);
    this.writeAscii('@ ');
    this.writeUint(os);
    this.writeByte(32);
    this.writeUint(ol);
    this.writeByte(32);
    this.writeUint(ns);
    this.writeByte(32);
    this.writeUint(nl);
    this.writeByte(B_BS);
    this.writeByte(B_N);
  }
  writeLineRaw(op, src, start, len, bare) {
    const extra = 1 + len + (bare ? 5 : 0);
    if (this.pos + extra > this.buf.length) this.ensure(extra);
    const out = this.buf;
    let p = this.pos;
    out[p++] = op;
    if (len <= 64) {
      for (let i = 0; i < len; i++) out[p++] = src[start + i];
    } else {
      src.copy(out, p, start, start + len);
      p += len;
    }
    if (bare) {
      out[p++] = 92;  // \
      out[p++] = 110; // n
      out[p++] = 37;  // %
      out[p++] = 92;  // \
      out[p++] = 110; // n
    }
    this.pos = p;
  }
}

/** Fast batch solver over raw /input/cases.json Buffer; returns output Buffer or null on unexpected JSON shape. */
export function solveCasesBuffer(buf) {
  const parsed = parseCasesArray(buf);
  if (parsed === null) return null;

  const pool = new ScratchPool();
  const writer = new JsonWriter(Math.max(4096, Math.min(buf.length, 4 * 1024 * 1024)));
  writer.writeByte(91); // [

  for (let ci = 0; ci < parsed.length; ci++) {
    if (ci > 0) writer.writeByte(44); // ,
    const c = parsed[ci];
    const os = c.oldSpan;
    const ns = c.newSpan;

    const oldByteLen = os.end - os.start;
    const newByteLen = ns.end - ns.start;
    if (oldByteLen === newByteLen && eqBytes(buf, os.start, ns.start, oldByteLen)) {
      let complex = false;
      for (let i = os.start; i < os.end; i++) {
        if (buf[i] === B_BS && i + 1 < os.end) {
          const c2 = buf[++i];
          if (c2 === B_U || c2 === B_SL) { complex = true; break; }
        }
      }
      if (!complex) {
        let nLines = 0;
        if (oldByteLen > 0) {
          let i = os.start;
          while (i < os.end) {
            if (buf[i] === B_BS && i + 1 < os.end) {
              if (buf[i + 1] === B_N) nLines++;
              i += 2;
            } else {
              i++;
            }
          }
          if (oldByteLen < 2 || buf[os.end - 2] !== B_BS || buf[os.end - 1] !== B_N) {
            nLines++;
          } else {
            let bs = 0;
            for (let k = os.end - 3; k >= os.start && buf[k] === B_BS; k--) bs++;
            if ((bs & 1) === 1) nLines++;
          }
        }
        writer.writeHeader(nLines, nLines, 0, 0, 0);
        writer.writeByte(B_QT);
        continue;
      }
    }

    pool.gen++;
    const oldRes = scanOldBuffer(buf, os.start, os.end, pool);
    let newRes = null;
    if (oldRes !== null) {
      newRes = scanNewBufferSynced(buf, ns.start, ns.end, oldRes.n, oldRes.endedWithNL, oldRes.nxt, pool);
    }
    if (oldRes === null || newRes === null) {
      const obj = JSON.parse(buf.toString('utf8', c.caseStart, c.caseEnd));
      const ans = run(obj.input);
      const b = Buffer.from(JSON.stringify(ans), 'utf8');
      writer.ensure(b.length);
      b.copy(writer.buf, writer.pos, 0, b.length);
      writer.pos += b.length;
      continue;
    }

    const n = oldRes.n;
    const oldEndedWithNL = oldRes.endedWithNL;
    const m = newRes.m;
    const newEndedWithNL = newRes.newEndedWithNL;

    const mpool = pool.myers;
    const { nCh, deleted, inserted } = buildChangesFlat(pool.aId, pool.bId, n, m, mpool);
    const chO = mpool.chO;
    const chP = mpool.chP;
    const chDels = mpool.chDels;
    const chIns = mpool.chIns;
    const aOff = pool.aOff;
    const aLen = pool.aLen;
    const bOff = pool.bOff;
    const bLen = pool.bLen;

    let nHunks = 0;
    for (let i = 0; i < nCh; i++) {
      if (i === 0 || chO[i] - (chO[i - 1] + chDels[i - 1]) > 2 * CONTEXT) nHunks++;
    }

    writer.writeHeader(n, m, nHunks, deleted, inserted);

    let hs = 0;
    while (hs < nCh) {
      let he = hs;
      while (he + 1 < nCh && chO[he + 1] - (chO[he] + chDels[he]) <= 2 * CONTEXT) he++;
      const oldStart = Math.max(0, chO[hs] - CONTEXT);
      const newStart = chP[hs] - (chO[hs] - oldStart);
      const after = Math.min(CONTEXT, n - (chO[he] + chDels[he]));
      const oldEnd = chO[he] + chDels[he] + after;
      const newEnd = chP[he] + chIns[he] + after;
      writer.writeHunkHeader(oldStart + 1, oldEnd - oldStart, newStart + 1, newEnd - newStart);

      let at = oldStart;
      for (let ci2 = hs; ci2 <= he; ci2++) {
        const co = chO[ci2];
        const cp = chP[ci2];
        const dels = chDels[ci2];
        const ins = chIns[ci2];
        for (; at < co; at++) {
          writer.writeLineRaw(B_EQ, buf, aOff[at], aLen[at], at === n - 1 && !oldEndedWithNL);
        }
        for (let i = 0; i < dels; i++) {
          const idx = co + i;
          writer.writeLineRaw(B_MIN, buf, aOff[idx], aLen[idx], idx === n - 1 && !oldEndedWithNL);
        }
        for (let i = 0; i < ins; i++) {
          const idx = cp + i;
          writer.writeLineRaw(B_PLS, buf, bOff[idx], bLen[idx], idx === m - 1 && !newEndedWithNL);
        }
        at = co + dels;
      }
      for (; at < oldEnd; at++) {
        writer.writeLineRaw(B_EQ, buf, aOff[at], aLen[at], at === n - 1 && !oldEndedWithNL);
      }
      hs = he + 1;
    }
    writer.writeByte(B_QT);
  }

  writer.writeByte(93); // ]
  return writer.buf.subarray(0, writer.pos);
}
